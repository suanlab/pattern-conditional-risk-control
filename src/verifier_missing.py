"""
Missing-aware verification utilities (Direction 4).

This module extends PENAM-style NAM verification to settings where only a subset
of features is observed. Unobserved features are represented by per-feature
uncertainty intervals, and certified output bounds are computed by combining
observed contributions (point evaluations) with sound layerwise 1D IBP bounds
for unobserved features (conservative; not necessarily tight).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.nam import NAM
from src.verifier import compute_feature_bounds_batch
from src.verifier_exact import exact_feature_bounds


def _feature_bounds(feature_net, lb, ub, device, verifier: str):
    """Per-feature 1D bound under the chosen verifier.

    verifier="ibp"   : sound layerwise interval propagation (default; canonical).
    verifier="exact" : sound-and-complete piecewise-linear bound (App R.3). Tighter
                       (recovers the IBP-conservatism headroom) but leaves canonical
                       numbers unchanged since the default stays "ibp".
    """
    if verifier == "exact":
        return exact_feature_bounds(feature_net, lb, ub)
    return compute_feature_bounds_batch(feature_net, lb, ub, device)


@dataclass
class UncertaintySet:
    """Container of interval uncertainty sets for selected features.

    Attributes:
        bounds: Maps feature index to (lower_bound, upper_bound).
    """

    bounds: dict[int, tuple[float, float]]

    @staticmethod
    def from_data_range(
        X_train: torch.Tensor,
        feature_indices: set[int] | list[int],
    ) -> UncertaintySet:
        """Create uncertainty intervals from empirical min/max per feature.

        Args:
            X_train: Training data with shape (num_samples, num_features).
            feature_indices: Feature indices to include in the uncertainty set.

        Returns:
            UncertaintySet using [min, max] bounds from training data.
        """
        X_train_tensor = torch.as_tensor(X_train, dtype=torch.float32)
        bounds: dict[int, tuple[float, float]] = {}
        for idx in feature_indices:
            lb = float(X_train_tensor[:, idx].min().item())
            ub = float(X_train_tensor[:, idx].max().item())
            bounds[idx] = (lb, ub)
        return UncertaintySet(bounds=bounds)

    @staticmethod
    def from_quantiles(
        X_train: torch.Tensor,
        feature_indices: set[int] | list[int],
        q_low: float = 0.05,
        q_high: float = 0.95,
    ) -> UncertaintySet:
        """Create uncertainty intervals from empirical quantiles per feature.

        Args:
            X_train: Training data with shape (num_samples, num_features).
            feature_indices: Feature indices to include in the uncertainty set.
            q_low: Lower quantile in [0, 1].
            q_high: Upper quantile in [0, 1].

        Returns:
            UncertaintySet using [q_low, q_high] quantile bounds.
        """
        if not (0.0 <= q_low <= q_high <= 1.0):
            raise ValueError("Expected 0 <= q_low <= q_high <= 1.")

        X_train_tensor = torch.as_tensor(X_train, dtype=torch.float32)
        bounds: dict[int, tuple[float, float]] = {}
        for idx in feature_indices:
            feature_values = X_train_tensor[:, idx]
            lb = float(torch.quantile(feature_values, q_low).item())
            ub = float(torch.quantile(feature_values, q_high).item())
            bounds[idx] = (lb, ub)
        return UncertaintySet(bounds=bounds)


def _eval_centering_shift(model: NAM, feature_idx: int) -> float:
    running_means = getattr(model, "running_means", None)
    if running_means is None or model.training:
        return 0.0
    return float(running_means[feature_idx].item())


def compute_missing_bounds(
    model: NAM,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
    verifier: str = "ibp",
) -> tuple[float, float]:
    """Compute certified output bounds with missing features.

    For observed features i, the exact contribution f_i(x_i) is used.
    For unobserved features j, an interval [min f_j(t), max f_j(t)] over the
    uncertainty interval U_j is computed with sound layerwise 1D IBP.

    Args:
        model: Trained NAM.
        x: Input sample with shape (num_features,).
        observed: Set of observed feature indices.
        uncertainty_sets: Interval uncertainty sets for unobserved features.

    Returns:
        (f_min, f_max): Certified lower/upper bounds on model output.
    """
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        x = x.to(device)

        observed_sum = model.bias.item()
        for i in observed:
            observed_sum += model.feature_contribution(x[i].unsqueeze(0), i).item()

        f_min = observed_sum
        f_max = observed_sum

        for j in range(model.num_features):
            if j in observed:
                continue
            if j not in uncertainty_sets.bounds:
                raise KeyError(f"Missing uncertainty interval for feature {j}.")

            lb, ub = uncertainty_sets.bounds[j]
            min_val, max_val = _feature_bounds(
                model.get_feature_network(j),
                lb,
                ub,
                device,
                verifier,
            )
            center_shift = _eval_centering_shift(model, j)
            min_val -= center_shift
            max_val -= center_shift
            f_min += min_val
            f_max += max_val

    return f_min, f_max


def certify_prediction(
    model: NAM,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
    threshold: float = 0.0,
    verifier: str = "ibp",
) -> tuple[bool, int | None, float, float]:
    """Certify classification under missing-feature uncertainty.

    Args:
        model: Trained NAM.
        x: Input sample with shape (num_features,).
        observed: Set of observed feature indices.
        uncertainty_sets: Interval uncertainty sets for unobserved features.
        threshold: Decision threshold for binary classification.

    Returns:
        Tuple of:
            - is_certified: Whether the class is certifiably unchanged.
            - predicted_class_or_None: 1, 0, or None if uncertified.
            - f_min: Certified lower bound on output.
            - f_max: Certified upper bound on output.
    """
    f_min, f_max = compute_missing_bounds(model, x, observed, uncertainty_sets, verifier)

    # Boundary convention (matches paper main.tex:161): strict inequality on both
    # sides — f_min > threshold => positive, f_max < threshold => negative,
    # f_min == threshold or f_max == threshold => abstain. Symmetric with
    # scripts/run_mar_certification.py: `pos = f_min > 0; neg = f_max < 0`.
    if f_min > threshold:
        return True, 1, f_min, f_max
    if f_max < threshold:
        return True, 0, f_min, f_max
    return False, None, f_min, f_max


def compute_uncertainty_width(
    model: NAM,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
) -> float:
    """Compute the total prediction uncertainty width f_max - f_min.

    Args:
        model: Trained NAM.
        x: Input sample with shape (num_features,).
        observed: Set of observed feature indices.
        uncertainty_sets: Interval uncertainty sets for unobserved features.

    Returns:
        Width of the certified prediction interval.
    """
    f_min, f_max = compute_missing_bounds(model, x, observed, uncertainty_sets)
    return f_max - f_min


def compute_feature_uncertainty_contribution(
    model: NAM,
    feature_idx: int,
    uncertainty_set: tuple[float, float],
) -> float:
    """Compute uncertainty width contribution of a single feature.

    Args:
        model: Trained NAM.
        feature_idx: Feature index.
        uncertainty_set: Interval (lower_bound, upper_bound) for the feature.

    Returns:
        max_f_i - min_f_i over the given interval.
    """
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        lb, ub = uncertainty_set
        min_val, max_val = compute_feature_bounds_batch(
            model.get_feature_network(feature_idx),
            lb,
            ub,
            device,
        )
        center_shift = _eval_centering_shift(model, feature_idx)
        min_val -= center_shift
        max_val -= center_shift
    return max_val - min_val
