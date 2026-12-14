"""Conformal prediction with IBP certification for missing-aware NAMs.

Combines sound IBP bounds (worst-case soundness) with split-conformal
calibration (statistical marginal-coverage guarantee).  Under the standard
exchangeability assumption between calibration and test points, the prediction
set satisfies the marginal coverage bound:

    P(Y in C(X_obs)) >= 1 - alpha

This is a *marginal* guarantee, not a conditional one (we do not claim
P(Y in C | M = m) >= 1 - alpha for every missing pattern m). Conditional
coverage is generally not achievable with split-conformal in a
distribution-free manner.

IBP certification provides per-instance label-invariance under all admissible
completions of the missing features, while conformal prediction provides
finite-sample marginal coverage. The two are complementary, not equivalent:
IBP is a model-output guarantee, conformal is a calibration-based statistical
guarantee.

Reference:
  - Zaffran et al., "Conformal Prediction with Missing Values" (ICML 2023)
  - Vovk et al., "Algorithmic Learning in a Random World" (2005)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.nam import NAM
from src.verifier_missing import (
    UncertaintySet,
    certify_prediction,
    compute_missing_bounds,
)


@dataclass
class ConformalResult:
    """Results from conformal prediction evaluation.

    Attributes:
        marginal_coverage: Overall empirical coverage.
        avg_interval_width: Mean prediction interval width.
        certified_fraction: Fraction of points that are both conformally
            covered and IBP-certified.
        n_calibration: Number of calibration samples used.
        quantile_threshold: Calibrated conformal quantile.
    """

    marginal_coverage: float
    avg_interval_width: float
    certified_fraction: float
    n_calibration: int
    quantile_threshold: float


def _compute_nonconformity_score(
    model: NAM,
    x: torch.Tensor,
    y: int,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
) -> float:
    """Nonconformity score based on IBP bounds and true label.

    For binary classification with logit output f(x):
      - If y = 1: score = -f_min  (lower bound should be positive)
      - If y = 0: score = f_max   (upper bound should be negative)

    Higher score = less conforming to the true label.

    Args:
        model: Trained NAM.
        x: Single sample of shape (num_features,).
        y: True binary label (0 or 1).
        observed: Set of observed feature indices.
        uncertainty_sets: Uncertainty intervals for missing features.

    Returns:
        Nonconformity score (higher = less conforming).
    """
    f_min, f_max = compute_missing_bounds(model, x, observed, uncertainty_sets)

    if y == 1:
        return max(0.0, -f_min)  # want f_min > 0 for correct; score is 0 when correct
    else:
        return max(0.0, f_max)  # want f_max < 0 for correct; score is 0 when correct


def conformal_quantile_from_scores(scores, alpha: float = 0.1) -> float:
    """Exact split-conformal threshold from precomputed nonconformity scores.

    Uses the order statistic ``ceil((n+1)(1-alpha))`` rather than np.quantile
    interpolation, which would silently violate the finite-sample coverage
    guarantee for small calibration sets.

    Args:
        scores: 1D iterable/array of n_cal nonconformity scores.
        alpha: Desired miscoverage rate (coverage >= 1 - alpha).

    Returns:
        Quantile threshold; predict ``y in C`` iff score(y) <= threshold.
    """
    n_cal = len(scores)
    if n_cal == 0:
        raise ValueError("conformal_quantile_from_scores requires at least 1 score")
    scores_sorted = sorted(float(s) for s in scores)
    quantile_idx = int(np.ceil((n_cal + 1) * (1.0 - alpha))) - 1
    quantile_idx = min(quantile_idx, n_cal - 1)
    quantile_idx = max(quantile_idx, 0)
    return scores_sorted[quantile_idx]


def calibrate_conformal_threshold(
    model: NAM,
    X_cal: torch.Tensor,
    y_cal: torch.Tensor,
    observed_sets: list[set[int]],
    uncertainty_sets: UncertaintySet,
    alpha: float = 0.1,
) -> float:
    """Compute the conformal quantile threshold from calibration data.

    Uses split-conformal prediction with IBP-based nonconformity scores.

    Args:
        model: Trained NAM.
        X_cal: Calibration data of shape (n_cal, num_features).
        y_cal: Calibration labels of shape (n_cal,).
        observed_sets: List of observed feature sets, one per calibration sample.
        uncertainty_sets: Uncertainty intervals for missing features.
        alpha: Desired miscoverage rate (coverage = 1 - alpha).

    Returns:
        Quantile threshold for conformal prediction.
    """
    n_cal = len(X_cal)
    scores: list[float] = []

    for i in range(n_cal):
        score = _compute_nonconformity_score(
            model, X_cal[i], int(y_cal[i].item()), observed_sets[i], uncertainty_sets
        )
        scores.append(score)

    return conformal_quantile_from_scores(scores, alpha)


def conformal_predict(
    model: NAM,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
    threshold: float,
) -> tuple[set[int], float, float]:
    """Make a conformal prediction for a single sample.

    Returns the prediction set (subset of {0, 1}) and the adjusted bounds.

    Args:
        model: Trained NAM.
        x: Single sample of shape (num_features,).
        observed: Set of observed feature indices.
        uncertainty_sets: Uncertainty intervals for missing features.
        threshold: Calibrated conformal quantile.

    Returns:
        Tuple of (prediction_set, adjusted_lower, adjusted_upper) where
        prediction_set is a subset of {0, 1}.
    """
    f_min, f_max = compute_missing_bounds(model, x, observed, uncertainty_sets)

    prediction_set: set[int] = set()
    # Class 1 is in prediction set if -f_min <= threshold => f_min >= -threshold
    if -f_min <= threshold:
        prediction_set.add(1)
    # Class 0 is in prediction set if f_max <= threshold
    if f_max <= threshold:
        prediction_set.add(0)

    return prediction_set, f_min, f_max


def evaluate_conformal_coverage(
    model: NAM,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    observed_sets: list[set[int]],
    uncertainty_sets: UncertaintySet,
    conformal_threshold: float,
    n_calibration: int,
) -> ConformalResult:
    """Evaluate conformal prediction coverage on test data.

    Args:
        model: Trained NAM.
        X_test: Test data of shape (n_test, num_features).
        y_test: Test labels of shape (n_test,).
        observed_sets: List of observed feature sets, one per test sample.
        uncertainty_sets: Uncertainty intervals for missing features.
        conformal_threshold: Calibrated conformal quantile.
        n_calibration: Number of calibration samples used (for reporting).

    Returns:
        ConformalResult with coverage statistics.
    """
    n_test = len(X_test)
    covered = 0
    certified_and_covered = 0
    total_width = 0.0

    for i in range(n_test):
        pred_set, f_min, f_max = conformal_predict(
            model, X_test[i], observed_sets[i], uncertainty_sets, conformal_threshold
        )

        true_label = int(y_test[i].item())
        if true_label in pred_set:
            covered += 1

        # Check if also IBP-certified (bounds on same side of threshold)
        is_ibp_certified = (f_min > 0.0) or (f_max <= 0.0)
        if true_label in pred_set and is_ibp_certified:
            certified_and_covered += 1

        total_width += f_max - f_min

    return ConformalResult(
        marginal_coverage=covered / n_test if n_test > 0 else 0.0,
        avg_interval_width=total_width / n_test if n_test > 0 else 0.0,
        certified_fraction=certified_and_covered / n_test if n_test > 0 else 0.0,
        n_calibration=n_calibration,
        quantile_threshold=conformal_threshold,
    )


def run_conformal_experiment(
    model: NAM,
    X: torch.Tensor,
    y: torch.Tensor,
    missing_rate: float = 0.3,
    alpha: float = 0.1,
    cal_fraction: float = 0.5,
    uncertainty_method: str = "quantile",
    random_state: int = 42,
    X_train_for_quantiles: torch.Tensor | None = None,
) -> ConformalResult:
    """End-to-end conformal prediction experiment with simulated missingness.

    Splits ``X`` into calibration and test sets, simulates MCAR missingness,
    builds uncertainty sets, calibrates the conformal threshold, and evaluates
    coverage. Uncertainty sets are built from ``X_train_for_quantiles`` if
    provided (preferred — uses true training data only), otherwise from the
    calibration portion of ``X`` to avoid leaking test statistics.

    Args:
        model: Trained NAM.
        X: Calibration/test data of shape (n_samples, num_features). Must NOT
            include the data the model was trained on.
        y: Labels of shape (n_samples,).
        missing_rate: Fraction of features to mark as missing per sample.
        alpha: Desired miscoverage rate.
        cal_fraction: Fraction of data used for calibration.
        uncertainty_method: One of {"quantile", "data_range"}.
        random_state: Random seed for reproducibility.
        X_train_for_quantiles: Training data for building feature uncertainty
            sets. Strongly preferred to keep training/test separation. If None,
            falls back to the calibration split of X (still leak-free relative
            to the test portion of X).

    Returns:
        ConformalResult with coverage statistics.
    """
    rng = np.random.RandomState(random_state)
    n_samples = len(X)
    n_cal = int(n_samples * cal_fraction)
    num_features = X.shape[1]

    # Shuffle and split
    perm = rng.permutation(n_samples)
    cal_idx = perm[:n_cal]
    test_idx = perm[n_cal:]

    X_cal = X[cal_idx]
    y_cal = y[cal_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    # Simulate MCAR missingness
    n_missing = max(1, int(num_features * missing_rate))

    def _make_observed_sets(n: int) -> list[set[int]]:
        obs_list: list[set[int]] = []
        for _ in range(n):
            missing = set(
                rng.choice(num_features, size=n_missing, replace=False).tolist()
            )
            obs_list.append(set(range(num_features)) - missing)
        return obs_list

    cal_observed = _make_observed_sets(n_cal)
    test_observed = _make_observed_sets(len(test_idx))

    # Build uncertainty sets from training data (preferred) or calibration split,
    # NEVER from test portion (would silently leak test statistics into bounds).
    quantile_source = X_train_for_quantiles if X_train_for_quantiles is not None else X_cal
    all_features = set(range(num_features))
    if uncertainty_method == "quantile":
        unc_sets = UncertaintySet.from_quantiles(
            quantile_source, all_features, q_low=0.05, q_high=0.95
        )
    else:
        unc_sets = UncertaintySet.from_data_range(quantile_source, all_features)

    # Calibrate
    q_hat = calibrate_conformal_threshold(
        model, X_cal, y_cal, cal_observed, unc_sets, alpha=alpha
    )

    # Evaluate
    return evaluate_conformal_coverage(
        model, X_test, y_test, test_observed, unc_sets, q_hat, n_cal
    )
