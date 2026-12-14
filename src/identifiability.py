"""Identifiability utilities for Neural Additive Models.

Reference context:
- Bassan et al., "Provably Explaining Neural Additive Models" (ICLR 2026)
- Direction 5: identifiable shape functions with centering/TV constraints
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.nam import FeatureNetwork, NAM


def compute_centering_loss(model: NAM, X_batch: torch.Tensor) -> torch.Tensor:
    """Compute batch centering loss for NAM shape functions.

    The centering constraint is E[f_i(X_i)] = 0 for each feature i.
    This function penalizes deviations from zero using:
        sum_i (mean(f_i(X_i)))^2

    Args:
        model: NAM model with per-feature sub-networks.
        X_batch: Input batch of shape (batch, num_features).

    Returns:
        Scalar tensor containing the centering penalty.
    """
    loss = X_batch.new_zeros(())
    for i in range(model.num_features):
        fi_vals = model.feature_contribution(X_batch[:, i], i)
        feature_mean = fi_vals.mean()
        loss = loss + feature_mean.pow(2)
    return loss


def compute_tv_regularizer_proxy(feature_net: FeatureNetwork) -> torch.Tensor:
    """Compute an L1-on-weights proxy for total variation."""
    tv_penalty: torch.Tensor | None = None
    for layer in feature_net.net:
        if isinstance(layer, nn.Linear):
            layer_l1 = layer.weight.abs().sum()
            tv_penalty = layer_l1 if tv_penalty is None else tv_penalty + layer_l1

    if tv_penalty is None:
        device = next(feature_net.parameters()).device
        return torch.zeros((), device=device)
    return tv_penalty


def compute_tv_regularizer(
    feature_net: FeatureNetwork,
    X_i: torch.Tensor,
    num_points: int = 1000,
) -> torch.Tensor:
    """Compute empirical total variation on sorted feature values."""
    return compute_tv_regularizer_empirical(feature_net, X_i, num_points=num_points)


def compute_tv_regularizer_empirical(
    feature_net: FeatureNetwork,
    X_i: torch.Tensor,
    num_points: int = 1000,
) -> torch.Tensor:
    """Compute empirical total variation on a 1D grid.

    The empirical estimate is:
        sum_k |f(x_{k+1}) - f(x_k)|
    where x_k are sorted grid points over [min(X_i), max(X_i)].

    Args:
        feature_net: Univariate feature network f_i.
        X_i: Feature values of shape (batch,) or (batch, 1).
        num_points: Number of grid points for the estimate.

    Returns:
        Scalar tensor with empirical TV estimate.
    """
    if num_points < 2:
        raise ValueError("num_points must be >= 2")

    x_values = torch.sort(X_i.reshape(-1))[0]
    if x_values.numel() < 2:
        return torch.zeros((), device=x_values.device, dtype=x_values.dtype)

    if x_values.numel() > num_points:
        indices = (
            torch.linspace(
                0,
                x_values.numel() - 1,
                steps=num_points,
                device=x_values.device,
            )
            .round()
            .long()
        )
        x_values = x_values[indices]

    if torch.isclose(x_values[0], x_values[-1]):
        return torch.zeros((), device=x_values.device, dtype=x_values.dtype)

    outputs = feature_net(x_values).squeeze(-1)
    return torch.abs(outputs[1:] - outputs[:-1]).sum()


def verify_centering(
    model: NAM,
    X: torch.Tensor,
    tol: float = 1e-3,
) -> tuple[bool, dict[int, float]]:
    """Verify whether each feature shape function is centered.

    Args:
        model: NAM model with per-feature sub-networks.
        X: Dataset tensor of shape (num_samples, num_features).
        tol: Absolute tolerance for |E[f_i(X_i)]|.

    Returns:
        Tuple (all_centered, means_by_feature), where:
        - all_centered is True iff all features satisfy the tolerance.
        - means_by_feature maps feature index -> empirical mean contribution.
    """
    means_by_feature: dict[int, float] = {}

    model.eval()
    with torch.no_grad():
        for i in range(model.num_features):
            fi_vals = model.feature_contribution(X[:, i], i)
            means_by_feature[i] = float(fi_vals.mean().item())

    all_centered = all(abs(mean_val) < tol for mean_val in means_by_feature.values())
    return all_centered, means_by_feature


def compute_shape_function_distance(
    model1: NAM,
    model2: NAM,
    X: torch.Tensor,
) -> dict[int, float]:
    """Compute per-feature distance between two NAM shape functions.

    Distance for feature i is:
        mean |f_i^{(1)}(X_i) - f_i^{(2)}(X_i)|

    Args:
        model1: First NAM model.
        model2: Second NAM model.
        X: Dataset tensor of shape (num_samples, num_features).

    Returns:
        Mapping feature index -> mean absolute distance.
    """
    if model1.num_features != model2.num_features:
        raise ValueError("Models must have the same number of features")

    distances: dict[int, float] = {}

    model1.eval()
    model2.eval()
    dev1 = next(model1.parameters()).device
    dev2 = next(model2.parameters()).device
    with torch.no_grad():
        for i in range(model1.num_features):
            f1_vals = model1.feature_contribution(X[:, i].to(dev1), i).cpu()
            f2_vals = model2.feature_contribution(X[:, i].to(dev2), i).cpu()
            distances[i] = float(torch.abs(f1_vals - f2_vals).mean().item())

    return distances


def compute_bound_width_loss(
    model: NAM,
    uncertainty_bounds: dict[int, tuple[float, float]],
    num_grid: int = 50,
) -> torch.Tensor:
    """Differentiable certification loss: shape function range over uncertainty sets.

    For each feature i with uncertainty interval U_i = [lb_i, ub_i], computes
        R_i = max_{t in U_i} f_i(t) - min_{t in U_i} f_i(t)
    via grid evaluation (differentiable through autograd).

    Minimizing sum R_i encourages the model to flatten shape functions within
    uncertainty sets, which directly reduces bound width and improves certification.

    Args:
        model: NAM model with per-feature sub-networks.
        uncertainty_bounds: Mapping feature_index -> (lower_bound, upper_bound).
        num_grid: Number of grid points for evaluating each f_i over U_i.

    Returns:
        Scalar tensor with sum of per-feature ranges (differentiable).
    """
    device = next(model.parameters()).device
    total_width = torch.zeros((), device=device)
    for i in range(model.num_features):
        if i not in uncertainty_bounds:
            continue
        lb, ub = uncertainty_bounds[i]
        if lb >= ub:
            continue
        grid = torch.linspace(lb, ub, num_grid, device=device)
        fi_vals = model.feature_contribution(grid, i)
        total_width = total_width + fi_vals.max() - fi_vals.min()
    return total_width


def compute_adaptive_tv_weights(
    X_train: torch.Tensor,
    tv_weight: float,
    q_low: float = 0.1,
    q_high: float = 0.9,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute per-feature adaptive TV weights from training data quantile widths.

    For each feature i, define uncertainty-set width:
        w_i = Q_{q_high}(X_i) - Q_{q_low}(X_i)
    and adaptive TV coefficient:
        lambda_i = tv_weight * w_i / (mean(w) + eps)

    If all feature widths are effectively zero, falls back to uniform weights
    equal to tv_weight for backward-compatible behavior.

    Args:
        X_train: Training features of shape (num_samples, num_features).
        tv_weight: Base scalar TV weight.
        q_low: Lower quantile used for width computation.
        q_high: Upper quantile used for width computation.
        eps: Numerical stability constant for near-constant features.

    Returns:
        Tensor of shape (num_features,) containing per-feature TV coefficients.
    """
    if X_train.ndim != 2:
        raise ValueError("X_train must have shape (num_samples, num_features)")
    if not 0.0 <= q_low < q_high <= 1.0:
        raise ValueError("Quantiles must satisfy 0 <= q_low < q_high <= 1")

    q_low_vals = torch.quantile(X_train, q_low, dim=0)
    q_high_vals = torch.quantile(X_train, q_high, dim=0)
    widths = torch.clamp(q_high_vals - q_low_vals, min=0.0)
    mean_width = widths.mean()

    if float(mean_width.item()) <= eps:
        return torch.full_like(widths, float(tv_weight))

    return float(tv_weight) * widths / (mean_width + eps)
