"""
Sound interval verification for univariate ReLU networks.

For NAMs, each sub-network f_i is a small univariate ReLU network (1 input).
We compute sound bounds on f_i(x_i) for x_i in [lb, ub] by propagating
intervals through the piecewise-linear ReLU network.

This replaces the need for an external verifier like alpha-beta-CROWN for the
univariate components. For the full NAM sufficiency check, we combine individual
bounds additively.

Key operations:
  1. compute_bounds(f_i, lb, ub): Sound min/max bounds of f_i on [lb, ub]
  2. check_sufficiency(f, x, S, eps): Check if features S are sufficient
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.nam import NAM, FeatureNetwork


def _interval_bounds_linear(
    W: torch.Tensor,
    b: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate interval [lb, ub] through a linear layer y = Wx + b.

    Uses the interval arithmetic identity:
      y_min = W+ @ lb + W- @ ub + b
      y_max = W+ @ ub + W- @ lb + b
    where W+ = max(W, 0), W- = min(W, 0).
    """
    W_pos = W.clamp(min=0)
    W_neg = W.clamp(max=0)
    new_lb = W_pos @ lb + W_neg @ ub + b
    new_ub = W_pos @ ub + W_neg @ lb + b
    return new_lb, new_ub


def _interval_bounds_relu(
    lb: torch.Tensor,
    ub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate interval through ReLU: y = max(0, x)."""
    return lb.clamp(min=0), ub.clamp(min=0)


def compute_feature_bounds(
    feature_net: FeatureNetwork,
    lb: float,
    ub: float,
) -> tuple[float, float]:
    """Compute sound min and max bounds of a univariate feature network on [lb, ub].

    This uses standard layerwise interval bound propagation (IBP), which is
    sound but may be conservative.

    Args:
        feature_net: Univariate feature sub-network.
        lb: Lower bound of input interval.
        ub: Upper bound of input interval.

    Returns:
        (min_val, max_val): Sound output bounds on [lb, ub].
    """
    current_lb = torch.tensor([lb])
    current_ub = torch.tensor([ub])

    for layer in feature_net.net:
        if isinstance(layer, nn.Linear):
            bias = (
                layer.bias.data
                if layer.bias is not None
                else torch.zeros(layer.out_features)
            )
            current_lb, current_ub = _interval_bounds_linear(
                layer.weight.data,
                bias,
                current_lb,
                current_ub,
            )
        elif isinstance(layer, nn.ReLU):
            current_lb, current_ub = _interval_bounds_relu(current_lb, current_ub)

    return current_lb.item(), current_ub.item()


def compute_feature_bounds_batch(
    feature_net: FeatureNetwork,
    lb: float,
    ub: float,
    device: torch.device | None = None,
) -> tuple[float, float]:
    """Same as compute_feature_bounds but device-aware."""
    if device is None:
        device = next(feature_net.parameters()).device

    current_lb = torch.tensor([lb], device=device)
    current_ub = torch.tensor([ub], device=device)

    with torch.no_grad():
        for layer in feature_net.net:
            if isinstance(layer, nn.Linear):
                bias = (
                    layer.bias.data
                    if layer.bias is not None
                    else torch.zeros(layer.out_features, device=device)
                )
                current_lb, current_ub = _interval_bounds_linear(
                    layer.weight.data,
                    bias,
                    current_lb,
                    current_ub,
                )
            elif isinstance(layer, nn.ReLU):
                current_lb, current_ub = _interval_bounds_relu(current_lb, current_ub)

    return current_lb.item(), current_ub.item()


def check_sufficiency(
    model: NAM,
    x: torch.Tensor,
    S: set[int],
    eps: float,
) -> bool:
    """Check if feature set S is a sufficient explanation for input x.

    A set S is sufficient if for ALL perturbations of features NOT in S
    (within eps L-inf ball), the prediction remains the same.

    For NAM: f(x) = bias + sum_i f_i(x_i)
    Features in S are fixed, features not in S can vary in [x_i - eps, x_i + eps].

    Sufficiency holds iff:
      - If f(x) > 0 (class 1): min over free features of f >= 0
        i.e., bias + sum_{i in S} f_i(x_i) + sum_{j not in S} min f_j >= 0
      - If f(x) <= 0 (class 0): max over free features of f <= 0
        i.e., bias + sum_{i in S} f_i(x_i) + sum_{j not in S} max f_j <= 0

    Args:
        model: Trained NAM model.
        x: (num_features,) input sample.
        S: Set of feature indices that are fixed.
        eps: Perturbation radius (L-inf).

    Returns:
        True if S is a sufficient explanation.
    """
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        x = x.to(device)

        logit = model(x.unsqueeze(0)).item()
        pred_class = int(logit > 0)

        fixed_sum = model.bias.item()
        for i in S:
            fi_val = model.feature_contribution(x[i].unsqueeze(0), i).item()
            fixed_sum += fi_val

        free_indices = [j for j in range(model.num_features) if j not in S]

        if pred_class == 1:
            # Need: fixed_sum + sum_{j free} min(f_j) > 0
            worst_case = fixed_sum
            for j in free_indices:
                lb = x[j].item() - eps
                ub = x[j].item() + eps
                min_val, _ = compute_feature_bounds_batch(
                    model.get_feature_network(j),
                    lb,
                    ub,
                    device,
                )
                worst_case += min_val
            return worst_case > 0
        else:
            # Need: fixed_sum + sum_{j free} max(f_j) <= 0
            worst_case = fixed_sum
            for j in free_indices:
                lb = x[j].item() - eps
                ub = x[j].item() + eps
                _, max_val = compute_feature_bounds_batch(
                    model.get_feature_network(j),
                    lb,
                    ub,
                    device,
                )
                worst_case += max_val
            return worst_case <= 0


def verify_lower_bound(
    feature_net: FeatureNetwork,
    lb_input: float,
    ub_input: float,
    threshold: float,
    device: torch.device | None = None,
) -> bool:
    """Verify: for all x in [lb_input, ub_input], f_i(x) >= threshold.

    Args:
        feature_net: Univariate feature sub-network.
        lb_input: Lower bound of input interval.
        ub_input: Upper bound of input interval.
        threshold: Threshold to verify against.
        device: Computation device.

    Returns:
        True if f_i(x) >= threshold for all x in [lb_input, ub_input].
    """
    min_val, _ = compute_feature_bounds_batch(feature_net, lb_input, ub_input, device)
    return min_val >= threshold


def verify_upper_bound(
    feature_net: FeatureNetwork,
    lb_input: float,
    ub_input: float,
    threshold: float,
    device: torch.device | None = None,
) -> bool:
    """Verify: for all x in [lb_input, ub_input], f_i(x) <= threshold.

    Args:
        feature_net: Univariate feature sub-network.
        lb_input: Lower bound of input interval.
        ub_input: Upper bound of input interval.
        threshold: Threshold to verify against.
        device: Computation device.

    Returns:
        True if f_i(x) <= threshold for all x in [lb_input, ub_input].
    """
    _, max_val = compute_feature_bounds_batch(feature_net, lb_input, ub_input, device)
    return max_val <= threshold
