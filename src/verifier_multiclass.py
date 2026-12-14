from __future__ import annotations

import torch

from src.nam_multiclass import NAMMultiClass
from src.verifier_missing import UncertaintySet, compute_feature_bounds_batch


def compute_missing_bounds_multiclass(
    model: NAMMultiClass,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
) -> list[tuple[float, float]]:
    model.eval()
    bounds: list[tuple[float, float]] = []
    with torch.no_grad():
        device = next(model.parameters()).device
        x = x.to(device)

        for class_idx in range(model.num_classes):
            lower = float(model.get_class_bias(class_idx).item())
            upper = float(model.get_class_bias(class_idx).item())

            for feature_idx in observed:
                contribution = model.feature_contribution(
                    x[feature_idx].unsqueeze(0),
                    class_idx,
                    feature_idx,
                ).item()
                lower += contribution
                upper += contribution

            for feature_idx in range(model.num_features):
                if feature_idx in observed:
                    continue
                if feature_idx not in uncertainty_sets.bounds:
                    raise KeyError(
                        f"Missing uncertainty interval for feature {feature_idx}."
                    )
                lb, ub = uncertainty_sets.bounds[feature_idx]
                min_val, max_val = compute_feature_bounds_batch(
                    model.get_feature_network(class_idx, feature_idx),
                    lb,
                    ub,
                    device,
                )
                lower += min_val
                upper += max_val

            bounds.append((lower, upper))

    return bounds


def certify_prediction_multiclass(
    model: NAMMultiClass,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
) -> tuple[bool, set[int], list[tuple[float, float]]]:
    bounds = compute_missing_bounds_multiclass(model, x, observed, uncertainty_sets)
    certified_classes: set[int] = set()

    for class_idx, (lower, _) in enumerate(bounds):
        max_other_upper = float("-inf")
        for other_idx, (_, other_upper) in enumerate(bounds):
            if other_idx == class_idx:
                continue
            if other_upper > max_other_upper:
                max_other_upper = other_upper
        if lower > max_other_upper:
            certified_classes.add(class_idx)

    return len(certified_classes) > 0, certified_classes, bounds


def conformal_predict_multiclass(
    model: NAMMultiClass,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
    threshold: float,
) -> tuple[set[int], float]:
    bounds = compute_missing_bounds_multiclass(model, x, observed, uncertainty_sets)
    prediction_set: set[int] = set()
    min_adjusted_gap = float("inf")

    for class_idx, (_, upper) in enumerate(bounds):
        max_other_lower = float("-inf")
        for other_idx, (other_lower, _) in enumerate(bounds):
            if other_idx == class_idx:
                continue
            if other_lower > max_other_lower:
                max_other_lower = other_lower

        adjusted_gap = max_other_lower - upper
        if adjusted_gap <= threshold:
            prediction_set.add(class_idx)
        if adjusted_gap < min_adjusted_gap:
            min_adjusted_gap = adjusted_gap

    if min_adjusted_gap == float("inf"):
        min_adjusted_gap = 0.0
    return prediction_set, float(min_adjusted_gap)
