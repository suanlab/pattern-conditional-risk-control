"""
Algorithms from "Provably Explaining Neural Additive Models" (Bassan et al., ICLR 2026).

Algorithm 2: Parallel Interval Importance Sorting (preprocessing)
Algorithm 3: Greedy Cardinally-Minimal Linear Explanation Search
Algorithm 4: Greedy Cardinally-Minimal Logarithmic Explanation Search (main contribution)

Baselines:
  - Lexicographic: Algorithm 1 with arbitrary feature order
  - Sensitivity: Algorithm 1 with gradient-based feature order
  - Sampling: Replace verifier with sampling-based sufficiency check
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from src.nam import NAM
from src.verifier import check_sufficiency, compute_feature_bounds_batch


@dataclass
class ExplanationResult:
    explanation: set[int]
    size: int
    time_seconds: float
    num_verification_queries: int
    method: str


def _compute_importance_interval(
    model: NAM,
    x: torch.Tensor,
    feature_idx: int,
    eps: float,
    device: torch.device,
) -> tuple[float, float]:
    """Compute the importance interval [delta_l, delta_u] for feature i.

    delta_l = f_i(x_i) - min_{x_i' in B(x_i, eps)} f_i(x_i')
    delta_u = f_i(x_i) - max_{x_i' in B(x_i, eps)} f_i(x_i')

    Large delta_l => feature can hurt the prediction a lot if perturbed.
    """
    fi_at_x = model.feature_contribution(
        x[feature_idx].unsqueeze(0), feature_idx
    ).item()

    lb_input = x[feature_idx].item() - eps
    ub_input = x[feature_idx].item() + eps
    min_val, max_val = compute_feature_bounds_batch(
        model.get_feature_network(feature_idx),
        lb_input,
        ub_input,
        device,
    )

    delta_l = fi_at_x - min_val
    delta_u = fi_at_x - max_val
    return delta_l, delta_u


def algorithm2_importance_sorting(
    model: NAM,
    x: torch.Tensor,
    eps: float,
) -> list[int]:
    """Algorithm 2: Parallel Interval Importance Sorting.

    Computes importance intervals for each feature and returns features
    sorted in ascending order of importance (least important first).

    Features with larger importance intervals (larger delta_l) are more
    critical for maintaining the prediction, so they appear LAST in the
    ordering (i.e., they are the ones we want to KEEP).

    Returns:
        Feature indices sorted from least to most important.
    """
    device = next(model.parameters()).device
    n = model.num_features

    intervals = []
    for i in range(n):
        delta_l, delta_u = _compute_importance_interval(model, x, i, eps, device)
        intervals.append((delta_l, delta_u))

    sorted_indices = sorted(
        range(n),
        key=lambda i: intervals[i][0],
        reverse=True,
    )

    return sorted_indices


def algorithm1_greedy_subset_minimal(
    model: NAM,
    x: torch.Tensor,
    eps: float,
    feature_order: list[int] | None = None,
) -> ExplanationResult:
    """Algorithm 1: Greedy Subset-Minimal Explanation Search.

    Starts with all features and greedily removes features one by one
    if the remaining set is still sufficient.

    Args:
        model: Trained NAM.
        x: Input sample.
        eps: Perturbation radius.
        feature_order: Order in which to try removing features.
                       If None, uses default order [0, 1, ..., n-1].
    """
    start_time = time.time()
    n = model.num_features
    if feature_order is None:
        feature_order = list(range(n))

    S = set(range(n))
    num_queries = 0

    for i in feature_order:
        candidate = S - {i}
        num_queries += 1
        if check_sufficiency(model, x, candidate, eps):
            S = candidate

    elapsed = time.time() - start_time
    return ExplanationResult(
        explanation=S,
        size=len(S),
        time_seconds=elapsed,
        num_verification_queries=num_queries,
        method="greedy_subset_minimal",
    )


def algorithm3_linear_cardinally_minimal(
    model: NAM,
    x: torch.Tensor,
    eps: float,
) -> ExplanationResult:
    """Algorithm 3: Greedy Cardinally-Minimal Linear Explanation Search.
    Uses Algorithm 2's importance ordering (descending: most important first),
    then greedily removes features from least to most important. O(n) queries.
    """
    start_time = time.time()
    sorted_features = algorithm2_importance_sorting(model, x, eps)
    S = set(range(model.num_features))
    num_queries = 0
    for i in reversed(sorted_features):  # least important first
        candidate = S - {i}
        num_queries += 1
        if check_sufficiency(model, x, candidate, eps):
            S = candidate
    elapsed = time.time() - start_time
    return ExplanationResult(
        explanation=S,
        size=len(S),
        time_seconds=elapsed,
        num_verification_queries=num_queries,
        method="linear_cardinally_minimal",
    )


def algorithm4_logarithmic_cardinally_minimal(
    model: NAM,
    x: torch.Tensor,
    eps: float,
) -> ExplanationResult:
    """Algorithm 4: Greedy Cardinally-Minimal Logarithmic Explanation Search.
    Main contribution. Binary search over sorted feature list for the smallest
    sufficient prefix of most-important features. O(log n) verification queries.
    We check prefixes sorted_features[:m] (top-m features) for sufficiency.
    Monotonic: if top-m is sufficient, top-(m+1) is also sufficient.
    """
    start_time = time.time()
    sorted_features = algorithm2_importance_sorting(model, x, eps)
    n = model.num_features
    lo, hi = 1, n
    num_queries = 0
    while lo < hi:
        mid = (lo + hi) // 2
        prefix = set(sorted_features[:mid])
        num_queries += 1
        if check_sufficiency(model, x, prefix, eps):
            hi = mid
        else:
            lo = mid + 1
    S = set(sorted_features[:lo])
    num_queries += 1
    if not check_sufficiency(model, x, S, eps):
        S = set(range(n))
    elapsed = time.time() - start_time
    return ExplanationResult(
        explanation=S,
        size=len(S),
        time_seconds=elapsed,
        num_verification_queries=num_queries,
        method="logarithmic_cardinally_minimal",
    )


def baseline_lexicographic(
    model: NAM,
    x: torch.Tensor,
    eps: float,
) -> ExplanationResult:
    """Baseline: Algorithm 1 with fixed arbitrary (lexicographic) feature order."""
    result = algorithm1_greedy_subset_minimal(model, x, eps, feature_order=None)
    result.method = "lexicographic"
    return result


def baseline_sensitivity(
    model: NAM,
    x: torch.Tensor,
    eps: float,
) -> ExplanationResult:
    """Baseline: Algorithm 1 with features sorted by local gradient magnitude.

    Features with smaller gradients are tried for removal first.
    """
    x_input = x.unsqueeze(0).clone().detach().requires_grad_(True)
    model.eval()
    logit = model(x_input)
    logit.backward()

    assert x_input.grad is not None
    grad = x_input.grad.squeeze(0).abs()
    feature_order = torch.argsort(grad).tolist()

    result = algorithm1_greedy_subset_minimal(
        model, x, eps, feature_order=feature_order
    )
    result.method = "sensitivity"
    return result


def baseline_sampling(
    model: NAM,
    x: torch.Tensor,
    eps: float,
    num_samples: int = 1000,
) -> ExplanationResult:
    """Baseline: sampling-based sufficiency check instead of verification.

    Replaces formal verification with Monte Carlo sampling:
    samples random perturbations to check if prediction changes.
    """
    start_time = time.time()
    device = next(model.parameters()).device
    n = model.num_features
    pred_class = model.predict(x.unsqueeze(0)).item()

    def sampling_sufficiency(S: set[int]) -> bool:
        x_batch = x.unsqueeze(0).repeat(num_samples, 1).to(device)
        free_indices = [j for j in range(n) if j not in S]
        if not free_indices:
            return True
        noise = torch.zeros_like(x_batch)
        for j in free_indices:
            noise[:, j] = torch.empty(num_samples, device=device).uniform_(-eps, eps)
        perturbed = x_batch + noise
        preds = model.predict(perturbed)
        return (preds == pred_class).all().item()

    sorted_features = list(range(n))
    S = set(range(n))
    num_queries = 0

    for i in sorted_features:
        candidate = S - {i}
        num_queries += 1
        if sampling_sufficiency(candidate):
            S = candidate

    elapsed = time.time() - start_time
    return ExplanationResult(
        explanation=S,
        size=len(S),
        time_seconds=elapsed,
        num_verification_queries=num_queries,
        method="sampling",
    )
