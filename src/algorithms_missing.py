"""
Missing-aware feature acquisition algorithms (Direction 4).

Given a NAM with partially observed features, these algorithms determine the
minimal set of additional features to acquire (observe) so that the prediction
becomes certified (i.e., the output interval does not straddle the decision
threshold).

Algorithms:
  - Greedy acquisition: O(n) — acquire features one at a time by max uncertainty reduction
  - Binary search acquisition: O(log n) — importance-sorted binary search over acquisition prefixes
  - Oracle acquisition: exhaustive search for minimum certifying subset (for validation)
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import torch

from src.nam import NAM
from src.verifier_missing import (
    UncertaintySet,
    certify_prediction,
    compute_feature_uncertainty_contribution,
)


@dataclass
class AcquisitionResult:
    """Result container for missing-aware feature acquisition algorithms.

    Attributes:
        acquired: Set of newly acquired (observed) feature indices.
        size: Number of features acquired.
        time_seconds: Wall-clock execution time.
        num_queries: Number of certification queries issued.
        is_certified: Whether the prediction is certified after acquisition.
        predicted_class: Certified class (1, 0, or None if uncertified).
        final_bounds: (f_min, f_max) output bounds after acquisition.
        method: Algorithm name string.
    """

    acquired: set[int]
    size: int
    time_seconds: float
    num_queries: int
    is_certified: bool
    predicted_class: int | None
    final_bounds: tuple[float, float]
    method: str


def greedy_feature_acquisition(
    model: NAM,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
    threshold: float = 0.0,
    k_max: int | None = None,
) -> AcquisitionResult:
    """Greedy feature acquisition by maximum uncertainty reduction.

    Acquires unobserved features one at a time, prioritizing those with the
    largest uncertainty contribution (max |f_i| range over the uncertainty set).
    Stops as soon as the prediction becomes certified, or after acquiring
    k_max features (if provided). O(n) queries.

    Args:
        model: Trained NAM.
        x: Input sample with shape (num_features,).
        observed: Set of initially observed feature indices.
        uncertainty_sets: Interval uncertainty sets for unobserved features.
        threshold: Decision threshold for binary classification.
        k_max: Maximum number of features to acquire (budget). If None, acquire
            all unobserved features until certified.

    Returns:
        AcquisitionResult with the set of newly acquired features.
    """
    start_time = time.perf_counter()
    current_observed = set(observed)
    acquired: "set[int]" = set()
    num_queries = 0


    is_certified, pred_class, f_min, f_max = certify_prediction(
        model, x, current_observed, uncertainty_sets, threshold
    )
    num_queries += 1

    if is_certified:
        elapsed = time.perf_counter() - start_time
        return AcquisitionResult(
            acquired=acquired,
            size=0,
            time_seconds=elapsed,
            num_queries=num_queries,
            is_certified=True,
            predicted_class=pred_class,
            final_bounds=(f_min, f_max),
            method="greedy_acquisition",
        )


    unobserved = [j for j in range(model.num_features) if j not in current_observed]
    contributions = [
        (
            j,
            compute_feature_uncertainty_contribution(
                model, j, uncertainty_sets.bounds[j]
            ),
        )
        for j in unobserved
    ]

    contributions.sort(key=lambda pair: pair[1], reverse=True)

    budget = k_max if k_max is not None else len(contributions)

    for j, _ in contributions[:budget]:
        current_observed = current_observed | {j}
        acquired = acquired | {j}
        is_certified, pred_class, f_min, f_max = certify_prediction(
            model, x, current_observed, uncertainty_sets, threshold
        )
        num_queries += 1
        if is_certified:
            break

    elapsed = time.perf_counter() - start_time
    return AcquisitionResult(
        acquired=acquired,
        size=len(acquired),
        time_seconds=elapsed,
        num_queries=num_queries,
        is_certified=is_certified,
        predicted_class=pred_class,
        final_bounds=(f_min, f_max),
        method="greedy_acquisition",
    )


def binary_search_acquisition(
    model: NAM,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
    threshold: float = 0.0,
) -> AcquisitionResult:
    """Binary search feature acquisition over importance-sorted prefixes.

    Sorts unobserved features by uncertainty contribution (descending), then
    binary searches for the smallest prefix of features whose acquisition
    certifies the prediction. Exploits monotonicity: if acquiring k features
    certifies, acquiring k+1 also certifies. O(log n) queries.

    Args:
        model: Trained NAM.
        x: Input sample with shape (num_features,).
        observed: Set of initially observed feature indices.
        uncertainty_sets: Interval uncertainty sets for unobserved features.
        threshold: Decision threshold for binary classification.

    Returns:
        AcquisitionResult with the set of newly acquired features.
    """
    start_time = time.perf_counter()
    current_observed = set(observed)
    num_queries = 0


    is_certified, pred_class, f_min, f_max = certify_prediction(
        model, x, current_observed, uncertainty_sets, threshold
    )
    num_queries += 1

    if is_certified:
        elapsed = time.perf_counter() - start_time
        return AcquisitionResult(
            acquired=set(),
            size=0,
            time_seconds=elapsed,
            num_queries=num_queries,
            is_certified=True,
            predicted_class=pred_class,
            final_bounds=(f_min, f_max),
            method="binary_search_acquisition",
        )


    unobserved = [j for j in range(model.num_features) if j not in current_observed]
    contributions = [
        (
            j,
            compute_feature_uncertainty_contribution(
                model, j, uncertainty_sets.bounds[j]
            ),
        )
        for j in unobserved
    ]

    contributions.sort(key=lambda pair: pair[1], reverse=True)
    sorted_unobserved = [j for j, _ in contributions]

    n_unobserved = len(sorted_unobserved)


    lo, hi = 1, n_unobserved
    while lo < hi:
        mid = (lo + hi) // 2
        prefix = set(sorted_unobserved[:mid])
        candidate_observed = current_observed | prefix
        is_certified, pred_class, f_min, f_max = certify_prediction(
            model, x, candidate_observed, uncertainty_sets, threshold
        )
        num_queries += 1
        if is_certified:
            hi = mid
        else:
            lo = mid + 1


    acquired = set(sorted_unobserved[:lo])
    final_observed = current_observed | acquired
    is_certified, pred_class, f_min, f_max = certify_prediction(
        model, x, final_observed, uncertainty_sets, threshold
    )
    num_queries += 1

    elapsed = time.perf_counter() - start_time
    return AcquisitionResult(
        acquired=acquired,
        size=len(acquired),
        time_seconds=elapsed,
        num_queries=num_queries,
        is_certified=is_certified,
        predicted_class=pred_class,
        final_bounds=(f_min, f_max),
        method="binary_search_acquisition",
    )


def oracle_feature_acquisition(
    model: NAM,
    x: torch.Tensor,
    observed: set[int],
    uncertainty_sets: UncertaintySet,
    threshold: float = 0.0,
    max_subset_size: int = 5,
) -> AcquisitionResult:
    """Exhaustive search for the minimum certifying feature subset.

    Tries all subsets of unobserved features in increasing size order to find
    the true minimum acquisition set.  Used to validate greedy optimality
    (Theorem 5) — not intended for production use.

    Complexity: O(sum_{k=1}^{max_subset_size} C(n_missing, k)) certification
    queries.  Capped at max_subset_size to avoid combinatorial explosion.

    Args:
        model: Trained NAM.
        x: Input sample with shape (num_features,).
        observed: Set of initially observed feature indices.
        uncertainty_sets: Interval uncertainty sets for unobserved features.
        threshold: Decision threshold for binary classification.
        max_subset_size: Maximum subset size to enumerate (default 5).

    Returns:
        AcquisitionResult with the minimum certifying subset found.
    """
    start_time = time.perf_counter()
    num_queries = 0

    # Check if already certified
    is_certified, pred_class, f_min, f_max = certify_prediction(
        model, x, observed, uncertainty_sets, threshold
    )
    num_queries += 1
    if is_certified:
        return AcquisitionResult(
            acquired=set(),
            size=0,
            time_seconds=time.perf_counter() - start_time,
            num_queries=num_queries,
            is_certified=True,
            predicted_class=pred_class,
            final_bounds=(f_min, f_max),
            method="oracle_acquisition",
        )

    unobserved = [j for j in range(model.num_features) if j not in observed]
    cap = min(max_subset_size, len(unobserved))

    for k in range(1, cap + 1):
        for subset in itertools.combinations(unobserved, k):
            candidate = observed | set(subset)
            is_certified, pred_class, f_min, f_max = certify_prediction(
                model, x, candidate, uncertainty_sets, threshold
            )
            num_queries += 1
            if is_certified:
                return AcquisitionResult(
                    acquired=set(subset),
                    size=k,
                    time_seconds=time.perf_counter() - start_time,
                    num_queries=num_queries,
                    is_certified=True,
                    predicted_class=pred_class,
                    final_bounds=(f_min, f_max),
                    method="oracle_acquisition",
                )

    # Exhausted budget without certification
    return AcquisitionResult(
        acquired=set(),
        size=0,
        time_seconds=time.perf_counter() - start_time,
        num_queries=num_queries,
        is_certified=False,
        predicted_class=None,
        final_bounds=(f_min, f_max),
        method="oracle_acquisition",
    )
