"""Rashomon set analysis for Neural Additive Models.

Measures the size and stability of the Rashomon set (set of near-optimal models)
for identifiable vs vanilla NAMs.  Key claim: centering constraints reduce the
effective Rashomon set by eliminating d-1 degrees of freedom corresponding to
constant shifts across shape functions.

Metrics computed:
  - Prediction disagreement: fraction of test points with class ambiguity
  - Prediction variance: logit variance across seeds (Rashomon volume proxy)
  - Shape function distance: mean pairwise |f_i^{(a)} - f_i^{(b)}|
  - Explanation disagreement: fraction of test points where top-k features differ
  - Quantitative bounds: epsilon-ball size ratio and disagreement upper bound

Reference:
  - Semenova et al., 2025: Rashomon sets in ML pipelines
  - Marx et al., ICML 2020: Predictive multiplicity in classification
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.identifiability import compute_shape_function_distance
from src.nam import NAM


@dataclass
class RashomonMetrics:
    """Summary statistics of a Rashomon set analysis.

    Attributes:
        prediction_disagreement: Fraction of test points where at least two
            models in the ensemble predict different classes.
        prediction_variance: Mean variance of logits across models (proxy for
            Rashomon set volume).
        mean_shape_distance: Mean per-feature shape function distance averaged
            over all model pairs.
        max_logit_range: Maximum logit range (max - min across models) for any
            single test point.
        explanation_disagreement: Fraction of test points where the top-k
            important features differ across at least two models.
    """

    prediction_disagreement: float
    prediction_variance: float
    mean_shape_distance: float
    max_logit_range: float
    explanation_disagreement: float


@dataclass
class QuantitativeRashomonBounds:
    """Quantitative bounds for centered vs unconstrained Rashomon sets.

    Attributes:
        epsilon_ball_size_ratio_upper_bound: Upper bound on the local size ratio
            |R_eps(centered)| / |R_eps(unconstrained)|.
        centered_prediction_disagreement: Empirical disagreement for centered
            ensemble.
        unconstrained_prediction_disagreement: Empirical disagreement for
            unconstrained ensemble.
        disagreement_upper_bound_centered: Theoretical upper bound
            C * sqrt(sum_i eta_i^2) for centered disagreement.
        empirical_disagreement_reduction: Non-negative empirical reduction in
            disagreement from unconstrained to centered.
        centering_error_l2_norm: L2 norm sqrt(sum_i eta_i^2), where eta_i is
            mean absolute centering error across centered models.
    """

    epsilon_ball_size_ratio_upper_bound: float
    centered_prediction_disagreement: float
    unconstrained_prediction_disagreement: float
    disagreement_upper_bound_centered: float
    empirical_disagreement_reduction: float
    centering_error_l2_norm: float


def compute_ensemble_logits(
    models: list[NAM],
    X: torch.Tensor,
) -> torch.Tensor:
    """Compute logits from all models in the ensemble.

    Args:
        models: List of trained NAM models.
        X: Test data of shape (num_samples, num_features).

    Returns:
        Tensor of shape (num_models, num_samples) with logits.
    """
    all_logits: list[torch.Tensor] = []
    for model in models:
        model.eval()
        dev = next(model.parameters()).device
        X_dev = X.to(dev)
        with torch.no_grad():
            logits = model(X_dev)
            all_logits.append(logits.cpu())
    return torch.stack(all_logits, dim=0)


def compute_prediction_disagreement(
    models: list[NAM],
    X: torch.Tensor,
    threshold: float = 0.0,
) -> float:
    """Fraction of test points where models disagree on predicted class.

    Args:
        models: List of trained NAM models.
        X: Test data of shape (num_samples, num_features).
        threshold: Decision boundary for binary classification.

    Returns:
        Float in [0, 1] indicating fraction of disagreement.
    """
    logits = compute_ensemble_logits(models, X)
    predictions = (logits > threshold).int()
    # Disagreement = at least one model differs from another
    disagree = predictions.max(dim=0).values != predictions.min(dim=0).values
    return float(disagree.float().mean().item())


def compute_prediction_variance(
    models: list[NAM],
    X: torch.Tensor,
) -> float:
    """Mean variance of logits across models (Rashomon volume proxy).

    Args:
        models: List of trained NAM models.
        X: Test data of shape (num_samples, num_features).

    Returns:
        Mean variance across test points.
    """
    logits = compute_ensemble_logits(models, X)
    per_point_var = logits.var(dim=0)
    return float(per_point_var.mean().item())


def compute_max_logit_range(
    models: list[NAM],
    X: torch.Tensor,
) -> float:
    """Maximum logit range across models for any test point.

    Args:
        models: List of trained NAM models.
        X: Test data of shape (num_samples, num_features).

    Returns:
        Maximum (max_logit - min_logit) across all test points.
    """
    logits = compute_ensemble_logits(models, X)
    ranges = logits.max(dim=0).values - logits.min(dim=0).values
    return float(ranges.max().item())


def compute_mean_pairwise_shape_distance(
    models: list[NAM],
    X: torch.Tensor,
) -> dict[int, float]:
    """Mean pairwise shape function distance across all model pairs.

    Args:
        models: List of trained NAM models.
        X: Test data of shape (num_samples, num_features).

    Returns:
        Mapping feature_index -> mean distance averaged over all pairs.
    """
    n_models = len(models)
    if n_models < 2:
        num_features = models[0].num_features if models else 0
        return {i: 0.0 for i in range(num_features)}

    accumulated: dict[int, float] = {}
    n_pairs = 0

    for a in range(n_models):
        for b in range(a + 1, n_models):
            distances = compute_shape_function_distance(models[a], models[b], X)
            for feat_idx, dist in distances.items():
                accumulated[feat_idx] = accumulated.get(feat_idx, 0.0) + dist
            n_pairs += 1

    return {k: v / n_pairs for k, v in accumulated.items()}


def compute_explanation_disagreement(
    models: list[NAM],
    X: torch.Tensor,
    top_k: int = 3,
) -> float:
    """Fraction of test points where top-k important features differ.

    Feature importance is defined as |f_i(x_i)| for each model.

    Args:
        models: List of trained NAM models.
        X: Test data of shape (num_samples, num_features).
        top_k: Number of top features to compare.

    Returns:
        Float in [0, 1] indicating fraction of explanation disagreement.
    """
    n_models = len(models)
    n_samples = X.shape[0]
    num_features = models[0].num_features

    top_k = min(top_k, num_features)

    # Collect top-k feature sets for each model and sample
    all_topk: list[torch.Tensor] = []  # (n_models, n_samples, top_k)
    for model in models:
        model.eval()
        dev = next(model.parameters()).device
        X_dev = X.to(dev)
        with torch.no_grad():
            contributions = torch.zeros(n_samples, num_features)
            for i in range(num_features):
                contributions[:, i] = (
                    model.feature_contribution(X_dev[:, i], i).squeeze(-1).abs().cpu()
                )
            topk_indices = contributions.topk(top_k, dim=1).indices
            all_topk.append(topk_indices)

    topk_stack = torch.stack(all_topk, dim=0)  # (n_models, n_samples, top_k)

    # For each test point, check if all models agree on top-k features
    disagree_count = 0
    for s in range(n_samples):
        reference_set = set(topk_stack[0, s].tolist())
        for m in range(1, n_models):
            other_set = set(topk_stack[m, s].tolist())
            if reference_set != other_set:
                disagree_count += 1
                break

    return disagree_count / n_samples


def analyze_rashomon_set(
    models: list[NAM],
    X: torch.Tensor,
    threshold: float = 0.0,
    top_k: int = 3,
) -> RashomonMetrics:
    """Full Rashomon set analysis for a model ensemble.

    Args:
        models: List of trained NAM models (typically from different seeds).
        X: Test data of shape (num_samples, num_features).
        threshold: Decision boundary for classification.
        top_k: Number of top features for explanation disagreement.

    Returns:
        RashomonMetrics summarizing ensemble diversity.
    """
    pred_disagree = compute_prediction_disagreement(models, X, threshold)
    pred_var = compute_prediction_variance(models, X)
    max_range = compute_max_logit_range(models, X)
    shape_dists = compute_mean_pairwise_shape_distance(models, X)
    mean_shape_dist = (
        sum(shape_dists.values()) / len(shape_dists) if shape_dists else 0.0
    )
    expl_disagree = compute_explanation_disagreement(models, X, top_k)

    return RashomonMetrics(
        prediction_disagreement=pred_disagree,
        prediction_variance=pred_var,
        mean_shape_distance=mean_shape_dist,
        max_logit_range=max_range,
        explanation_disagreement=expl_disagree,
    )


def compute_centering_error_vector(
    models: list[NAM],
    X: torch.Tensor,
) -> torch.Tensor:
    """Compute per-feature mean absolute centering error.

    Args:
        models: List of centered NAM models.
        X: Reference data of shape (num_samples, num_features).

    Returns:
        Tensor of shape (num_features,) with eta_i estimates:
        eta_i = mean_m |E_X[f_i^{(m)}(X_i)]|.
    """
    if not models:
        return torch.zeros(0)

    num_features = models[0].num_features
    errors = torch.zeros(num_features)

    for model in models:
        model.eval()
        dev = next(model.parameters()).device
        X_dev = X.to(dev)
        with torch.no_grad():
            for i in range(num_features):
                contrib = model.feature_contribution(X_dev[:, i], i).squeeze(-1)
                errors[i] += contrib.mean().abs().cpu()

    return errors / len(models)


def compute_rashomon_size_ratio_upper_bound(
    epsilon_ball_radius: float,
    dimension: int,
    fiber_constant: float = 1.0,
) -> float:
    """Upper bound for |R_eps(centered)| / |R_eps(unconstrained)|.

    Uses the theorem-scale proxy C_fib * eps^(d-1).

    Args:
        epsilon_ball_radius: Local epsilon-ball radius.
        dimension: Number of additive features d.
        fiber_constant: Geometry-dependent constant C_fib.

    Returns:
        Upper bound on centered/unconstrained Rashomon size ratio.
    """
    if epsilon_ball_radius < 0:
        raise ValueError("epsilon_ball_radius must be non-negative")
    if dimension < 1:
        raise ValueError("dimension must be >= 1")
    if fiber_constant < 0:
        raise ValueError("fiber_constant must be non-negative")

    return fiber_constant * (epsilon_ball_radius ** max(0, dimension - 1))


def compute_prediction_disagreement_upper_bound(
    centering_errors: torch.Tensor,
    margin_constant: float,
) -> float:
    """Upper bound C * sqrt(sum_i eta_i^2) for centered disagreement.

    Args:
        centering_errors: Tensor [eta_1, ..., eta_d].
        margin_constant: Margin constant C (e.g., 2*kappa).

    Returns:
        Upper bound, clipped to [0, 1].
    """
    if margin_constant < 0:
        raise ValueError("margin_constant must be non-negative")

    l2_norm = float(torch.linalg.vector_norm(centering_errors, ord=2).item())
    return min(1.0, margin_constant * l2_norm)


def analyze_quantitative_rashomon_bounds(
    centered_models: list[NAM],
    unconstrained_models: list[NAM],
    X: torch.Tensor,
    epsilon_ball_radius: float,
    margin_constant: float,
    threshold: float = 0.0,
    fiber_constant: float = 1.0,
) -> QuantitativeRashomonBounds:
    """Compute theorem-aligned quantitative Rashomon bounds and diagnostics.

    Args:
        centered_models: Ensemble trained with centering constraints.
        unconstrained_models: Ensemble without centering constraints.
        X: Evaluation inputs of shape (num_samples, num_features).
        epsilon_ball_radius: Local epsilon-ball radius.
        margin_constant: Constant in disagreement upper bound.
        threshold: Logit threshold for class prediction.
        fiber_constant: Geometry-dependent constant in size-ratio bound.

    Returns:
        QuantitativeRashomonBounds dataclass with theoretical and empirical
        comparisons.
    """
    if not centered_models:
        raise ValueError("centered_models must be non-empty")
    if not unconstrained_models:
        raise ValueError("unconstrained_models must be non-empty")

    dimension = centered_models[0].num_features
    size_ratio_ub = compute_rashomon_size_ratio_upper_bound(
        epsilon_ball_radius=epsilon_ball_radius,
        dimension=dimension,
        fiber_constant=fiber_constant,
    )

    centered_dis = compute_prediction_disagreement(centered_models, X, threshold)
    unconstrained_dis = compute_prediction_disagreement(
        unconstrained_models,
        X,
        threshold,
    )

    centering_errors = compute_centering_error_vector(centered_models, X)
    disagreement_ub = compute_prediction_disagreement_upper_bound(
        centering_errors=centering_errors,
        margin_constant=margin_constant,
    )
    reduction = max(0.0, unconstrained_dis - centered_dis)
    l2_error = float(torch.linalg.vector_norm(centering_errors, ord=2).item())

    return QuantitativeRashomonBounds(
        epsilon_ball_size_ratio_upper_bound=size_ratio_ub,
        centered_prediction_disagreement=centered_dis,
        unconstrained_prediction_disagreement=unconstrained_dis,
        disagreement_upper_bound_centered=disagreement_ub,
        empirical_disagreement_reduction=reduction,
        centering_error_l2_norm=l2_error,
    )
