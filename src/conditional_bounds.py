"""
Calibrated context-adaptive uncertainty bounds.

Extends marginal quantile uncertainty sets with:
  1. Conditional Gaussian bounds: narrower intervals by exploiting observed
     feature values via the Gaussian conditional distribution.
  2. KNN conditional bounds: non-parametric conditional quantile estimation.
  3. DKW-calibrated quantile selection: distribution-free coverage guarantee
     for the uncertainty set width.

Under Gaussian feature distributions, conditioning reduces variance
(Proposition: Var(X_j | X_obs) ≤ Var(X_j)), yielding strictly tighter
uncertainty intervals whenever features are correlated.  Combined with
certification monotonicity (tighter sets → tighter output bounds), this
improves certification coverage without sacrificing soundness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import norm

from src.verifier_missing import UncertaintySet


class ConditionalMethod(str, Enum):
    MARGINAL = "marginal"
    CONDITIONAL_GAUSSIAN = "conditional_gaussian"
    KNN_CONDITIONAL = "knn_conditional"


@dataclass
class BoundsComparison:
    """Comparison of marginal vs conditional bounds for one sample."""

    feature_idx: int
    marginal_width: float
    conditional_width: float
    tightening_ratio: float  # conditional / marginal (≤1)
    marginal_interval: tuple[float, float]
    conditional_interval: tuple[float, float]


class ConditionalBoundsEstimator:
    """Estimates context-adaptive uncertainty bounds from training data.

    Provides two conditional estimation methods:
      - conditional_gaussian: parametric, assumes joint Gaussian features.
        Fast and provides variance-reduction guarantee.
      - knn_conditional: non-parametric, uses k-nearest neighbors.
        More robust to non-Gaussian features but slower.

    Also provides DKW-calibrated marginal intervals with distribution-free
    coverage guarantees.
    """

    def __init__(
        self,
        method: ConditionalMethod = ConditionalMethod.CONDITIONAL_GAUSSIAN,
        knn_k: int = 50,
    ) -> None:
        self.method = method
        self.knn_k = knn_k
        self._mean: NDArray[np.float64] | None = None
        self._cov: NDArray[np.float64] | None = None
        self._cov_inv: NDArray[np.float64] | None = None
        self._X_train_np: NDArray[np.float64] | None = None
        self._n_features: int = 0
        self._n_samples: int = 0
        self._fitted = False

    def fit(self, X_train: torch.Tensor) -> ConditionalBoundsEstimator:
        """Fit the estimator from training data.

        Args:
            X_train: Training features with shape (n_samples, n_features).
        """
        X_np = (
            X_train.numpy()
            if isinstance(X_train, torch.Tensor)
            else np.asarray(X_train, dtype=np.float64)
        )
        X_np = np.asarray(X_np, dtype=np.float64)
        self._X_train_np = X_np
        self._n_samples, self._n_features = X_np.shape
        self._mean = X_np.mean(axis=0)

        if self.method == ConditionalMethod.CONDITIONAL_GAUSSIAN:
            self._cov = np.cov(X_np, rowvar=False, ddof=1)
            if self._n_features == 1:
                self._cov = self._cov.reshape(1, 1)
            reg = 1e-6 * np.eye(self._n_features)
            try:
                self._cov_inv = np.linalg.inv(self._cov + reg)
            except np.linalg.LinAlgError:
                self._cov_inv = np.linalg.pinv(self._cov + reg)

        self._fitted = True
        return self

    def build_uncertainty_set(
        self,
        x: torch.Tensor,
        observed: set[int],
        q_low: float = 0.1,
        q_high: float = 0.9,
        dkw_alpha: float | None = None,
    ) -> UncertaintySet:
        """Build an UncertaintySet using the configured conditional method.

        Args:
            x: Input sample with shape (num_features,).
            observed: Set of observed feature indices.
            q_low: Lower quantile for uncertainty interval.
            q_high: Upper quantile for uncertainty interval.
            dkw_alpha: If provided, widen quantiles by DKW margin for
                distribution-free coverage guarantee (confidence 1 - dkw_alpha).

        Returns:
            UncertaintySet with conditional or marginal bounds for missing features.
        """
        if not self._fitted:
            raise RuntimeError("Estimator not fitted. Call fit() first.")

        missing = [j for j in range(self._n_features) if j not in observed]
        if not missing:
            return UncertaintySet(bounds={})

        bounds: dict[int, tuple[float, float]] = {}
        for j in missing:
            if dkw_alpha is not None:
                margin = self.dkw_margin(self._n_samples, dkw_alpha)
                effective_q_low = max(0.0, q_low - margin)
                effective_q_high = min(1.0, q_high + margin)
            else:
                effective_q_low = q_low
                effective_q_high = q_high

            bounds[j] = self._compute_interval(
                feature_idx=j,
                observed=observed,
                observed_values=x,
                q_low=effective_q_low,
                q_high=effective_q_high,
            )

        return UncertaintySet(bounds=bounds)

    def build_marginal_uncertainty_set(
        self,
        observed: set[int],
        q_low: float = 0.1,
        q_high: float = 0.9,
        dkw_alpha: float | None = None,
    ) -> UncertaintySet:
        """Build a marginal UncertaintySet (ignores observed values).

        Args:
            observed: Set of observed feature indices.
            q_low: Lower quantile for uncertainty interval.
            q_high: Upper quantile for uncertainty interval.
            dkw_alpha: If provided, widen quantiles by DKW margin.

        Returns:
            Marginal UncertaintySet for missing features.
        """
        if not self._fitted:
            raise RuntimeError("Estimator not fitted. Call fit() first.")
        X_train_np = self._X_train_np
        if X_train_np is None:
            raise RuntimeError("Estimator not fitted. Call fit() first.")

        missing = [j for j in range(self._n_features) if j not in observed]
        if not missing:
            return UncertaintySet(bounds={})

        bounds: dict[int, tuple[float, float]] = {}
        for j in missing:
            if dkw_alpha is not None:
                margin = self.dkw_margin(self._n_samples, dkw_alpha)
                effective_q_low = max(0.0, q_low - margin)
                effective_q_high = min(1.0, q_high + margin)
            else:
                effective_q_low = q_low
                effective_q_high = q_high

            feature_values = X_train_np[:, j]
            lb = float(np.quantile(feature_values, effective_q_low))
            ub = float(np.quantile(feature_values, effective_q_high))
            bounds[j] = (lb, ub)

        return UncertaintySet(bounds=bounds)

    def compare_bounds(
        self,
        x: torch.Tensor,
        observed: set[int],
        q_low: float = 0.1,
        q_high: float = 0.9,
    ) -> list[BoundsComparison]:
        """Compare marginal vs conditional bounds for missing features.

        Args:
            x: Input sample with shape (num_features,).
            observed: Set of observed feature indices.
            q_low: Lower quantile.
            q_high: Upper quantile.

        Returns:
            List of BoundsComparison for each missing feature.
        """
        missing = [j for j in range(self._n_features) if j not in observed]

        marginal_set = self.build_marginal_uncertainty_set(observed, q_low, q_high)
        conditional_set = self.build_uncertainty_set(x, observed, q_low, q_high)

        results: list[BoundsComparison] = []
        for j in missing:
            m_lb, m_ub = marginal_set.bounds[j]
            c_lb, c_ub = conditional_set.bounds[j]
            m_width = m_ub - m_lb
            c_width = c_ub - c_lb
            ratio = c_width / m_width if m_width > 1e-12 else 1.0

            results.append(BoundsComparison(
                feature_idx=j,
                marginal_width=m_width,
                conditional_width=c_width,
                tightening_ratio=ratio,
                marginal_interval=(m_lb, m_ub),
                conditional_interval=(c_lb, c_ub),
            ))

        return results

    def _compute_interval(
        self,
        feature_idx: int,
        observed: set[int],
        observed_values: torch.Tensor,
        q_low: float,
        q_high: float,
    ) -> tuple[float, float]:
        """Compute uncertainty interval for one missing feature."""
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError(
                f"Quantiles must satisfy 0 <= q_low < q_high <= 1, "
                f"got q_low={q_low}, q_high={q_high}"
            )
        if not observed or self.method == ConditionalMethod.MARGINAL:
            return self._marginal_quantile(feature_idx, q_low, q_high)

        if self.method == ConditionalMethod.CONDITIONAL_GAUSSIAN:
            return self._conditional_gaussian_interval(
                feature_idx, observed, observed_values, q_low, q_high
            )
        if self.method == ConditionalMethod.KNN_CONDITIONAL:
            return self._knn_conditional_interval(
                feature_idx, observed, observed_values, q_low, q_high
            )

        return self._marginal_quantile(feature_idx, q_low, q_high)

    def _marginal_quantile(
        self, feature_idx: int, q_low: float, q_high: float
    ) -> tuple[float, float]:
        """Empirical marginal quantile interval."""
        X_train_np = self._X_train_np
        if X_train_np is None:
            raise RuntimeError("Estimator not fitted. Call fit() first.")
        vals = X_train_np[:, feature_idx]
        return float(np.quantile(vals, q_low)), float(np.quantile(vals, q_high))

    def _conditional_gaussian_interval(
        self,
        feature_idx: int,
        observed: list[int] | set[int],
        observed_values: torch.Tensor,
        q_low: float,
        q_high: float,
    ) -> tuple[float, float]:
        """Conditional interval under Gaussian assumption.

        Given (X_j, X_obs) ~ N(mu, Sigma), the conditional distribution
        X_j | X_obs = x_obs is Gaussian with:
          mu_cond = mu_j + Sigma_{j,obs} Sigma_{obs,obs}^{-1} (x_obs - mu_obs)
          var_cond = Sigma_{j,j} - Sigma_{j,obs} Sigma_{obs,obs}^{-1} Sigma_{obs,j}

        The interval is [mu_cond + z_{q_low} * sqrt(var_cond),
                         mu_cond + z_{q_high} * sqrt(var_cond)].
        """
        obs_list = sorted(observed)
        if not obs_list:
            return self._marginal_quantile(feature_idx, q_low, q_high)

        obs_vals = (
            observed_values[obs_list].numpy()
            if isinstance(observed_values, torch.Tensor)
            else np.asarray(observed_values[obs_list], dtype=np.float64)
        )

        mean = self._mean
        cov = self._cov
        if mean is None or cov is None:
            raise RuntimeError("Estimator not fitted. Call fit() first.")

        mu_j = mean[feature_idx]
        mu_obs = mean[obs_list]

        j_idx = feature_idx
        sigma_jj = cov[j_idx, j_idx]
        sigma_j_obs = cov[j_idx, obs_list]
        sigma_obs_obs = cov[np.ix_(obs_list, obs_list)]

        reg = 1e-6 * np.eye(len(obs_list))
        try:
            sigma_obs_obs_inv = np.linalg.solve(sigma_obs_obs + reg, np.eye(len(obs_list)))
        except np.linalg.LinAlgError:
            sigma_obs_obs_inv = np.linalg.pinv(sigma_obs_obs + reg)

        mu_cond = mu_j + sigma_j_obs @ sigma_obs_obs_inv @ (obs_vals - mu_obs)
        var_cond = sigma_jj - sigma_j_obs @ sigma_obs_obs_inv @ sigma_j_obs

        var_cond = max(var_cond, 1e-10)
        std_cond = math.sqrt(var_cond)

        z_low = norm.ppf(q_low)
        z_high = norm.ppf(q_high)

        lb = float(mu_cond + z_low * std_cond)
        ub = float(mu_cond + z_high * std_cond)
        return lb, ub

    def _knn_conditional_interval(
        self,
        feature_idx: int,
        observed: list[int] | set[int],
        observed_values: torch.Tensor,
        q_low: float,
        q_high: float,
    ) -> tuple[float, float]:
        """KNN-based conditional quantile interval.

        Finds k nearest neighbors of x_obs in the training data (using
        observed features only) and estimates quantiles of feature j
        among the neighbors.
        """
        obs_list = sorted(observed)
        if not obs_list:
            return self._marginal_quantile(feature_idx, q_low, q_high)

        query = (
            observed_values[obs_list].numpy()
            if isinstance(observed_values, torch.Tensor)
            else np.asarray(observed_values[obs_list], dtype=np.float64)
        )
        X_train_np = self._X_train_np
        if X_train_np is None:
            raise RuntimeError("Estimator not fitted. Call fit() first.")
        ref = X_train_np[:, obs_list]

        k = min(self.knn_k, self._n_samples)
        diffs = ref - query[np.newaxis, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))
        kth = max(0, k - 1)
        nn_indices = np.argpartition(dists, kth)[:k]
        nn_values = X_train_np[nn_indices, feature_idx]

        lb = float(np.quantile(nn_values, q_low))
        ub = float(np.quantile(nn_values, q_high))
        return lb, ub

    @staticmethod
    def dkw_margin(n_samples: int, alpha: float = 0.05) -> float:
        """DKW inequality margin for distribution-free quantile calibration.

        Given n i.i.d. samples, the empirical CDF F_n satisfies:
          P(sup_x |F_n(x) - F(x)| > epsilon) <= 2 * exp(-2 * n * epsilon^2)

        Returns epsilon such that the empirical quantile interval
        [Qhat_{p - eps}, Qhat_{p + eps}] covers the true quantile range
        with probability >= 1 - alpha.

        Args:
            n_samples: Number of training samples.
            alpha: Calibration failure probability (default 0.05).

        Returns:
            DKW margin epsilon.
        """
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        return math.sqrt(math.log(2.0 / alpha) / (2.0 * n_samples))

    def gaussianity_diagnostic(
        self,
        alpha: float = 0.05,
        max_samples: int = 5000,
    ) -> dict[int, dict[str, float | bool]]:
        """Run Shapiro-Wilk normality test per feature.

        Args:
            alpha: Significance level for the normality test.
            max_samples: Maximum samples for the test (Shapiro-Wilk limit).

        Returns:
            Dict mapping feature index to {statistic, p_value, is_gaussian}.
        """
        from scipy.stats import shapiro

        if not self._fitted or self._X_train_np is None:
            raise RuntimeError("Estimator not fitted. Call fit() first.")

        results: dict[int, dict[str, float | bool]] = {}
        n = min(self._n_samples, max_samples)
        rng = np.random.default_rng(42)
        indices = rng.choice(self._n_samples, size=n, replace=False) if self._n_samples > n else np.arange(n)

        for j in range(self._n_features):
            vals = self._X_train_np[indices, j]
            stat, p_val = shapiro(vals)
            results[j] = {
                "statistic": float(stat),
                "p_value": float(p_val),
                "is_gaussian": bool(p_val >= alpha),
            }
        return results

    def build_robust_uncertainty_set(
        self,
        x: torch.Tensor,
        observed: set[int],
        q_low: float = 0.1,
        q_high: float = 0.9,
        dkw_alpha: float | None = None,
        use_gaussianity_check: bool = True,
    ) -> UncertaintySet:
        """Build an UncertaintySet that never widens beyond marginal bounds.

        For each missing feature, computes both marginal and conditional
        intervals.  Uses the conditional interval only when it is strictly
        tighter than the marginal.  Optionally skips conditional estimation
        for features that fail the Shapiro-Wilk normality test.

        Args:
            x: Input sample with shape (num_features,).
            observed: Set of observed feature indices.
            q_low: Lower quantile for uncertainty interval.
            q_high: Upper quantile for uncertainty interval.
            dkw_alpha: If provided, widen quantiles by DKW margin.
            use_gaussianity_check: If True and method is Gaussian, skip
                conditional for features failing normality test.

        Returns:
            Robust UncertaintySet for missing features.
        """
        if not self._fitted:
            raise RuntimeError("Estimator not fitted. Call fit() first.")

        marginal = self.build_marginal_uncertainty_set(
            observed, q_low, q_high, dkw_alpha
        )
        conditional = self.build_uncertainty_set(
            x, observed, q_low, q_high, dkw_alpha
        )

        # Optional: pre-compute which features are non-Gaussian
        nongaussian_features: set[int] = set()
        if (
            use_gaussianity_check
            and self.method == ConditionalMethod.CONDITIONAL_GAUSSIAN
        ):
            diag = self.gaussianity_diagnostic()
            nongaussian_features = {
                j for j, info in diag.items() if not info["is_gaussian"]
            }

        robust_bounds: dict[int, tuple[float, float]] = {}
        for j in marginal.bounds:
            m_lb, m_ub = marginal.bounds[j]
            m_width = m_ub - m_lb

            # Fall back to marginal for non-Gaussian features
            if j in nongaussian_features:
                robust_bounds[j] = (m_lb, m_ub)
                continue

            c_lb, c_ub = conditional.bounds[j]
            c_width = c_ub - c_lb

            if c_width < m_width:
                robust_bounds[j] = (c_lb, c_ub)
            else:
                robust_bounds[j] = (m_lb, m_ub)

        return UncertaintySet(bounds=robust_bounds)

    @property
    def mean(self) -> NDArray[np.float64]:
        if self._mean is None:
            raise RuntimeError("Estimator not fitted.")
        return self._mean

    @property
    def cov(self) -> NDArray[np.float64]:
        if self._cov is None:
            raise RuntimeError("Estimator not fitted.")
        return self._cov

    @property
    def n_samples(self) -> int:
        return self._n_samples

    @property
    def n_features(self) -> int:
        return self._n_features
