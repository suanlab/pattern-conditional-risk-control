"""Statistical utilities for the experiment analysis.

Provides bootstrap confidence intervals, paired tests, and effect size
computations for reporting results with proper statistical rigor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CIResult:
    """Bootstrap confidence interval result."""

    mean: float
    ci_lower: float
    ci_upper: float
    std: float
    n: int
    confidence: float


def bootstrap_ci(
    values: list[float] | np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> CIResult:
    """Compute bootstrap confidence interval for the mean.

    Args:
        values: Sample values.
        confidence: Confidence level (e.g. 0.95 for 95% CI).
        n_bootstrap: Number of bootstrap resamples.
        seed: Random seed for reproducibility.

    Returns:
        CIResult with mean, CI bounds, std, and metadata.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return CIResult(
            mean=float("nan"),
            ci_lower=float("nan"),
            ci_upper=float("nan"),
            std=float("nan"),
            n=0,
            confidence=confidence,
        )
    if n == 1:
        val = float(arr[0])
        return CIResult(
            mean=val,
            ci_lower=val,
            ci_upper=val,
            std=0.0,
            n=1,
            confidence=confidence,
        )

    rng = np.random.RandomState(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = sample.mean()

    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    return CIResult(
        mean=float(arr.mean()),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        std=float(arr.std(ddof=1)),
        n=n,
        confidence=confidence,
    )


@dataclass
class PairedTestResult:
    """Result of a paired statistical test."""

    statistic: float
    p_value: float
    mean_diff: float
    ci_lower: float
    ci_upper: float
    n: int
    significant: bool
    test_name: str


def paired_t_test(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    alpha: float = 0.05,
) -> PairedTestResult:
    """Paired t-test for mean difference (a - b).

    Args:
        a: First sample values.
        b: Second sample values (paired with a).
        alpha: Significance level.

    Returns:
        PairedTestResult with test statistic, p-value, and CI of difference.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    assert len(a_arr) == len(b_arr), "Paired test requires equal-length arrays"

    n = len(a_arr)
    diffs = a_arr - b_arr
    mean_diff = float(diffs.mean())

    if n < 2:
        return PairedTestResult(
            statistic=float("nan"),
            p_value=float("nan"),
            mean_diff=mean_diff,
            ci_lower=mean_diff,
            ci_upper=mean_diff,
            n=n,
            significant=False,
            test_name="paired_t_test",
        )

    from scipy import stats as sp_stats

    t_stat, p_value = sp_stats.ttest_rel(a_arr, b_arr)

    se = float(diffs.std(ddof=1) / np.sqrt(n))
    t_crit = sp_stats.t.ppf(1 - alpha / 2, df=n - 1)
    ci_lower = mean_diff - t_crit * se
    ci_upper = mean_diff + t_crit * se

    return PairedTestResult(
        statistic=float(t_stat),
        p_value=float(p_value),
        mean_diff=mean_diff,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n=n,
        significant=bool(p_value < alpha),
        test_name="paired_t_test",
    )


def cohens_d(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
) -> float:
    """Compute Cohen's d effect size for paired samples.

    Args:
        a: First sample values.
        b: Second sample values.

    Returns:
        Cohen's d (positive = a > b).
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    diffs = a_arr - b_arr
    if len(diffs) < 2:
        return 0.0
    return float(diffs.mean() / diffs.std(ddof=1))


def format_ci(ci: CIResult, decimals: int = 4) -> str:
    """Format CIResult as string: mean [ci_lower, ci_upper].

    Args:
        ci: CIResult to format.
        decimals: Number of decimal places.

    Returns:
        Formatted string like "0.1234 [0.1100, 0.1400]".
    """
    fmt = f"{{:.{decimals}f}}"
    return (
        f"{fmt.format(ci.mean)} [{fmt.format(ci.ci_lower)}, {fmt.format(ci.ci_upper)}]"
    )
