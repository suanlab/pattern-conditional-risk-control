"""Exact missing-feature certification for pure-additive EBMs (TOP_PLAN 1.3.2).

The v1 manuscript claimed EBMs cannot be certified under the per-feature
additive IBP framework "because tree-based splits prevent the univariate bound
decomposition". That claim is wrong: a pure-additive EBM (interactions=0) is
f(x) = intercept + sum_i s_i(x_i) where each s_i is *piecewise-constant* over
explicit bins, so its exact min/max over any interval is a trivial bin
enumeration -- even easier than the ReLU-NAM case (no breakpoint tracing).

This script demonstrates it end-to-end under the canonical protocol:
  - same seed-42 train/test split as Table 1 (src.data loaders)
  - Q10-Q90 quantile uncertainty sets from training data
  - MCAR masks: seeds 0..4, n_missing = max(1, int(d*rate)), full test set
  - certify positive if f_min > 0, negative if f_max < 0 (strict, as in
    src.verifier_missing.certify_prediction)

Per-term exact bounds are validated in-script against a dense grid of
eval_terms values (grid extrema must be contained in the exact bounds).

Usage:
    python3 -u scripts/run_ebm_certification.py --out results/ebm_exact_certification.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402

CANONICAL = ["breast_cancer", "credit", "adult", "heart_disease", "diabetes",
             "spambase", "phoneme", "ilpd", "cylinder_bands"]


def term_interval_bounds(ebm, i: int, lb: float, ub: float) -> tuple[float, float]:
    """Exact min/max of EBM term i over [lb, ub] by bin enumeration.

    Continuous-bin layout of term_scores_[i]: index 0 = missing bin,
    1..len(cuts)+1 = the len(cuts)+1 continuous bins, -1 = unknown bin.
    Bin k (0-based among continuous bins) covers (cuts[k-1], cuts[k]] with
    open/closed ends per interpret's internal discretizer; endpoint semantics
    do not matter for interval bounds as long as we include every bin that
    intersects [lb, ub], which searchsorted below guarantees.
    """
    scores = ebm.term_scores_[i]
    cuts = ebm.bins_[i][0]
    cont = scores[1:len(cuts) + 2]  # continuous bins only
    k_lo = int(np.searchsorted(cuts, lb, side="left"))
    k_hi = int(np.searchsorted(cuts, ub, side="right"))
    seg = cont[k_lo:k_hi + 1]
    return float(seg.min()), float(seg.max())


def validate_bounds(ebm, X_train: np.ndarray, usets: dict, n_grid: int = 2001) -> float:
    """Grid containment check: dense-grid extrema of each term must lie inside
    the exact bin-enumeration bounds. Returns the max violation (should be ~0).
    """
    d = X_train.shape[1]
    worst = 0.0
    for i in range(d):
        lb, ub = usets[i]
        elo, ehi = term_interval_bounds(ebm, i, lb, ub)
        grid = np.linspace(lb, ub, n_grid)
        Xg = np.tile(np.median(X_train, axis=0), (n_grid, 1))
        Xg[:, i] = grid
        vals = ebm.eval_terms(Xg)[:, i]
        # positive => a grid-achieved value escapes the exact bounds (unsound)
        worst = max(worst, float(elo - vals.min()), float(vals.max() - ehi))
    return worst


def cert_rates(ebm, X_test: np.ndarray, terms_test: np.ndarray, intercept: float,
               usets: dict, missing_rate: float, seed: int) -> float:
    """Canonical-protocol certification rate for the EBM under MCAR masks."""
    n, d = X_test.shape
    n_missing = max(1, int(d * missing_rate))
    rng = np.random.RandomState(seed)
    # precompute per-feature exact bounds over its uncertainty interval
    fb = np.zeros((d, 2))
    for j in range(d):
        lb, ub = usets[j]
        fb[j] = term_interval_bounds(ebm, j, lb, ub)
    cert = 0
    for idx in range(n):
        miss = rng.choice(d, size=n_missing, replace=False)
        mask = np.zeros(d, dtype=bool)
        mask[miss] = True
        base = intercept + terms_test[idx][~mask].sum()
        f_min = base + fb[mask, 0].sum()
        f_max = base + fb[mask, 1].sum()
        if f_min > 0 or f_max < 0:
            cert += 1
    return cert / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=CANONICAL)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/ebm_exact_certification.json")
    args = ap.parse_args()

    from interpret.glassbox import ExplainableBoostingClassifier

    out: dict = {"_missing_rate": args.missing_rate, "_seeds": args.seeds,
                 "_ebm": "interactions=0 (pure additive), default params, random_state=0",
                 "datasets": {}}
    print(f"{'dataset':16s} {'d':>3s} {'acc':>7s} {'cert@10%':>9s} {'grid_viol':>10s} {'sec':>6s}")
    print("-" * 60)
    for name in args.datasets:
        t0 = time.time()
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        X_tr = info.X_train.numpy().astype(np.float64)
        y_tr = info.y_train.numpy()
        X_te = info.X_test.numpy().astype(np.float64)
        y_te = info.y_test.numpy()
        d = X_tr.shape[1]

        ebm = ExplainableBoostingClassifier(interactions=0, random_state=0)
        ebm.fit(X_tr, y_tr)
        acc = float((ebm.predict(X_te) == y_te).mean())
        intercept = float(np.asarray(ebm.intercept_).ravel()[0])

        usets = {j: (float(np.quantile(X_tr[:, j], 0.1)),
                     float(np.quantile(X_tr[:, j], 0.9))) for j in range(d)}
        viol = validate_bounds(ebm, X_tr, usets)
        terms_test = ebm.eval_terms(X_te)

        rates = [cert_rates(ebm, X_te, terms_test, intercept, usets,
                            args.missing_rate, s) for s in args.seeds]
        rec = {
            "n_features": d, "n_test": len(X_te), "accuracy": acc,
            "cert_mean": float(np.mean(rates)), "cert_std": float(np.std(rates)),
            "grid_containment_violation": viol,
            "runtime_sec": time.time() - t0,
        }
        out["datasets"][name] = rec
        print(f"{name:16s} {d:3d} {acc:7.4f} {rec['cert_mean']:8.1%} "
              f"{viol:10.2e} {rec['runtime_sec']:6.1f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
