"""Latency benchmark for exact vs IBP verification (TOP_PLAN C2 criterion).

C2's success threshold includes "median latency <= 50 ms/sample". This
measures, on the canonical checkpoints:

  (a) per-feature bound computation over the Q10-Q90 interval, IBP vs exact
      (this is the once-per-uncertainty-set cost; the canonical protocol
       precomputes it, so the per-sample cost amortizes to ~0);
  (b) per-sample certification latency with precomputed per-feature bounds
      (the deployment fast path: sum observed contributions + interval sums);
  (c) worst-case cold path: certify_prediction() computing bounds on the fly
      for each sample (verifier="exact"), median over samples.

Usage:
    python3 -u scripts/bench_verifier_latency.py --out results/verifier_latency.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.verifier import compute_feature_bounds_batch  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import UncertaintySet, certify_prediction  # noqa: E402

CANONICAL = ["breast_cancer", "credit", "adult", "heart_disease", "diabetes",
             "spambase", "phoneme", "ilpd", "cylinder_bands"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=CANONICAL)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--n-cold", type=int, default=50)
    ap.add_argument("--out", default="results/verifier_latency.json")
    args = ap.parse_args()

    torch.set_num_threads(1)  # honest single-thread latency
    dev = torch.device("cpu")
    out: dict = {"_note": "single CPU thread; times in ms", "datasets": {}}
    print(f"{'dataset':16s} {'d':>3s} {'IBP/feat':>9s} {'exact/feat':>11s} "
          f"{'precomp/sample':>15s} {'cold/sample':>12s}")
    print("-" * 72)
    all_cold = []
    for name in args.datasets:
        ckpt = Path(f"models/identifiable_nam_{name}.pt")
        if not ckpt.exists():
            continue
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        X_tr = info.X_train.float()
        X_te = info.X_test.float()
        d = X_tr.shape[1]
        model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.eval()
        uset = UncertaintySet.from_quantiles(X_tr, set(range(d)), 0.1, 0.9)

        # (a) per-feature bound computation
        t0 = time.perf_counter()
        for j in range(d):
            lb, ub = uset.bounds[j]
            compute_feature_bounds_batch(model.get_feature_network(j), lb, ub, dev)
        t_ibp = (time.perf_counter() - t0) / d * 1e3
        t0 = time.perf_counter()
        fb = np.zeros((d, 2))
        for j in range(d):
            lb, ub = uset.bounds[j]
            fb[j] = exact_feature_bounds(model.get_feature_network(j), lb, ub)
        t_exact = (time.perf_counter() - t0) / d * 1e3

        # (b) per-sample certification with precomputed bounds
        n_missing = max(1, int(d * args.missing_rate))
        rng = np.random.RandomState(0)
        with torch.no_grad():
            contribs = np.stack([
                model.feature_contribution(X_te[:, j], j).numpy() for j in range(d)
            ], axis=1)  # (n, d) deployed per-feature contributions
        bias = float(model.bias.item())
        n_eval = min(2000, len(X_te))
        masks = [rng.choice(d, size=n_missing, replace=False) for _ in range(n_eval)]
        t0 = time.perf_counter()
        for i in range(n_eval):
            m = masks[i]
            sel = np.zeros(d, dtype=bool)
            sel[m] = True
            base = bias + contribs[i][~sel].sum()
            f_min = base + fb[sel, 0].sum()
            f_max = base + fb[sel, 1].sum()
            _ = (f_min > 0) or (f_max < 0)
        t_pre = (time.perf_counter() - t0) / n_eval * 1e3

        # (c) cold path: full certify_prediction with exact verifier per sample
        t0 = time.perf_counter()
        for i in range(args.n_cold):
            obs = set(range(d)) - set(masks[i].tolist())
            certify_prediction(model, X_te[i], obs, uset, verifier="exact")
        t_cold = (time.perf_counter() - t0) / args.n_cold * 1e3
        all_cold.append(t_cold)

        out["datasets"][name] = {
            "n_features": d,
            "ibp_ms_per_feature": t_ibp,
            "exact_ms_per_feature": t_exact,
            "precomputed_ms_per_sample": t_pre,
            "cold_exact_ms_per_sample": t_cold,
        }
        print(f"{name:16s} {d:3d} {t_ibp:9.3f} {t_exact:11.3f} {t_pre:15.4f} {t_cold:12.2f}",
              flush=True)

    out["_summary"] = {
        "median_cold_exact_ms_per_sample": float(np.median(all_cold)),
        "max_cold_exact_ms_per_sample": float(np.max(all_cold)),
        "c2_threshold_ms": 50.0,
        "c2_pass": bool(np.median(all_cold) <= 50.0),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["_summary"], indent=2))
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
