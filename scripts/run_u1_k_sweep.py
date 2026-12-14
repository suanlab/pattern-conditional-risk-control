"""Does avoiding the alpha/k correction actually buy anything? Sweep k.

The paper's central methodological contrast is that per-coordinate conformal
calibration of the completion set must pay a Bonferroni alpha/k over the k missing
features, while our fixed-sequence walk pays nothing. At the pre-registered 10%
missingness rate, k = max(1, floor(0.1 d)) is **1 on five of nine datasets**, so
the correction we avoid is a factor of one and the experiments cannot demonstrate
the benefit they are motivated by.

This script fixes k directly and sweeps it. For each k it runs, on identical
splits and masks:

    ours        fixed-sequence walk over the tau grid at level delta, no
                correction, selecting against the certificate risk
    conformal   per-feature two-sided split-conformal interval at alpha/k
                (union allocation), the construction our contrast is with

and reports certified coverage for each. If the contrast is real, the gap should
widen with k: the conformal box inflates as alpha/k shrinks, while our selection
is indifferent to k except through the problem getting harder.

Datasets with d <= k are skipped for that k (at least one feature must be
observed), and the surviving set is printed rather than silently dropped.

Usage:
    python3 -u scripts/run_u1_k_sweep.py --out results/confirmatory/u1_k_sweep.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import make_split, mask_table  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]


def cp_upper(k, n, delta):
    if n == 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def conformal_interval(cal_vals, alpha_j):
    """Two-sided split-conformal interval with the (n+1) rank correction."""
    v = np.sort(cal_vals)
    n = len(v)
    lo = max(int(np.floor((alpha_j / 2.0) * (n + 1))) - 1, 0)
    hi = min(int(np.ceil((1.0 - alpha_j / 2.0) * (n + 1))) - 1, n - 1)
    return float(v[lo]), float(v[hi])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/confirmatory/u1_k_sweep.json")
    args = ap.parse_args()

    out = {"_alpha": args.alpha, "_delta": args.delta, "_ks": args.ks,
           "_seeds": args.seeds, "by_k": {}}

    cache = {}
    for name in args.datasets:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        ckpt = Path(f"models/identifiable_nam_{name}.pt")
        if not ckpt.exists():
            continue
        d = info.num_features
        model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.eval()
        Xtr = info.X_train.float().numpy(); Xte = info.X_test.float().numpy()
        shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
        bias = model.bias.item()
        with torch.no_grad():
            contrib = np.stack([model.feature_contribution(
                torch.as_tensor(Xte[:, j]), j).numpy() for j in range(d)], axis=1)
        bounds = {}
        for tau in TAUS:
            lo = np.quantile(Xtr, tau, axis=0); hi = np.quantile(Xtr, 1 - tau, axis=0)
            b = np.zeros((d, 2))
            for j in range(d):
                elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                                float(lo[j]), float(hi[j]))
                b[j] = (elo - shifts[j], ehi - shifts[j])
            bounds[tau] = b
        cache[name] = dict(d=d, Xtr=Xtr, Xte=Xte, model=model, shifts=shifts,
                           bias=bias, contrib=contrib, bounds=bounds,
                           label=((bias + contrib.sum(axis=1)) > 0).astype(int))

    print(f"alpha={args.alpha} delta={args.delta} seeds={args.seeds}")
    print(f"{'k':>3s} {'datasets':>9s} {'ours cov':>9s} {'conformal cov':>14s} "
          f"{'gap':>8s} {'ours risk':>10s} {'conf risk':>10s} {'alpha/k':>8s}")
    print("-" * 78)

    for k in args.ks:
        usable = [n for n, c in cache.items() if c["d"] > k]
        ours_c, conf_c, ours_r, conf_r = [], [], [], []
        per_ds = {}
        for name in usable:
            c = cache[name]
            d, n = c["d"], len(c["Xte"])
            oc = cc = orr = crr = 0.0
            for seed in args.seeds:
                cal_idx, ev_idx = make_split(n, seed)
                masks = mask_table(c["Xte"], d, k, seed, "mcar")

                def tally(idx, B):
                    cert = err = 0
                    for i in idx:
                        m = masks[int(i)]
                        obs = np.ones(d, dtype=bool); obs[m] = False
                        base = c["bias"] + c["contrib"][i, obs].sum()
                        lo_ = base + B[m, 0].sum(); hi_ = base + B[m, 1].sum()
                        if lo_ > 0 or hi_ < 0:
                            cert += 1
                            if (1 if lo_ > 0 else 0) != c["label"][i]:
                                err += 1
                    return cert, err

                # --- ours: fixed-sequence walk at level delta, no correction
                t_sel = None
                for t_i, tau in enumerate(TAUS):
                    _, e = tally(cal_idx, c["bounds"][tau])
                    if cp_upper(e, len(cal_idx), args.delta) <= args.alpha:
                        t_sel = tau
                    else:
                        break
                if t_sel is not None:
                    ce, ee = tally(ev_idx, c["bounds"][t_sel])
                    oc += ce / len(ev_idx); orr += ee / len(ev_idx)

                # --- conformal: per-feature interval at alpha/k, union allocation
                Xcal = c["Xte"][cal_idx]
                Bc = np.zeros((d, 2))
                for j in range(d):
                    clo, chi = conformal_interval(Xcal[:, j], args.alpha / k)
                    elo, ehi = exact_feature_bounds(
                        c["model"].get_feature_network(j), clo, chi)
                    Bc[j] = (elo - c["shifts"][j], ehi - c["shifts"][j])
                ce, ee = tally(ev_idx, Bc)
                cc += ce / len(ev_idx); crr += ee / len(ev_idx)

            ns = len(args.seeds)
            per_ds[name] = {"ours_cov": oc / ns, "conformal_cov": cc / ns,
                            "ours_risk": orr / ns, "conformal_risk": crr / ns}
            ours_c.append(oc / ns); conf_c.append(cc / ns)
            ours_r.append(orr / ns); conf_r.append(crr / ns)

        rec = {"n_datasets": len(usable), "datasets": per_ds,
               "skipped": [n for n in cache if n not in usable],
               "mean_ours_cov": float(np.mean(ours_c)),
               "mean_conformal_cov": float(np.mean(conf_c)),
               "gap_pp": float(np.mean(ours_c) - np.mean(conf_c)) * 100,
               "max_ours_risk": float(np.max(ours_r)),
               "max_conformal_risk": float(np.max(conf_r)),
               "alpha_over_k": args.alpha / k}
        out["by_k"][str(k)] = rec
        print(f"{k:3d} {len(usable):9d} {rec['mean_ours_cov']:9.1%} "
              f"{rec['mean_conformal_cov']:14.1%} {rec['gap_pp']:+8.1f} "
              f"{rec['max_ours_risk']:10.4f} {rec['max_conformal_risk']:10.4f} "
              f"{args.alpha / k:8.4f}")

    gaps = [out["by_k"][str(k)]["gap_pp"] for k in args.ks]
    out["_summary"] = {"gap_pp_by_k": dict(zip(map(str, args.ks), gaps)),
                       "gap_grows_with_k": bool(gaps[-1] > gaps[0])}
    print("-" * 78)
    print(f"coverage advantage over per-coordinate conformal: "
          f"{gaps[0]:+.1f}pp at k={args.ks[0]} -> {gaps[-1]:+.1f}pp at k={args.ks[-1]}")
    print("  " + ("the contrast is real and grows with k"
                  if out["_summary"]["gap_grows_with_k"]
                  else "the contrast does NOT grow with k"))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
