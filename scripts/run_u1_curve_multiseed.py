"""Full risk/coverage curve across all confirmatory seeds, per dataset.

run_u1_risk_calibration_pilot.py stores only `curve_seed0`, which is why the
paper had no artifact for the risk of the conventional [Q10,Q90] box across
seeds and ended up quoting a number measured under the rho>=0.8 *calibrated*
selection instead. That selection picks tau < 0.10 -- a wider
box -- exactly on the datasets where tau = 0.10 is risky, so it is not the
default box and reports a smaller risk than the default actually carries.

This script stores the whole tau curve for every seed, so any claim about any
fixed operating point (the default included) has an artifact behind it.

Usage:
    python3 -u scripts/run_u1_curve_multiseed.py --out results/confirmatory/u1_curve_multiseed.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]
DEFAULT_TAU = 0.10          # the [Q10, Q90] box the v1 paper and the field use


def eval_dataset(name, missing_rate, seeds):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    Xtr = info.X_train.float().numpy()
    Xte = info.X_test.float()
    d = info.num_features
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if not ckpt.exists():
        return None
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])

    bounds = {}
    for tau in TAUS:
        lo, hi = np.quantile(Xtr, tau, axis=0), np.quantile(Xtr, 1 - tau, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                            float(lo[j]), float(hi[j]))
            b[j] = (elo - shifts[j], ehi - shifts[j])
        bounds[tau] = b

    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack(
            [model.feature_contribution(Xte[:, j], j).numpy() for j in range(d)], axis=1)
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)
    n = len(Xte)
    k = max(1, int(d * missing_rate))

    per_tau = {t: {"risk": [], "cov": []} for t in TAUS}
    for seed in seeds:
        # identical split/mask construction to the pilot, so the curves are comparable
        _, ev_idx = make_split(n, seed)
        masks = mask_table(Xte.numpy(), d, k, seed, "mcar")
        for tau in TAUS:
            b = bounds[tau]
            cert = err = 0
            for i in ev_idx:
                m = masks[i]
                obs = np.ones(d, dtype=bool); obs[m] = False
                base = bias + contrib[i, obs].sum()
                lo_ = base + b[m, 0].sum()
                hi_ = base + b[m, 1].sum()
                if lo_ > 0 or hi_ < 0:
                    cert += 1
                    if (1 if lo_ > 0 else 0) != true_label[i]:
                        err += 1
            per_tau[tau]["risk"].append(err / len(ev_idx))
            per_tau[tau]["cov"].append(cert / len(ev_idx))

    curve = {str(t): {"mean_risk": float(np.mean(per_tau[t]["risk"])),
                      "max_risk": float(np.max(per_tau[t]["risk"])),
                      "mean_cov": float(np.mean(per_tau[t]["cov"])),
                      "rho": 1.0 - 2.0 * t} for t in TAUS}
    return {"d": d, "k_missing": k, "n_eval": n - n // 2, "curve": curve}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/confirmatory/u1_curve_multiseed.json")
    args = ap.parse_args()

    out = {"_taus": TAUS, "_default_tau": DEFAULT_TAU, "_seeds": args.seeds,
           "_missing_rate": args.missing_rate, "_alpha": args.alpha, "datasets": {}}
    print(f"default box tau={DEFAULT_TAU} (rho={1-2*DEFAULT_TAU:.1f}), "
          f"seeds={args.seeds}, alpha={args.alpha}")
    print(f"{'dataset':16s} {'risk':>9s} {'max':>9s} {'cov':>8s} {'budget used':>12s}")
    print("-" * 58)
    for name in args.datasets:
        rec = eval_dataset(name, args.missing_rate, args.seeds)
        if rec is None:
            print(f"{name:16s}  [skip]")
            continue
        out["datasets"][name] = rec
        c = rec["curve"][str(DEFAULT_TAU)]
        print(f"{name:16s} {c['mean_risk']:9.5f} {c['max_risk']:9.5f} "
              f"{c['mean_cov']:8.1%} {c['mean_risk']/args.alpha:11.1%}"
              f"{'  OVER' if c['mean_risk'] > args.alpha else ''}")

    d0 = [v["curve"][str(DEFAULT_TAU)] for v in out["datasets"].values()]
    summ = {
        "default_tau": DEFAULT_TAU,
        "mean_risk": float(np.mean([c["mean_risk"] for c in d0])),
        "max_risk": float(np.max([c["mean_risk"] for c in d0])),
        "max_risk_any_seed": float(np.max([c["max_risk"] for c in d0])),
        "mean_cov": float(np.mean([c["mean_cov"] for c in d0])),
        "max_budget_fraction": float(np.max([c["mean_risk"] for c in d0]) / args.alpha),
        "n_datasets_over_budget": int(sum(c["mean_risk"] > args.alpha for c in d0)),
        "datasets_over_budget": [n for n, v in out["datasets"].items()
                                 if v["curve"][str(DEFAULT_TAU)]["mean_risk"] > args.alpha],
    }
    out["_summary_default_box"] = summ
    print("-" * 58)
    print(f"mean risk {summ['mean_risk']:.5f} | max {summ['max_risk']:.5f} "
          f"({summ['max_budget_fraction']:.0%} of alpha) | cov {summ['mean_cov']:.1%}")
    print(f"datasets where the DEFAULT box exceeds alpha: "
          f"{summ['n_datasets_over_budget']} {summ['datasets_over_budget']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
