"""KG1 (TOP_PLAN Week 1): does exact 1D verification recover certification coverage?

Loads each canonical IdentifiableNAM checkpoint and recomputes MCAR certification
rate at a given missing rate using (a) IBP bounds vs (b) exact PWL bounds, on the
full held-out test set with fixed mask seeds. The kill-gate question: on the
cert=0 / low-cert datasets (credit, phoneme, cylinder_bands, breast_cancer,
diabetes, ilpd) does exact verification lift certification meaningfully?

Cert semantics unchanged from src.verifier_missing.certify_prediction:
  certify positive if f_min > 0, negative if f_max < 0, else abstain.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS
from src.nam_identifiable import IdentifiableNAM
from src.verifier import compute_feature_bounds_batch
from src.verifier_exact import exact_feature_bounds
from src.verifier_missing import UncertaintySet, _eval_centering_shift

CANONICAL = ["breast_cancer", "credit", "adult", "heart_disease", "diabetes",
             "spambase", "phoneme", "ilpd", "cylinder_bands"]


def _both_intervals(model, uset, d):
    """Per-feature missing intervals under IBP and exact, minus centering shift.

    Returns two (d,2) arrays: ibp[j]=(lo,hi), exact[j]=(lo,hi).
    """
    ibp = np.zeros((d, 2))
    ex = np.zeros((d, 2))
    for j in range(d):
        lb, ub = uset.bounds[j]
        net = model.get_feature_network(j)
        shift = _eval_centering_shift(model, j)
        ilo, ihi = compute_feature_bounds_batch(net, lb, ub, torch.device("cpu"))
        elo, ehi = exact_feature_bounds(net, lb, ub)
        ibp[j] = (ilo - shift, ihi - shift)
        ex[j] = (elo - shift, ehi - shift)
    return ibp, ex


def cert_rates_canonical(model, dataset, missing_rate, seed):
    """Reproduce run_sigma.experiment2 quantile protocol exactly, but compute
    IBP and exact certification on the SAME masks/samples for apples-to-apples.

    Mirrors: single RandomState(seed); eval over full test set; per sample
    n_missing = max(1, int(d*rate)) features via rng.choice; Q10-Q90 sets.
    Returns (ibp_cert_rate, exact_cert_rate).
    """
    X_test = dataset.X_test
    d = dataset.num_features
    bias = model.bias.item()
    n_missing = max(1, int(d * missing_rate))

    rng = np.random.RandomState(seed)
    eval_size = len(X_test)
    indices = rng.choice(len(X_test), size=eval_size, replace=False)

    # Uncertainty intervals are per-feature-index only; precompute both modes once.
    uset = UncertaintySet.from_quantiles(dataset.X_train.float(), set(range(d)), 0.1, 0.9)
    ibp_iv, ex_iv = _both_intervals(model, uset, d)

    ibp_cert = 0
    ex_cert = 0
    total = 0
    with torch.no_grad():
        for idx in indices:
            x = X_test[idx]
            missing = rng.choice(d, size=n_missing, replace=False)
            obs_mask = np.ones(d, dtype=bool)
            obs_mask[missing] = False
            # exact observed contribution sum
            f_base = bias
            for j in np.where(obs_mask)[0]:
                f_base += model.feature_contribution(x[j].unsqueeze(0), int(j)).item()
            imin = f_base + ibp_iv[missing, 0].sum()
            imax = f_base + ibp_iv[missing, 1].sum()
            emin = f_base + ex_iv[missing, 0].sum()
            emax = f_base + ex_iv[missing, 1].sum()
            if imin > 0 or imax < 0:
                ibp_cert += 1
            if emin > 0 or emax < 0:
                ex_cert += 1
            total += 1
    return ibp_cert / total, ex_cert / total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=CANONICAL)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/kg1_exact_vs_ibp.json")
    args = ap.parse_args()

    results: dict = {"_missing_rate": args.missing_rate, "_seeds": args.seeds,
                     "datasets": {}}
    print(f"{'dataset':16s} {'d':>3s} {'IBP cert':>9s} {'exact cert':>11s} {'lift(pp)':>9s}")
    print("-" * 55)
    for name in args.datasets:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        X_train = info.X_train.float()
        X_test = info.X_test.float()
        d = X_train.shape[1]
        ckpt = Path(f"models/identifiable_nam_{name}.pt")
        if not ckpt.exists():
            print(f"{name:16s}  [SKIP] missing checkpoint")
            continue
        model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.eval()

        ibp_rates, exact_rates = [], []
        for seed in args.seeds:
            ibp_r, ex_r = cert_rates_canonical(model, info, args.missing_rate, seed)
            ibp_rates.append(ibp_r)
            exact_rates.append(ex_r)
        ibp_m = float(np.mean(ibp_rates))
        ex_m = float(np.mean(exact_rates))
        lift = (ex_m - ibp_m) * 100
        results["datasets"][name] = {
            "n_features": d, "n_test": len(X_test),
            "ibp_cert_mean": ibp_m, "ibp_cert_std": float(np.std(ibp_rates)),
            "exact_cert_mean": ex_m, "exact_cert_std": float(np.std(exact_rates)),
            "lift_pp": lift,
        }
        print(f"{name:16s} {d:3d} {ibp_m*100:8.1f}% {ex_m*100:10.1f}% {lift:+8.1f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
