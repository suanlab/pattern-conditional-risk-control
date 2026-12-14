"""Audit: does the acquisition loop inherit the Theorem U1 risk guarantee?

paper/v2/main_v2.tex claims, in the Method section, that "the risk of the loop is
bounded by the risk at its first step, which is what Theorem U1 controls", and
Fig. 1's caption extends the guarantee to "every deployment path, including the
acquisition loop".

The stated reason is that acquiring a feature replaces an interval term with a
point evaluation and so only tightens [L, U]. That is true, but it is an argument
about the certificate event, not about the risk. Tightening the bound *enlarges*
the certified set, and a sample that was abstained at step 0 can become certified
at step 2 with the wrong label -- contributing to the loop's risk while
contributing nothing to the step-0 risk that calibration measured.

This script measures both quantities on the calibrated set:

    R_step0  = P(certified at step 0  AND  label != full-information decision)
    R_loop   = P(loop terminates in a certificate AND label != full-information
                 decision), running greedy acquisition on the uncertified samples

If R_loop > R_step0 anywhere, the claim as written is false and the calibration
does not cover the loop.

Usage:
    python3 -u scripts/audit_loop_risk.py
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
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]


def cp_upper(k, n, delta):
    if n == 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def cert_label(base, bounds, missing):
    """Certified label, or None if the certificate does not fire."""
    if len(missing) == 0:
        return int(base > 0)
    lo = base + bounds[missing, 0].sum()
    hi = base + bounds[missing, 1].sum()
    if lo > 0:
        return 1
    if hi < 0:
        return 0
    return None


def eval_dataset(name, alpha, delta, seed, k_fixed):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    X_train, X_test = info.X_train.float(), info.X_test.float()
    d = info.num_features
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if not ckpt.exists():
        return None
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    Xtr = X_train.numpy()

    bounds_by_tau = {}
    for tau in TAUS:
        lo, hi = np.quantile(Xtr, tau, axis=0), np.quantile(Xtr, 1.0 - tau, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                            float(lo[j]), float(hi[j]))
            b[j] = (elo - shifts[j], ehi - shifts[j])
        bounds_by_tau[tau] = b

    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack(
            [model.feature_contribution(X_test[:, j], j).numpy() for j in range(d)], axis=1)
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)

    n = len(X_test)
    cal_idx, ev_idx = make_split(n, seed)
    k = min(k_fixed, d - 1)
    masks = mask_table(X_test.numpy(), d, k, seed, "mcar")

    # identical fixed-sequence selection to run_u1_acquisition.py
    def cal_risk(tau):
        b = bounds_by_tau[tau]
        err = 0
        for i in cal_idx:
            m = masks[i]
            obs = np.ones(d, dtype=bool); obs[m] = False
            base = bias + contrib[i, obs].sum()
            c = cert_label(base, b, m)
            if c is not None and c != true_label[i]:
                err += 1
        return err, len(cal_idx)

    tau_hat = None
    for tau in TAUS:
        e, nn = cal_risk(tau)
        if cp_upper(e, nn, delta) <= alpha:
            tau_hat = tau
        else:
            break
    if tau_hat is None:
        return None
    B = bounds_by_tau[tau_hat]
    width = B[:, 1] - B[:, 0]

    step0_err = loop_err = step0_cert = loop_cert = 0
    promoted_err = 0          # abstained at step 0, certified WRONG by the loop
    for i in ev_idx:
        m = masks[i]
        obs = np.ones(d, dtype=bool); obs[m] = False
        base_full = bias + contrib[i, obs].sum()
        c0 = cert_label(base_full, B, m)
        if c0 is not None:
            step0_cert += 1
            if c0 != true_label[i]:
                step0_err += 1
            loop_cert += 1
            loop_err += int(c0 != true_label[i])
            continue
        # greedy acquisition, exactly as run_u1_acquisition.py orders it
        order = [int(m[t]) for t in np.argsort(-width[m])]
        remaining = list(m)
        for j in order:
            remaining = [q for q in remaining if q != j]
            base = base_full + sum(contrib[i, q] for q in m if q not in remaining)
            c = cert_label(base, B, np.array(remaining, dtype=int))
            if c is not None:
                loop_cert += 1
                if c != true_label[i]:
                    loop_err += 1
                    promoted_err += 1
                break
    ne = len(ev_idx)
    return {"tau_hat": tau_hat, "n_eval": ne,
            "R_step0": step0_err / ne, "R_loop": loop_err / ne,
            "cov_step0": step0_cert / ne, "cov_loop": loop_cert / ne,
            "promoted_err": promoted_err, "step0_err": step0_err, "loop_err": loop_err}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--k-missing", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/audit_loop_risk.json")
    args = ap.parse_args()

    print(f"alpha={args.alpha} delta={args.delta} k={args.k_missing} "
          f"seeds={args.seeds}")
    print(f"{'dataset':16s} {'tau^':>5s} {'R_step0':>9s} {'R_loop':>8s} "
          f"{'delta':>8s} {'cov0':>7s} {'cov_loop':>9s} {'new wrong':>10s}")
    print("-" * 82)
    per_ds, worse = {}, 0
    for name in args.datasets:
        recs = [eval_dataset(name, args.alpha, args.delta, s, args.k_missing)
                for s in args.seeds]
        recs = [r for r in recs if r]
        if not recs:
            print(f"{name:16s}  [skip]")
            continue
        agg = {kk: float(np.mean([r[kk] for r in recs]))
               for kk in ("R_step0", "R_loop", "cov_step0", "cov_loop", "promoted_err")}
        agg["tau_hat"] = recs[0]["tau_hat"]
        agg["R_loop_max_over_seeds"] = float(np.max([r["R_loop"] for r in recs]))
        agg["exceeds_alpha_any_seed"] = bool(agg["R_loop_max_over_seeds"] > args.alpha)
        dlt = agg["R_loop"] - agg["R_step0"]
        worse += int(dlt > 1e-12)
        per_ds[name] = agg
        print(f"{name:16s} {agg['tau_hat']:5.2f} {agg['R_step0']:9.4f} "
              f"{agg['R_loop']:8.4f} {dlt:+8.4f} {agg['cov_step0']:7.1%} "
              f"{agg['cov_loop']:9.1%} {agg['promoted_err']:10.1f}")

    ratio = [v["R_loop"] / v["R_step0"] for v in per_ds.values() if v["R_step0"] > 0]
    print("-" * 82)
    print(f"datasets where R_loop > R_step0: {worse}/{len(per_ds)}")
    if ratio:
        print(f"max R_loop / R_step0: {max(ratio):.2f}x")
    print(f"any seed with R_loop > alpha: "
          f"{sum(v['exceeds_alpha_any_seed'] for v in per_ds.values())}/{len(per_ds)}")
    verdict = ("CLAIM FALSE: the loop's risk exceeds the calibrated step-0 risk"
               if worse else "claim consistent with the data on these datasets")
    print(f"\nVERDICT: {verdict}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"_alpha": args.alpha, "_delta": args.delta,
                   "_k": args.k_missing, "_seeds": args.seeds,
                   "n_datasets_loop_worse": worse, "datasets": per_ds}, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
