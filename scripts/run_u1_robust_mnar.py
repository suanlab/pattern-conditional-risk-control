"""Robust calibration over a family of mask mechanisms (closes the MNAR gap).

Section 5.6 showed the guarantee breaks when you calibrate under MCAR and deploy
under self-masking MNAR, and 5.7 showed mask-grouping cannot repair it because
the shift is in P(X_M | M), not in the mask distribution. The remaining honest
options are to know the deployment mechanism, or to be robust to a family of
them. This script implements and tests the second.

Rule (Prop. U3 in the sketch). Fix a candidate family of mechanisms
m_1..m_P that can be simulated on calibration data. Run the chain selection
separately under each at level delta/P, then take the most conservative choice,
    tau_rob = min_p tau_hat_p          (smallest tau = widest box).
By Prop. 2 the risk under every mechanism is non-increasing as the box widens,
so tau_rob inherits each mechanism's guarantee; a union bound over the P
mechanisms pays for the multiplicity. Hence for any deployment mechanism in the
family, P(R(tau_rob) <= alpha) >= 1 - delta.

Three strategies are compared under both deployment mechanisms:
    naive   - calibrate under MCAR only (what 5.6 showed failing)
    oracle  - calibrate under the true deployment mechanism (upper bound; needs
              knowledge we would not have)
    robust  - the rule above over {MCAR, self-masking MNAR}

Usage:
    python3 -u scripts/run_u1_robust_mnar.py --out results/u1_robust_mnar.json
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
MECHS = ["mcar", "extreme"]


def cp_upper(k, n, delta):
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def prep(name, missing_rate, seed):
    """Per-mechanism calibration and evaluation tallies along the chain."""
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

    bounds = {}
    for tau in TAUS:
        lo, hi = np.quantile(Xtr, tau, axis=0), np.quantile(Xtr, 1.0 - tau, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                            float(lo[j]), float(hi[j]))
            b[j] = (elo - shifts[j], ehi - shifts[j])
        bounds[tau] = b

    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack(
            [model.feature_contribution(X_test[:, j], j).numpy() for j in range(d)], axis=1)
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)

    n = len(X_test)
    X_np = X_test.numpy()
    cal_idx, ev_idx = make_split(n, seed)
    ref_med = np.median(Xtr, axis=0)
    k = n_missing(d, missing_rate)

    # One table per mechanism, built over all indices, so an index keeps its mask
    # whichever half it falls in and whichever arm reads it.
    tables = {m: mask_table(X_np, d, k, seed, m, ref_med) for m in MECHS}
    mk = {(sp, m): {int(i): tables[m][int(i)]
                    for i in (cal_idx if sp == "cal" else ev_idx)}
          for sp in ("cal", "ev") for m in MECHS}

    def tally(idx, mm, tau):
        b = bounds[tau]
        cert = err = 0
        for i in idx:
            m = mm[i]
            obs = np.ones(d, dtype=bool)
            obs[m] = False
            base = bias + contrib[i, obs].sum()
            fmin = base + b[m, 0].sum()
            fmax = base + b[m, 1].sum()
            if fmin > 0 or fmax < 0:
                cert += 1
                if (1 if fmin > 0 else 0) != true_label[i]:
                    err += 1
        return cert, err, len(idx)

    return {
        "n_cal": len(cal_idx),
        "cal": {m: {tau: tally(cal_idx, mk[("cal", m)], tau) for tau in TAUS}
                for m in MECHS},
        "ev": {m: {tau: tally(ev_idx, mk[("ev", m)], tau) for tau in TAUS}
               for m in MECHS},
    }


def select(cal_tab, alpha, delta):
    """Fixed-sequence walk along the chain at level delta."""
    best = None
    for tau in TAUS:
        ok = True
        for t in TAUS:
            if t > tau:
                break
            cert, err, n = cal_tab[t]
            if cp_upper(err, n, delta) > alpha:
                ok = False
                break
        if ok:
            best = tau
        else:
            break
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    # "none": each mechanism at delta. Gives Pr(R_m <= alpha) >= 1-delta for every
    # fixed m in the hull -- the statement a deployment with one unknown mechanism
    # needs. "bonferroni": delta/P, needed only for the uniform statement
    # (simultaneously for all m). An audit pointed out the split was paid for a
    # guarantee nobody uses, and that it made one dataset infeasible.
    ap.add_argument("--split", choices=["none", "bonferroni"], default="bonferroni")
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/u1_robust_mnar.json")
    args = ap.parse_args()

    P = len(MECHS)
    out = {"_alpha": args.alpha, "_delta": args.delta, "_split": args.split, "_mechanisms": MECHS,
           "_seeds": args.seeds, "datasets": {}}

    print(f"alpha={args.alpha} delta={args.delta}; robust uses delta/P with P={P}")
    hdr = (f"{'dataset':15s} {'deploy':>8s} | {'naive cov':>9s} {'risk':>7s} {'!':>1s} "
           f"| {'oracle cov':>10s} {'risk':>7s} {'!':>1s} "
           f"| {'robust cov':>10s} {'risk':>7s} {'!':>1s}")
    print(hdr); print("-" * len(hdr))

    agg = {s: {m: {"viol": 0, "n": 0, "cov": []} for m in MECHS}
           for s in ("naive", "oracle", "robust")}

    for name in args.datasets:
        recs = [prep(name, args.missing_rate, s) for s in args.seeds]
        recs = [r for r in recs if r]
        if not recs:
            continue
        per_ds = {}
        for deploy in MECHS:
            rows = {s: {"cov": [], "risk": []} for s in ("naive", "oracle", "robust")}
            for r in recs:
                tau_naive = select(r["cal"]["mcar"], args.alpha, args.delta)
                tau_oracle = select(r["cal"][deploy], args.alpha, args.delta)
                lvl = args.delta / P if args.split == "bonferroni" else args.delta
                taus_p = [select(r["cal"][m], args.alpha, lvl) for m in MECHS]
                # If ANY mechanism in the family admits no selection, there is no
                # robust choice: taking the min over the rest would silently drop
                # that mechanism from the guarantee it is supposed to cover.
                tau_rob = min(taus_p) if all(t is not None for t in taus_p) else None
                for key, tau in (("naive", tau_naive), ("oracle", tau_oracle),
                                 ("robust", tau_rob)):
                    if tau is None:
                        continue
                    cert, err, n = r["ev"][deploy][tau]
                    rows[key]["cov"].append(cert / n)
                    rows[key]["risk"].append(err / n)
            cells = {}
            for key in ("naive", "oracle", "robust"):
                if not rows[key]["cov"]:
                    cells[key] = None
                    continue
                cov = float(np.mean(rows[key]["cov"]))
                risk = float(np.mean(rows[key]["risk"]))
                viol = risk > args.alpha
                cells[key] = {"cov": cov, "risk": risk, "violation": viol}
                agg[key][deploy]["viol"] += int(viol)
                agg[key][deploy]["n"] += 1
                agg[key][deploy]["cov"].append(cov)
            per_ds[deploy] = cells
            f = lambda c: (f"{c['cov']:9.1%} {c['risk']:7.4f} "  # noqa: E731
                           f"{'X' if c['violation'] else ' ':>1s}") if c else f"{'-':>19s}"
            print(f"{name:15s} {deploy:>8s} | {f(cells['naive'])} | "
                  f"{f(cells['oracle']):>19s} | {f(cells['robust']):>19s}")
        out["datasets"][name] = per_ds

    print()
    summary = {}
    for key in ("naive", "oracle", "robust"):
        summary[key] = {}
        for m in MECHS:
            a = agg[key][m]
            summary[key][m] = {
                "violations": a["viol"], "n": a["n"],
                "mean_cov": float(np.mean(a["cov"])) if a["cov"] else None}
            print(f"{key:7s} deploy={m:8s}: budget violations {a['viol']}/{a['n']}, "
                  f"mean coverage {np.mean(a['cov']):.1%}")
    out["_summary"] = summary

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
