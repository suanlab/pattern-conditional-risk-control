"""Corollary B: does mask-group conditional calibration buy anything?

Two questions, deliberately separated because they have different answers.

Q1 (what Cor. B is actually for). A single marginal lambda controls the risk on
    average over masks, but nothing stops the risk from concentrating in the hard
    masks. Grouping the mask space and calibrating per group at delta/B should
    control the risk *within* every group, at some coverage cost. Do the marginal
    per-group risks actually exceed alpha, and does grouping fix them?

Q2 (what Cor. B is NOT for). Section 5.6 found that calibrating under MCAR and
    deploying under self-masking MNAR breaks the budget. Grouping by mask cannot
    fix that: the MNAR problem is not that the *mask distribution* shifts, it is
    that conditional on the mask the true missing values sit in the tails, i.e.
    P(X_M | M) shifts. We predict grouping does not repair the MNAR case and test
    it, so the paper states the limitation from evidence rather than hope.

Grouping. Features are ranked by their baseline (Q10-Q90) bound width on training
data; the widest third are "wide". Group b = min(#wide features in M, 2), giving
B = 3 groups. The rule uses only training data and the mask, never the calibration
labels, so it does not disturb assumption A1.

Usage:
    python3 -u scripts/run_u1_corB_groups.py --out results/u1_corB.json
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
N_GROUPS = 3


def cp_upper(k, n, delta):
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def prep(name, missing_rate, seed, cal_mode, eval_mode, delta):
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
        lo = np.quantile(Xtr, tau, axis=0)
        hi = np.quantile(Xtr, 1.0 - tau, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                            float(lo[j]), float(hi[j]))
            b[j] = (elo - shifts[j], ehi - shifts[j])
        bounds[tau] = b

    # "wide" features from the training-data baseline widths (no calibration data)
    w0 = bounds[0.10][:, 1] - bounds[0.10][:, 0]
    wide = set(np.argsort(w0)[-max(1, d // 3):].tolist())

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

    tables = {m: mask_table(X_np, d, k, seed, m, ref_med) for m in {cal_mode, eval_mode}}
    cal_masks = {int(i): tables[cal_mode][int(i)] for i in cal_idx}
    ev_masks = {int(i): tables[eval_mode][int(i)] for i in ev_idx}

    def group_of(m):
        return min(sum(1 for j in m if j in wide), N_GROUPS - 1)

    def tally(idx, masks, tau):
        """Return per-group (n, cert, err)."""
        b = bounds[tau]
        acc = np.zeros((N_GROUPS, 3))
        for i in idx:
            m = masks[i]
            g = group_of(m)
            obs = np.ones(d, dtype=bool)
            obs[m] = False
            base = bias + contrib[i, obs].sum()
            fmin = base + b[m, 0].sum()
            fmax = base + b[m, 1].sum()
            acc[g, 0] += 1
            if fmin > 0 or fmax < 0:
                acc[g, 1] += 1
                if (1 if fmin > 0 else 0) != true_label[i]:
                    acc[g, 2] += 1
        return acc

    cal_tab = {tau: tally(cal_idx, cal_masks, tau) for tau in TAUS}
    ev_tab = {tau: tally(ev_idx, ev_masks, tau) for tau in TAUS}
    return {"d": d, "cal_tab": cal_tab, "ev_tab": ev_tab,
            "n_cal": len(cal_idx), "n_eval": len(ev_idx)}


def select(risk_ucb_by_tau, alpha):
    """Fixed-sequence walk along the chain; returns the last tau that passes."""
    best = None
    for tau in TAUS:
        if all(risk_ucb_by_tau[t] <= alpha for t in TAUS if t <= tau):
            best = tau
        else:
            break
    return best


def run(rec, alpha, delta):
    cal, ev = rec["cal_tab"], rec["ev_tab"]

    # --- marginal calibration: one tau from the pooled calibration risk
    ucb_pool = {tau: cp_upper(int(cal[tau][:, 2].sum()), int(cal[tau][:, 0].sum()), delta)
                for tau in TAUS}
    tau_m = select(ucb_pool, alpha)

    # --- group calibration: one tau per group at delta/B
    tau_g = {}
    for g in range(N_GROUPS):
        if cal[TAUS[0]][g, 0] == 0:
            tau_g[g] = None
            continue
        ucb_g = {tau: cp_upper(int(cal[tau][g, 2]), int(cal[tau][g, 0]), delta / N_GROUPS)
                 for tau in TAUS}
        tau_g[g] = select(ucb_g, alpha)

    def eval_marginal():
        if tau_m is None:
            return None
        t = ev[tau_m]
        per_g = [(t[g, 2] / t[g, 0]) if t[g, 0] else None for g in range(N_GROUPS)]
        return {"tau": tau_m,
                "cov": float(t[:, 1].sum() / t[:, 0].sum()),
                "risk": float(t[:, 2].sum() / t[:, 0].sum()),
                "per_group_risk": per_g,
                "max_group_risk": max([r for r in per_g if r is not None], default=None)}

    def eval_grouped():
        cov = err = tot = 0.0
        per_g = []
        for g in range(N_GROUPS):
            tg = tau_g.get(g)
            if tg is None:
                per_g.append(None)
                continue
            t = ev[tg]
            if t[g, 0] == 0:
                per_g.append(None)
                continue
            per_g.append(float(t[g, 2] / t[g, 0]))
            cov += t[g, 1]; err += t[g, 2]; tot += t[g, 0]
        if tot == 0:
            return None
        return {"tau_by_group": tau_g,
                "cov": float(cov / tot), "risk": float(err / tot),
                "per_group_risk": per_g,
                "max_group_risk": max([r for r in per_g if r is not None], default=None)}

    return {"marginal": eval_marginal(), "grouped": eval_grouped()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/u1_corB.json")
    args = ap.parse_args()

    out = {"_alpha": args.alpha, "_delta": args.delta, "_n_groups": N_GROUPS,
           "_seeds": args.seeds, "settings": {}}

    for cal_m, ev_m, label in [
        ("mcar", "mcar", "Q1 matched MCAR (does grouping fix per-group risk?)"),
        ("mcar", "extreme", "Q2 MCAR->MNAR shift (grouping should NOT fix it)"),
    ]:
        print(f"\n=== {label} | alpha={args.alpha} ===")
        print(f"{'dataset':16s} | {'marginal: cov':>13s} {'risk':>7s} {'maxgrp':>7s} "
              f"| {'grouped: cov':>12s} {'risk':>7s} {'maxgrp':>7s}")
        print("-" * 88)
        per_ds = {}
        m_viol = g_viol = n = 0
        m_covs, g_covs = [], []
        infeasible = []          # protocol_v2: show these, never drop them silently
        for name in args.datasets:
            res = []
            n_cal = None
            for s in args.seeds:
                rec = prep(name, args.missing_rate, s, cal_m, ev_m, args.delta)
                if rec:
                    n_cal = rec.get("n_cal", n_cal)
                    res.append(run(rec, args.alpha, args.delta))
            res = [r for r in res if r["marginal"] and r["grouped"]]
            if not res:
                # Splitting delta across B groups raises the Prop. U2 floor to
                # ln(B/delta)/ln(1/(1-alpha)) points *per group*, so a small
                # calibration split admits no selection at all.
                need = int(np.ceil(np.log(N_GROUPS / args.delta)
                                   / np.log(1 / (1 - args.alpha))))
                infeasible.append({"dataset": name, "n_cal": n_cal,
                                   "per_group_points_required": need,
                                   "total_points_required": need * N_GROUPS})
                print(f"{name:16s} | INFEASIBLE at delta/{N_GROUPS}: needs ~{need} "
                      f"points per group (~{need * N_GROUPS} total), split has {n_cal}")
                continue
            mm = {kk: float(np.mean([r["marginal"][kk] for r in res]))
                  for kk in ("cov", "risk", "max_group_risk")}
            gg = {kk: float(np.mean([r["grouped"][kk] for r in res]))
                  for kk in ("cov", "risk", "max_group_risk")}
            per_ds[name] = {"marginal": mm, "grouped": gg}
            m_viol += int(mm["max_group_risk"] > args.alpha)
            g_viol += int(gg["max_group_risk"] > args.alpha)
            m_covs.append(mm["cov"]); g_covs.append(gg["cov"])
            n += 1
            print(f"{name:16s} | {mm['cov']:13.1%} {mm['risk']:7.4f} "
                  f"{mm['max_group_risk']:7.4f} | {gg['cov']:12.1%} {gg['risk']:7.4f} "
                  f"{gg['max_group_risk']:7.4f}")
        out["settings"][label] = {
            "cal_mask": cal_m, "eval_mask": ev_m, "datasets": per_ds,
            "marginal_group_violations": m_viol, "grouped_group_violations": g_viol,
            "n": n, "infeasible": infeasible, "n_infeasible": len(infeasible),
            "marginal_mean_cov": float(np.mean(m_covs)) if m_covs else None,
            "grouped_mean_cov": float(np.mean(g_covs)) if g_covs else None,
        }
        print(f"  -> per-group budget violations: marginal {m_viol}/{n}, "
              f"grouped {g_viol}/{n} | mean cov {np.mean(m_covs):.1%} -> "
              f"{np.mean(g_covs):.1%}"
              + (f" | infeasible at delta/{N_GROUPS}: {len(infeasible)} "
                 f"({', '.join(i['dataset'] for i in infeasible)})"
                 if infeasible else ""))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
