"""U1 pilot: calibrate the RISK, not the coverage (docs/u1_theorem_sketch.md).

Decisive test of prediction P1: because a sound certificate only fires with a
margin, the false-certificate risk R(tau) = P(certified AND flip) of the
uncalibrated [Q10,Q90] box is already far below alpha. So selecting the
completion-set width by RCPS on R directly should pick a *narrower* box than
Q10-Q90 and therefore *increase* certification coverage, while carrying a
finite-sample guarantee -- the opposite of what conformal coverage calibration
did in KG2.

Family: U_j(tau) = [Q_tau, Q_{1-tau}] from TRAINING data (fixed, independent of
the calibration split, so Theorem U1 assumption A1 holds). tau increases =>
box narrows => certification rises and risk rises (Prop. 2 monotonicity).

Procedure per dataset/seed:
  1. split the test set into calibration / evaluation halves,
  2. on calibration, R_hat(tau) and its Clopper-Pearson upper bound at 1-delta,
  3. RCPS pick tau_hat = sup{tau : R_hat^+(tau') <= alpha for all tau' <= tau},
  4. on evaluation, report realized risk and coverage at tau_hat vs the
     Q10-Q90 default (tau=0.10).

Reported checks:
  P1  cov(tau_hat) > cov(0.10)  and  eval risk <= alpha
  P2  R_hat(tau) and cov(tau) monotone non-decreasing in tau

Usage:
    python3 -u scripts/run_u1_risk_calibration_pilot.py --out results/u1_pilot.json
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

# tau = 0.5 is the degenerate endpoint: the box collapses to the training median,
# so the "certificate" reduces to median-imputation prediction with no robustness
# left. Including it makes that degeneracy visible instead of hiding it behind a
# truncated grid.
TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]


def cp_upper(k: int, n: int, delta: float) -> float:
    """Clopper-Pearson exact (1-delta) upper bound for a Binomial proportion."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def cp_lower(k: int, n: int, delta: float) -> float:
    """Clopper-Pearson exact (1-delta) lower bound for a Binomial proportion."""
    if n == 0 or k <= 0:
        return 0.0
    return float(beta_dist.ppf(delta, k, n - k + 1))


def _pick_missing(rng, d, k, x_np, ref_median, mask_mode):
    """MCAR: uniform k features. extreme: self-masking MNAR (farthest from median)."""
    if mask_mode == "extreme":
        return np.argsort(np.abs(x_np - ref_median))[-k:]
    return rng.choice(d, size=k, replace=False)


def eval_dataset(name, delta, missing_rate, seed, mask_mode="mcar"):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    X_train = info.X_train.float()
    X_test = info.X_test.float()
    d = info.num_features
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if not ckpt.exists():
        return None
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()

    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    Xtr = X_train.numpy()

    # Per-tau exact per-feature contribution bounds (family fixed by TRAIN quantiles).
    bounds_by_tau = {}
    for tau in TAUS:
        lo_q = np.quantile(Xtr, tau, axis=0)
        hi_q = np.quantile(Xtr, 1.0 - tau, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(
                model.get_feature_network(j), float(lo_q[j]), float(hi_q[j])
            )
            b[j] = (elo - shifts[j], ehi - shifts[j])
        bounds_by_tau[tau] = b

    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack(
            [model.feature_contribution(X_test[:, j], j).numpy() for j in range(d)], axis=1
        )
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)

    n = len(X_test)
    # Shared protocol source: identical split and masks in every script at the
    # same seed, and paired across all tau. The MNAR reference is a training
    # statistic, never a calibration one.
    cal_idx, ev_idx = make_split(n, seed)
    ref_median = np.median(Xtr, axis=0)
    k = n_missing(d, missing_rate)
    masks = mask_table(X_test.numpy(), d, k, seed, mask_mode, ref_median)

    def stats(idx, tau):
        b = bounds_by_tau[tau]
        cert = err = 0
        for i in idx:
            m = masks[i]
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

    curve = {}
    for tau in TAUS:
        c_cert, c_err, c_n = stats(cal_idx, tau)
        e_cert, e_err, e_n = stats(ev_idx, tau)
        curve[tau] = {
            "cal_cov": c_cert / c_n, "cal_risk": c_err / c_n,
            "cal_risk_ucb": cp_upper(c_err, c_n, delta),
            "eval_cov": e_cert / e_n, "eval_risk": e_err / e_n,
            "eval_cert": e_cert, "eval_n": e_n,
        }

    return {
        "d": d, "k_missing": k, "n_cal": len(cal_idx), "n_eval": len(ev_idx),
        "curve": curve,
        # P2: monotonicity of the calibration curve
        "mono_risk": all(curve[TAUS[i]]["cal_risk"] <= curve[TAUS[i + 1]]["cal_risk"] + 1e-12
                         for i in range(len(TAUS) - 1)),
        "mono_cov": all(curve[TAUS[i]]["cal_cov"] <= curve[TAUS[i + 1]]["cal_cov"] + 1e-12
                        for i in range(len(TAUS) - 1)),
    }


def rcps_select(curve, alpha, delta):
    """tau_hat = sup{tau : UCB(tau') <= alpha for all tau' <= tau}, plus diagnostics.

    The curve does not depend on alpha, so one pass serves every alpha.
    """
    tau_hat = None
    for tau in TAUS:
        if all(curve[t]["cal_risk_ucb"] <= alpha for t in TAUS if t <= tau):
            tau_hat = tau
    if tau_hat is None:
        return None
    sel, base = curve[tau_hat], curve[0.10]
    cov_lb = cp_lower(sel["eval_cert"], sel["eval_n"], delta)
    return {
        "tau_hat": tau_hat,
        "degenerate": tau_hat >= 0.5,      # box collapsed to a point = imputation
        "eval_cov": sel["eval_cov"], "eval_risk": sel["eval_risk"],
        "baseline_cov": base["eval_cov"], "baseline_risk": base["eval_risk"],
        "cov_gain_pp": (sel["eval_cov"] - base["eval_cov"]) * 100,
        "selective_risk_bound": (alpha / cov_lb) if cov_lb > 0 else float("inf"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.10])
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mask-mode", choices=["mcar", "extreme"], default="mcar")
    ap.add_argument("--out", default="results/u1_pilot.json")
    args = ap.parse_args()

    out = {"_alphas": args.alphas, "_delta": args.delta, "_taus": TAUS,
           "_missing_rate": args.missing_rate, "_mask_mode": args.mask_mode,
           "_seeds": args.seeds, "datasets": {}, "by_alpha": {}}

    # curves are alpha-independent: compute once per (dataset, seed)
    curves = {}
    for name in args.datasets:
        recs = [eval_dataset(name, args.delta, args.missing_rate, s, args.mask_mode)
                for s in args.seeds]
        recs = [r for r in recs if r]
        if recs:
            curves[name] = recs
            out["datasets"][name] = {
                "d": recs[0]["d"], "k_missing": recs[0]["k_missing"],
                "P2_monotone": all(r["mono_risk"] and r["mono_cov"] for r in recs),
                "curve_seed0": {str(t): recs[0]["curve"][t] for t in TAUS},
            }
        else:
            print(f"{name:16s}  [SKIP] no checkpoint")

    for alpha in args.alphas:
        print(f"\n=== alpha={alpha}  delta={args.delta}  mask={args.mask_mode} ===")
        print(f"{'dataset':16s} {'tau_hat':>8s} {'cov(Q10Q90)':>12s} {'cov(tau^)':>10s} "
              f"{'gain pp':>8s} {'evalrisk':>9s} {'degen':>6s} {'P1':>5s} {'P2':>4s}")
        print("-" * 88)
        p1_pass = p1_total = 0
        per_ds = {}
        for name, recs in curves.items():
            sels = [rcps_select(r["curve"], alpha, args.delta) for r in recs]
            sels = [s for s in sels if s]
            if not sels:
                # Even the widest box fails the UCB test: the calibration split is
                # too small to certify this alpha at all (e.g. 0 errors out of 30
                # still gives a Clopper-Pearson upper bound near 0.10).
                n_cal = recs[0]["n_cal"]
                per_ds[name] = {"infeasible": True, "n_cal": n_cal, "P1_pass": False}
                p1_total += 1
                print(f"{name:16s} {'n/a':>8s} {'-':>12s} {'-':>10s} {'-':>8s} "
                      f"{'-':>9s} {'-':>6s} {'INFEAS':>5s}   (n_cal={n_cal})")
                continue
            gain = float(np.mean([s["cov_gain_pp"] for s in sels]))
            risk = float(np.mean([s["eval_risk"] for s in sels]))
            bcov = float(np.mean([s["baseline_cov"] for s in sels]))
            scov = float(np.mean([s["eval_cov"] for s in sels]))
            degen = all(s["degenerate"] for s in sels)
            mono = out["datasets"][name]["P2_monotone"]
            ok1 = gain > 0 and risk <= alpha
            p1_pass += int(ok1); p1_total += 1
            per_ds[name] = {
                "tau_hat_by_seed": [s["tau_hat"] for s in sels],
                "mean_cov_baseline": bcov, "mean_cov_selected": scov,
                "mean_cov_gain_pp": gain, "mean_eval_risk": risk,
                "all_degenerate": degen, "P1_pass": ok1,
                "mean_selective_risk_bound": float(np.mean(
                    [s["selective_risk_bound"] for s in sels])),
            }
            print(f"{name:16s} {str(sels[0]['tau_hat']):>8s} {bcov:12.1%} {scov:10.1%} "
                  f"{gain:+8.1f} {risk:9.4f} {'YES' if degen else 'no':>6s} "
                  f"{'OK' if ok1 else 'FAIL':>5s} {'OK' if mono else 'NO':>4s}")
        n_degen = sum(1 for v in per_ds.values() if v.get("all_degenerate"))
        n_infeas = sum(1 for v in per_ds.values() if v.get("infeasible"))
        verdict = "PASS" if p1_pass >= 5 else "FAIL"
        out["by_alpha"][str(alpha)] = {
            "datasets": per_ds, "P1_pass_count": f"{p1_pass}/{p1_total}",
            "P1_verdict": verdict, "n_degenerate": n_degen, "n_infeasible": n_infeas,
        }
        print(f"P1 {p1_pass}/{p1_total} (kill gate >=5/9): {verdict} | "
              f"degenerate(tau=0.5, pure imputation): {n_degen}/{p1_total} | infeasible(cal too small): {n_infeas}/{p1_total}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
