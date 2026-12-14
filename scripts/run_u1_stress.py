"""U1 stress tests: (a) mask shift, (b) robustness radius floor, (c) vector allocation.

Extends the U1 pilot (docs/u1_theorem_sketch.md) along three axes.

(a) MASK SHIFT / exchangeability (prediction P3). Theorem U1 needs the calibration
    and test (X, M) to be exchangeable. We break that on purpose: calibrate under
    MCAR, evaluate under a self-masking MNAR mechanism that hides each sample's
    most extreme features. If realized risk then exceeds alpha, the guarantee is
    only as good as the mask assumption -- which we would rather measure than
    assume. We also run the matched MNAR->MNAR case, where the theorem should hold.

(b) ROBUSTNESS RADIUS (degeneracy guard). The pilot found that a loose budget
    drives tau -> 0.5, collapsing the box to the training median so the
    certificate degenerates into risk-controlled median imputation. We define the
    radius of a configuration as the average per-feature marginal mass the box
    covers,
        rho(tau) = mean_j (1 - 2 tau_j)   in [0, 1],
    (rho = 0.8 at the Q10-Q90 default, rho = 0 at the degenerate point), and run
    RCPS under a floor rho >= rho_min. This turns the method into an explicit
    three-axis frontier: coverage vs risk vs robustness.

(c) VECTOR ALLOCATION along a monotone path. Theorem U1 for a vector lambda needs
    multiplicity control over the grid. We avoid that cost entirely by walking a
    one-parameter *chain*: tau_j(s) = clip(s * c_j, 0, 0.5) with c_j proportional
    to feature j's baseline bound width. Every step is nested, so the
    configurations are totally ordered and fixed-sequence testing gives FWER
    control with no correction (see sketch section 7). Wide features shrink first,
    which is where certification gains the most per unit of risk. We compare this
    against the uniform-tau chain at matched alpha.

Usage:
    python3 -u scripts/run_u1_stress.py --out results/u1_stress.json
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
from src.protocol_sampling import make_split, masks_by_mode, n_missing  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

# The pre-registered grid (results/protocol_v2.json). Uniform allocation over it
# reproduces the [Q_tau, Q_{1-tau}] family exactly, so rho = 0.80 is reachable.
TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]
N_STEPS = len(TAUS)


def cp_upper(k: int, n: int, delta: float) -> float:
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def build_chain(model, Xtr, shifts, d, allocation):
    """Return a list of (tau_vector, per-feature bounds, radius), nested & ordered.

    uniform : tau_j = s for all j.
    width   : tau_j = clip(s * c_j, 0, 0.5), c_j proportional to baseline bound
              width (wide features shrink first). Monotone in s, hence a chain.
    """
    if allocation == "width":
        lo0 = np.quantile(Xtr, 0.10, axis=0)
        hi0 = np.quantile(Xtr, 0.90, axis=0)
        w = np.zeros(d)
        for j in range(d):
            elo, ehi = exact_feature_bounds(
                model.get_feature_network(j), float(lo0[j]), float(hi0[j]))
            w[j] = ehi - elo
        c = w / w.max() if w.max() > 0 else np.ones(d)
    else:
        c = np.ones(d)

    chain = []
    # s runs over the PRE-REGISTERED tau grid, not a uniform 13-step ramp. The
    # ramp omitted s = 0.10, so the rho >= 0.8 floor could only stop at
    # rho = 0.8333 -- a strictly wider box than the [Q10,Q90] default it was
    # being compared against, which made the "at the same radius" comparison
    # false by construction. With the pre-registered grid, uniform allocation
    # reaches rho = 0.80 exactly.
    for s in TAUS:
        tau = np.clip(s * c, 0.0, 0.5)
        lo_q = np.array([np.quantile(Xtr[:, j], tau[j]) for j in range(d)])
        hi_q = np.array([np.quantile(Xtr[:, j], 1.0 - tau[j]) for j in range(d)])
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(
                model.get_feature_network(j), float(lo_q[j]), float(hi_q[j]))
            b[j] = (elo - shifts[j], ehi - shifts[j])
        chain.append({"s": s, "tau": tau, "bounds": b,
                      "rho": float(np.mean(1.0 - 2.0 * tau))})
    return chain


def eval_dataset(name, delta, missing_rate, seed, cal_mode, eval_mode, allocation):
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
    chain = build_chain(model, Xtr, shifts, d, allocation)

    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack(
            [model.feature_contribution(X_test[:, j], j).numpy() for j in range(d)], axis=1)
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)

    n = len(X_test)
    X_np = X_test.numpy()
    # Split and masks come from the shared protocol source, so this script sees
    # exactly the masks every other script sees at the same seed. The MNAR
    # reference is a training statistic, never a calibration one.
    cal_idx, ev_idx = make_split(n, seed)
    ref_median = np.median(Xtr, axis=0)
    k = n_missing(d, missing_rate)
    all_masks = masks_by_mode(X_np, d, k, seed, cal_idx, ev_idx,
                              cal_mode, eval_mode, ref_median)
    cal_masks = {int(i): all_masks[int(i)] for i in cal_idx}
    ev_masks = {int(i): all_masks[int(i)] for i in ev_idx}

    def stats(idx, masks, b):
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

    curve = []
    for cfg in chain:
        c_cert, c_err, c_n = stats(cal_idx, cal_masks, cfg["bounds"])
        e_cert, e_err, e_n = stats(ev_idx, ev_masks, cfg["bounds"])
        curve.append({
            "s": cfg["s"], "rho": cfg["rho"],
            "cal_risk": c_err / c_n, "cal_risk_ucb": cp_upper(c_err, c_n, delta),
            "cal_cov": c_cert / c_n,
            "eval_cov": e_cert / e_n, "eval_risk": e_err / e_n,
        })
    return {"d": d, "k": k, "n_cal": len(cal_idx), "n_eval": len(ev_idx), "curve": curve}


def rcps_select(curve, alpha, rho_min=0.0):
    """Fixed-sequence selection along the chain, with an optional radius floor.

    Walk the chain from the widest box; stop before the first configuration whose
    calibration UCB exceeds alpha. Because the chain is nested (Prop. 2), the risk
    is monotone along it and fixed-sequence testing controls FWER without any
    multiplicity correction. The floor rho >= rho_min simply truncates the chain.
    """
    best = None
    for i, c in enumerate(curve):
        if c["rho"] < rho_min:
            break
        if all(curve[j]["cal_risk_ucb"] <= alpha for j in range(i + 1)):
            best = c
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
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rho-mins", type=float, nargs="+", default=[0.0, 0.5, 0.8])
    ap.add_argument("--out", default="results/u1_stress.json")
    args = ap.parse_args()

    # (cal mask, eval mask, allocation, rho_min) settings
    settings = [
        ("mcar", "mcar", "uniform", 0.0, "A0 baseline (matched MCAR)"),
        ("mcar", "extreme", "uniform", 0.0, "(a) P3 shift: calibrate MCAR -> test MNAR"),
        ("extreme", "extreme", "uniform", 0.0, "(a) matched MNAR (theorem should hold)"),
        ("mcar", "mcar", "width", 0.0, "(c) width-allocated vector chain"),
    ]
    for r in args.rho_mins:
        if r > 0:
            settings.append(("mcar", "mcar", "uniform", r, f"(b) radius floor rho>={r}"))

    out = {"_alpha": args.alpha, "_delta": args.delta, "_seeds": args.seeds,
           "_missing_rate": args.missing_rate, "settings": {}}

    # curves depend on (cal_mode, eval_mode, allocation) only
    cache = {}
    for cal_m, ev_m, alloc, rho_min, label in settings:
        key = (cal_m, ev_m, alloc)
        if key not in cache:
            cache[key] = {}
            for name in args.datasets:
                recs = [eval_dataset(name, args.delta, args.missing_rate, s,
                                     cal_m, ev_m, alloc) for s in args.seeds]
                recs = [r for r in recs if r]
                if recs:
                    cache[key][name] = recs

        print(f"\n=== {label} | alpha={args.alpha} delta={args.delta} ===")
        print(f"{'dataset':16s} {'rho(sel)':>9s} {'cov':>8s} {'evalrisk':>9s} "
              f"{'viol':>5s} {'degen':>6s}")
        print("-" * 60)
        per_ds, n_viol, n_ok, covs, risks = {}, 0, 0, [], []
        for name, recs in cache[key].items():
            sels = [rcps_select(r["curve"], args.alpha, rho_min) for r in recs]
            sels = [s for s in sels if s]
            if not sels:
                per_ds[name] = {"infeasible": True}
                print(f"{name:16s} {'n/a':>9s} {'-':>8s} {'-':>9s} {'-':>5s}   INFEAS")
                continue
            cov = float(np.mean([s["eval_cov"] for s in sels]))
            risk = float(np.mean([s["eval_risk"] for s in sels]))
            rho = float(np.mean([s["rho"] for s in sels]))
            viol = risk > args.alpha            # realized risk breaks the budget
            degen = rho <= 1e-9                 # box collapsed to a point
            n_viol += int(viol); n_ok += 1
            covs.append(cov); risks.append(risk)
            per_ds[name] = {"rho": rho, "eval_cov": cov, "eval_risk": risk,
                            "violation": viol, "degenerate": degen}
            print(f"{name:16s} {rho:9.2f} {cov:8.1%} {risk:9.4f} "
                  f"{'YES' if viol else 'no':>5s} {'YES' if degen else 'no':>6s}")
        out["settings"][label] = {
            "cal_mask": cal_m, "eval_mask": ev_m, "allocation": alloc,
            "rho_min": rho_min, "datasets": per_ds,
            "n_violations": n_viol, "n_evaluated": n_ok,
            "mean_cov": float(np.mean(covs)) if covs else None,
            "mean_risk": float(np.mean(risks)) if risks else None,
            "max_risk": float(np.max(risks)) if risks else None,
        }
        print(f"  -> risk-budget violations: {n_viol}/{n_ok} | "
              f"mean cov {np.mean(covs):.1%} | max risk {np.max(risks):.4f}"
              if covs else "  -> no feasible datasets")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
