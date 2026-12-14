"""Audit follow-up: can the acquisition loop be brought back under the guarantee?

scripts/audit_loop_risk.py showed that calibrating the step-0 certificate does
not control the risk of the certify-acquire-abstain loop: acquisition tightens
the bound, which enlarges the certified set, and samples that abstained at step 0
can be certified with the wrong label later. On phoneme the loop realises 0.171
against a budget of 0.10.

The repair is to calibrate the quantity actually deployed. Define the loss on the
whole loop under a fixed policy and budget,

    l_loop(tau) = 1{ the loop returns a certificate whose label differs from the
                     full-information decision },

and select tau against that.

A first version of this script assumed the fixed-sequence walk needs monotonicity
to be valid, so it applied a Bonferroni delta/|grid| once the loop loss turned out
to be non-monotone. That was wrong, and expensively so: fixed-sequence testing
controls the error at level delta for ANY pre-specified order and ANY loss --
walking the order and stopping at the first failure confines the error event to
one deterministic index whatever the risk curve does. Monotonicity buys power (the
walk cannot be stopped early by a spurious dip, and the selected point is
coverage-maximal among feasible ones), not validity. So the correct rule is the
plain walk at delta; the union bound cost a dataset's feasibility for nothing.

Three rules are reported so the difference is visible:
    step0    the broken rule: calibrate the step-0 certificate, deploy the loop
    loop     calibrate the loop loss, fixed-sequence at delta  <- correct
    loop-bf  same with Bonferroni delta/|grid|                 <- unnecessarily
                                                                  conservative,
                                                                  kept as a check

Usage:
    python3 -u scripts/audit_loop_repair.py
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
    if len(missing) == 0:
        return int(base > 0)
    lo = base + bounds[missing, 0].sum()
    hi = base + bounds[missing, 1].sum()
    if lo > 0:
        return 1
    if hi < 0:
        return 0
    return None


def prep(name):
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
    return d, bias, contrib, true_label, bounds_by_tau, len(X_test)


def loop_outcome(base_full, contrib_i, B, m, width, budget):
    """Run greedy acquisition to the certificate. Returns (label|None, n_acq)."""
    c = cert_label(base_full, B, m)
    if c is not None:
        return c, 0
    order = [int(m[t]) for t in np.argsort(-width[m])][:budget]
    remaining = list(m)
    for step, j in enumerate(order):
        remaining = [q for q in remaining if q != j]
        base = base_full + sum(contrib_i[q] for q in m if q not in remaining)
        c = cert_label(base, B, np.array(remaining, dtype=int))
        if c is not None:
            return c, step + 1
    return None, len(order)


def eval_dataset(name, alpha, delta, seed, k, budget, cache):
    if name not in cache:
        cache[name] = prep(name)
    if cache[name] is None:
        return None
    d, bias, contrib, true_label, bounds_by_tau, n = cache[name]
    cal_idx, ev_idx = make_split(n, seed)
    kk = min(k, d - 1)
    masks = mask_table(contrib, d, kk, seed, "mcar")

    def measure(idx, tau, mode):
        """(#errors, #certified, total acquisitions) at tau over idx."""
        B = bounds_by_tau[tau]
        width = B[:, 1] - B[:, 0]
        err = cert = acq = 0
        for i in idx:
            m = masks[i]
            obs = np.ones(d, dtype=bool); obs[m] = False
            base_full = bias + contrib[i, obs].sum()
            if mode == "step0":
                c, na = cert_label(base_full, B, m), 0
            else:
                c, na = loop_outcome(base_full, contrib[i], B, m, width, budget)
            acq += na
            if c is not None:
                cert += 1
                err += int(c != true_label[i])
        return err, cert, acq

    curves = {}
    for mode in ("step0", "loop"):
        cal = [measure(cal_idx, t, mode) for t in TAUS]
        ev = [measure(ev_idx, t, mode) for t in TAUS]
        curves[mode] = {"cal": cal, "ev": ev}

    nc, ne = len(cal_idx), len(ev_idx)
    cal_loop_risk = [c[0] / nc for c in curves["loop"]["cal"]]
    mono_loop = all(cal_loop_risk[i] <= cal_loop_risk[i + 1] + 1e-12
                    for i in range(len(TAUS) - 1))

    def select(mode, dlt):
        cal = curves[mode]["cal"]
        tau_hat = None
        for t_i, tau in enumerate(TAUS):
            if cp_upper(cal[t_i][0], nc, dlt) <= alpha:
                tau_hat = tau
            else:
                break
        return tau_hat

    out = {"mono_loop_risk": mono_loop, "n_cal": nc, "n_eval": ne}
    for label, mode, dlt in (("step0", "step0", delta),
                             ("loop", "loop", delta),
                             ("loop_bf", "loop", delta / len(TAUS))):
        t = select(mode, dlt)
        if t is None:
            out[label] = None
            continue
        i = TAUS.index(t)
        e_err, e_cert, e_acq = curves["loop"]["ev"][i]     # always judged on the loop
        out[label] = {"tau_hat": t, "loop_risk": e_err / ne, "loop_cov": e_cert / ne,
                      "mean_acq": e_acq / ne, "violation": bool(e_err / ne > alpha)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--k-missing", type=int, default=4)
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/audit_loop_repair.json")
    args = ap.parse_args()

    print(f"alpha={args.alpha} delta={args.delta} k={args.k_missing} "
          f"budget={args.budget} seeds={args.seeds}")
    print(f"{'dataset':16s} {'mono?':>6s} | "
          f"{'s0 tau':>6s} {'s0 risk':>8s} {'viol':>5s} | "
          f"{'lp tau':>6s} {'lp risk':>8s} {'viol':>5s} {'acq':>5s} | "
          f"{'bf tau':>6s} {'bf risk':>8s} {'viol':>5s} {'acq':>5s}")
    print("-" * 108)
    cache, per_ds = {}, {}
    for name in args.datasets:
        recs = [eval_dataset(name, args.alpha, args.delta, s, args.k_missing,
                             args.budget, cache) for s in args.seeds]
        recs = [r for r in recs if r]
        if not recs:
            print(f"{name:16s}  [skip]")
            continue

        def agg(label, field):
            v = [r[label][field] for r in recs if r.get(label)]
            return float(np.mean(v)) if v else None

        def viol(label):
            v = [r[label]["violation"] for r in recs if r.get(label)]
            return int(sum(v)) if v else None

        nfeas = {lab: sum(1 for r in recs if r.get(lab)) for lab in
                 ("step0", "loop", "loop_bf")}
        rec = {"mono_loop_frac": float(np.mean([r["mono_loop_risk"] for r in recs])),
               "n_feasible": nfeas}
        for lab in ("step0", "loop", "loop_bf"):
            rec[lab] = {"tau_hat": agg(lab, "tau_hat"), "loop_risk": agg(lab, "loop_risk"),
                        "loop_cov": agg(lab, "loop_cov"), "mean_acq": agg(lab, "mean_acq"),
                        "violations": viol(lab)}
        per_ds[name] = rec
        f = lambda lab, k, w=8, p=4: (f"{rec[lab][k]:{w}.{p}f}"
                                      if rec[lab][k] is not None else f"{'n/a':>{w}s}")
        print(f"{name:16s} {rec['mono_loop_frac']:6.0%} | "
              f"{f('step0','tau_hat',6,2)} {f('step0','loop_risk')} "
              f"{str(rec['step0']['violations']):>5s} | "
              f"{f('loop','tau_hat',6,2)} {f('loop','loop_risk')} "
              f"{str(rec['loop']['violations']):>5s} {f('loop','mean_acq',5,2)} | "
              f"{f('loop_bf','tau_hat',6,2)} {f('loop_bf','loop_risk')} "
              f"{str(rec['loop_bf']['violations']):>5s} {f('loop_bf','mean_acq',5,2)}")

    print("-" * 108)
    nseed = len(args.seeds)
    # Compare acquisition cost only on datasets where every rule is feasible: the
    # tightened level drops one, and averaging 9 against 8 is the same defect the
    # robust arm had. Filter on `is not None`, never on
    # truthiness -- a dataset that needs exactly 0.00 acquisitions is a real datum.
    matched = [n for n, v in per_ds.items()
               if all(v[l]["mean_acq"] is not None for l in ("step0", "loop", "loop_bf"))]
    for lab in ("step0", "loop", "loop_bf"):
        tot = sum(v[lab]["violations"] or 0 for v in per_ds.values())
        feas = sum(v["n_feasible"][lab] for v in per_ds.values())
        cov = [v[lab]["loop_cov"] for v in per_ds.values()
               if v[lab]["loop_cov"] is not None]
        acq = [per_ds[n][lab]["mean_acq"] for n in matched]
        print(f"{lab:8s} budget violations {tot:2d}/{len(per_ds)*nseed} "
              f"(dataset-seed cells) | feasible {feas}/{len(per_ds)*nseed} | "
              f"mean loop coverage {np.mean(cov):.1%} | "
              f"mean acquisitions {np.mean(acq):.2f} (n={len(matched)} matched)")
    mono = [v["mono_loop_frac"] for v in per_ds.values()]
    print(f"\nloop-loss monotone in tau on {np.mean(mono):.0%} of dataset-seed cells "
          f"({sum(1 for m in mono if m == 1.0)}/{len(mono)} datasets always monotone)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f_:
        json.dump({"_alpha": args.alpha, "_delta": args.delta, "_k": args.k_missing,
                   "_budget": args.budget, "_seeds": args.seeds,
                   "datasets": per_ds}, f_, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
