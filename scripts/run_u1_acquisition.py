"""Certified acquisition on top of a calibrated completion set (claim C3).

When a certificate fails we do not give up: we request missing features until the
label is provably certified. This is the safety-directed analogue of active
feature acquisition -- the stopping rule is a soundness certificate rather than
an expected-utility threshold.

Setting. The completion set is the one Theorem U1 selects on the calibration
half (so the whole loop inherits the finite-sample risk guarantee); acquisition
runs on the evaluation half, on exactly the samples that fail to certify.

Policies compared, all on identical samples and masks:
    greedy   - safety-driven: largest certified bound width w_j per unit cost
    variance - information-driven (EDDI-flavoured): largest Var[f_j(X_j)] per
               unit cost, estimated on training data. Utility, not worst case.
    expcert  - myopically optimal for our own objective: the feature maximising
               the Monte-Carlo estimate of P(certified after acquiring it),
               drawing the unknown value from the training marginal of f_j.
               This is the strongest internal baseline -- it optimises exactly
               the quantity greedy only approximates.
    random   - acquire in random order (the naive control)
    oracle   - exhaustive search over subsets of the missing set for the cheapest
               subset whose acquisition certifies (feasible because k is small)

Reported: mean acquisitions (or cost) to certify, fraction certified, and the
gap to the oracle -- the number that decides whether "optimal for the modular
surrogate" survives contact with an exhaustive baseline.

Usage:
    python3 -u scripts/run_u1_acquisition.py --out results/u1_acquisition.json
"""
from __future__ import annotations

import argparse
import itertools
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


def certifies(base, bounds, missing):
    """Is the label certified once `missing` are the only unobserved features?"""
    if len(missing) == 0:
        return True                      # full information: the point prediction
    lo = base + bounds[missing, 0].sum()
    hi = base + bounds[missing, 1].sum()
    return bool(lo > 0 or hi < 0)


def acquire(base_full, contrib_i, bounds, missing, order):
    """Acquire in the given order until certified; return #acquired and cost idx."""
    remaining = list(missing)
    for step, j in enumerate(order):
        # acquiring j: its exact contribution replaces its interval
        remaining = [q for q in remaining if q != j]
        base = base_full + sum(contrib_i[q] for q in missing if q not in remaining)
        if certifies(base, bounds, np.array(remaining, dtype=int)):
            return step + 1, [q for q in order[: step + 1]]
    return len(order), list(order)


def oracle_min(base_full, contrib_i, bounds, missing, costs):
    """Cheapest subset of `missing` whose acquisition certifies (exhaustive)."""
    m = list(missing)
    best = (len(m), float(sum(costs[j] for j in m)))
    for r in range(1, len(m) + 1):
        found = None
        for sub in itertools.combinations(m, r):
            rem = np.array([q for q in m if q not in sub], dtype=int)
            base = base_full + sum(contrib_i[q] for q in sub)
            if certifies(base, bounds, rem):
                c = float(sum(costs[j] for j in sub))
                if found is None or c < found[1]:
                    found = (r, c)
        if found is not None:
            return found
    return best


def eval_dataset(name, alpha, delta, missing_rate, seed, hetero_cost, k_fixed=0):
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
        # training-marginal of each shape function: the only thing a policy may
        # use about an unobserved value (it must not peek at the true value)
        contrib_tr = np.stack(
            [model.feature_contribution(X_train[:, j], j).numpy() for j in range(d)], axis=1)
    var_tr = contrib_tr.var(axis=0)
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)

    n = len(X_test)
    cal_idx, ev_idx = make_split(n, seed)
    # k=1 makes every policy identical (acquiring the lone missing feature
    # restores full information), so acquisition is only meaningful for k>=2.
    k = k_fixed if k_fixed else max(1, int(d * missing_rate))
    k = min(k, d - 1)
    masks = mask_table(X_test.numpy(), d, k, seed, "mcar")
    # costs get their own stream so changing the cost model cannot shift masks
    costs = (np.random.RandomState(7_000_000 + seed).uniform(0.5, 3.0, size=d)
             if hetero_cost else np.ones(d))
    rng = np.random.RandomState(seed)          # random-order acquisition policy only

    # --- calibrated completion set from the calibration half (Theorem U1)
    def cal_risk(tau):
        b = bounds_by_tau[tau]
        cert = err = 0
        for i in cal_idx:
            m = masks[i]
            obs = np.ones(d, dtype=bool); obs[m] = False
            base = bias + contrib[i, obs].sum()
            if certifies(base, b, m):
                cert += 1
                lo = base + b[m, 0].sum()
                if (1 if lo > 0 else 0) != true_label[i]:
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

    # --- acquisition on the uncertified evaluation samples
    POLICIES = ("greedy", "variance", "expcert", "random", "oracle")
    res = {p: {"n_acq": [], "cost": []} for p in POLICIES}
    rng_mc = np.random.RandomState(1234)
    S = 64  # Monte-Carlo draws for the expected-certification policy
    n_uncert = 0
    width = B[:, 1] - B[:, 0]
    for i in ev_idx:
        m = masks[i]
        obs = np.ones(d, dtype=bool); obs[m] = False
        base_full = bias + contrib[i, obs].sum()
        if certifies(base_full, B, m):
            continue
        n_uncert += 1
        g_order = [int(m[t]) for t in np.argsort(-(width[m] / costs[m]))]
        v_order = [int(m[t]) for t in np.argsort(-(var_tr[m] / costs[m]))]
        r_order = [int(x) for x in rng.permutation(m)]

        # expected-certification: rank by MC P(certify | acquire j), value/cost
        p_cert = np.zeros(len(m))
        for t, j in enumerate(m):
            draws = contrib_tr[rng_mc.randint(0, len(contrib_tr), S), j]
            rem = np.array([q for q in m if q != j], dtype=int)
            ok = 0
            for v in draws:
                if certifies(base_full + v, B, rem):
                    ok += 1
            p_cert[t] = ok / S
        e_order = [int(m[t]) for t in np.argsort(-(p_cert / costs[m]))]

        for pol, order in (("greedy", g_order), ("variance", v_order),
                           ("expcert", e_order), ("random", r_order)):
            na, acq = acquire(base_full, contrib[i], B, m, order)
            res[pol]["n_acq"].append(na)
            res[pol]["cost"].append(float(sum(costs[j] for j in acq)))
        o_n, o_c = oracle_min(base_full, contrib[i], B, m, costs)
        res["oracle"]["n_acq"].append(o_n)
        res["oracle"]["cost"].append(o_c)

    if n_uncert == 0:
        return None
    out = {"tau_hat": tau_hat, "k": k, "d": d, "n_uncertified": n_uncert,
           "uncertified_frac": n_uncert / len(ev_idx)}
    for p in res:
        out[f"{p}_mean_acq"] = float(np.mean(res[p]["n_acq"]))
        out[f"{p}_mean_cost"] = float(np.mean(res[p]["cost"]))
    for p in POLICIES:
        if p == "oracle":
            continue
        out[f"{p}_gap_acq"] = out[f"{p}_mean_acq"] - out["oracle_mean_acq"]
        out[f"{p}_optimal_frac"] = float(np.mean(
            [a == o for a, o in zip(res[p]["n_acq"], res["oracle"]["n_acq"])]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--missing-rate", type=float, default=0.30)
    ap.add_argument("--k-missing", type=int, default=0,
                    help="override the number of missing features (0 = use rate)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/u1_acquisition.json")
    args = ap.parse_args()

    out = {"_alpha": args.alpha, "_delta": args.delta, "_seeds": args.seeds,
           "settings": {}}
    for hetero, label in ((False, "uniform cost"), (True, "heterogeneous cost")):
        print(f"\n=== {label} | alpha={args.alpha} ===")
        print(f"{'dataset':16s} {'unc%':>6s} {'greedy':>7s} {'varian':>7s} "
              f"{'expcert':>8s} {'random':>7s} {'oracle':>7s} {'g-gap':>6s} {'g=opt':>6s}")
        print("-" * 82)
        per_ds, gaps, opts = {}, [], []
        for name in args.datasets:
            recs = [eval_dataset(name, args.alpha, args.delta, args.missing_rate,
                                 s, hetero, args.k_missing) for s in args.seeds]
            recs = [r for r in recs if r]
            if not recs:
                print(f"{name:16s}  [skip]")
                continue
            key = "mean_cost" if hetero else "mean_acq"
            vals = {p: float(np.mean([r[f"{p}_{key}"] for r in recs]))
                    for p in ("greedy", "variance", "expcert", "random", "oracle")}
            unc = float(np.mean([r["uncertified_frac"] for r in recs]))
            opt = float(np.mean([r["greedy_optimal_frac"] for r in recs]))
            per_ds[name] = {"uncertified_frac": unc, **vals,
                            "gap": vals["greedy"] - vals["oracle"],
                            "greedy_optimal_frac": opt,
                            "tau_hat": recs[0]["tau_hat"], "k": recs[0]["k"]}
            gaps.append(vals["greedy"] - vals["oracle"]); opts.append(opt)
            print(f"{name:16s} {unc:6.1%} {vals['greedy']:7.2f} {vals['variance']:7.2f} "
                  f"{vals['expcert']:8.2f} {vals['random']:7.2f} {vals['oracle']:7.2f} "
                  f"{vals['greedy'] - vals['oracle']:+6.2f} {opt:6.1%}")
        out["settings"][label] = {
            "datasets": per_ds,
            "mean_gap": float(np.mean(gaps)) if gaps else None,
            "mean_greedy_optimal_frac": float(np.mean(opts)) if opts else None,
        }
        if gaps:
            print(f"  -> mean oracle gap {np.mean(gaps):+.3f}, "
                  f"greedy matches oracle on {np.mean(opts):.1%} of samples")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
