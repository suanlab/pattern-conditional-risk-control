"""Decisive test: does the completion set add coverage where it should?

Protocol and decision rule: results/protocol_decisive.json, committed before
this script was first run.

An internal audit found that the paper's headline (+6.7pp over a
set-free calibrated threshold) was measured at an operating point the paper
itself calls degenerate, that at the deployable floor rho >= 0.5 the gap is
+0.46pp with 4 wins and 5 losses, and that the set-free arm had a 13-point
grid while fixed-sequence testing makes any grid free. This script gives every
arm a fine grid, adds the two baselines the audits asked for -- a
mask-adaptive margin rule and a containment-calibrated box chosen by the same
walk -- and runs them where the budget binds: more features missing, smaller
alpha.

All arms share splits, MCAR masks, the loss 1{certified and != y_hat} and the
fixed-sequence walk with Clopper-Pearson bounds at level delta. Tallies are
vectorised over samples; a per-sample Python loop is too slow at this scale.

Usage:
    python3 -u scripts/run_u1_decisive.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta as beta_dist, binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

PROTO = json.loads(Path("results/protocol_decisive.json").read_text())
TAU_FLOOR = np.linspace(0.0, 0.25, 51)      # rho = 1 - 2 tau >= 0.5
TAU_FREE = np.linspace(0.0, 0.5, 101)
N_THRESH = 201
ARMS = ["quantile_floor", "quantile_free", "margin_global", "margin_adaptive", "contain_walk",
        # added after review (exploratory): containment on the SAME quantile family, and an
        # asymmetric per-feature margin rule with no set over inputs
        "contain_quantile", "margin_asym"]


def cp_upper(k, n, delta):
    return 1.0 if n == 0 or k >= n else float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


CKPT_DIR = "models"


def prep(name):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    d = info.num_features
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(f"{CKPT_DIR}/identifiable_nam_{name}.pt",
                                     map_location="cpu", weights_only=False))
    model.eval()
    Xtr = info.X_train.float().numpy()
    Xte = info.X_test.float().numpy()
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    bias = model.bias.item()

    def contribs(X):
        with torch.no_grad():
            return np.stack([model.feature_contribution(torch.as_tensor(X[:, j]), j).numpy()
                             for j in range(d)], axis=1)

    c_te, c_tr = contribs(Xte), contribs(Xtr)
    q10c, q90c = np.quantile(c_tr, 0.10, axis=0), np.quantile(c_tr, 0.90, axis=0)
    med = np.median(Xtr, axis=0)
    c_med = contribs(med[None, :].astype(np.float32))[0]
    scale = (np.quantile(Xtr, 0.75, axis=0) - np.quantile(Xtr, 0.25, axis=0)) / 1.349
    scale = np.where(scale > 1e-9, scale, Xtr.std(axis=0) + 1e-9)

    def bounds(lo, hi):
        b = np.zeros((d, 2))
        for j in range(d):
            e0, e1 = exact_feature_bounds(model.get_feature_network(j), float(lo[j]), float(hi[j]))
            b[j] = (e0 - shifts[j], e1 - shifts[j])
        return b

    qb, qedge = {}, {}
    for t in sorted(set(np.round(np.concatenate([TAU_FLOOR, TAU_FREE]), 6))):
        lo_t, hi_t = np.quantile(Xtr, t, axis=0), np.quantile(Xtr, 1 - t, axis=0)
        qb[t] = bounds(lo_t, hi_t)
        qedge[t] = (lo_t, hi_t)
    c_max = float(np.max(np.abs(Xtr - med) / scale))
    C_GRID = np.linspace(c_max, 0.0, N_THRESH)
    cb = {i: bounds(med - c * scale, med + c * scale) for i, c in enumerate(C_GRID)}
    return dict(d=d, Xte=Xte, bias=bias, c_te=c_te, ref=((bias + c_te.sum(1)) > 0).astype(int),
                c_med=c_med, med=med, scale=scale, qb=qb, qedge=qedge, cb=cb, C_GRID=C_GRID,
                q10c=q10c, q90c=q90c,
                sd=c_tr.std(axis=0), tmax=1.5 * float(np.abs(bias + c_tr.sum(1)).max()))


def run_cell(P, rate, alpha, delta, seeds):
    d, Xte, n = P["d"], P["Xte"], len(P["Xte"])
    k = n_missing(d, rate)
    T_GLOBAL = np.linspace(P["tmax"], 0.0, N_THRESH)
    C_ADAPT = np.linspace(20.0, 0.0, N_THRESH)
    out = {a: {"cov": [], "risk": [], "feasible": 0, "rho": [], "counts": []} for a in ARMS}
    for seed in seeds:
        cal, ev = make_split(n, seed)
        masks = mask_table(Xte, d, k, seed, "mcar")
        M = np.zeros((n, d), dtype=bool)
        for i in range(n):
            M[i, masks[i]] = True
        base = P["bias"] + (P["c_te"] * ~M).sum(1)
        x_hat = base + (P["c_med"][None, :] * M).sum(1)
        adapt_scale = (P["sd"][None, :] * M).sum(1)
        m_lo = ((P["c_med"] - P["q10c"])[None, :] * M).sum(1)   # room below the imputation
        m_hi = ((P["q90c"] - P["c_med"])[None, :] * M).sum(1)   # room above it
        ref = P["ref"]
        inside = (np.abs(Xte - P["med"]) / P["scale"])          # per-feature normalised distance
        miss_dist = np.where(M, inside, 0.0).max(1)             # max over the missing coordinates

        def box_tally(B):
            lo = base + (B[None, :, 0] * M).sum(1)
            hi = base + (B[None, :, 1] * M).sum(1)
            cert = (lo > 0) | (hi < 0)
            wrong = cert & ((lo > 0).astype(int) != ref)
            return cert, wrong

        def margin_tally(thr):
            cert = np.abs(x_hat) >= thr
            wrong = cert & ((x_hat > 0).astype(int) != ref)
            return cert, wrong

        def walk(steps, loss_at):
            sel = None
            for s in steps:
                if cp_upper(int(loss_at(s)[cal].sum()), len(cal), delta) <= alpha:
                    sel = s
                else:
                    break
            return sel

        def record(arm, tally):
            cert, wrong = tally
            out[arm]["cov"].append(float(cert[ev].mean()))
            out[arm]["risk"].append(float(wrong[ev].mean()))
            # per-seed counts (evaluated, certified, wrongly certified): selective risk
            # must be computed from these, not from aggregate risk and coverage
            out[arm]["counts"].append([int(len(ev)), int(cert[ev].sum()), int(wrong[ev].sum())])
            out[arm]["feasible"] += 1

        for arm, grid in (("quantile_floor", TAU_FLOOR), ("quantile_free", TAU_FREE)):
            s = walk([round(float(t), 6) for t in grid], lambda t: box_tally(P["qb"][t])[1])
            if s is not None:
                record(arm, box_tally(P["qb"][s]))
                out[arm]["rho"].append(1 - 2 * s)   # the radius the walk actually selected
        s = walk(list(T_GLOBAL), lambda t: margin_tally(t)[1])
        if s is not None:
            record("margin_global", margin_tally(s))
        s = walk(list(C_ADAPT), lambda c: margin_tally(c * adapt_scale)[1])
        if s is not None:
            record("margin_adaptive", margin_tally(s * adapt_scale))
        def asym_tally(c):
            one = (x_hat - c * m_lo) > 0
            zero = (x_hat + c * m_hi) < 0
            cert = one | zero
            wrong = cert & (one.astype(int) != ref)
            return cert, wrong

        s = walk(list(C_ADAPT), lambda c: asym_tally(c)[1])
        if s is not None:
            record("margin_asym", asym_tally(s))
        def q_out(t):
            lo_t, hi_t = P["qedge"][t]
            return (((Xte < lo_t) | (Xte > hi_t)) & M).any(1)
        s = walk([round(float(t), 6) for t in TAU_FREE], q_out)
        if s is not None:
            record("contain_quantile", box_tally(P["qb"][s]))
        # containment walk: the loss is "some missing coordinate left the box"
        s = walk(list(range(len(P["C_GRID"]))), lambda i: miss_dist > P["C_GRID"][i])
        if s is not None:
            record("contain_walk", box_tally(P["cb"][s]))
    return {a: {"cov": float(np.mean(v["cov"])) if v["cov"] else None,
                "risk": float(np.max(v["risk"])) if v["risk"] else None,   # MAX over seeds
                "risk_mean": float(np.mean(v["risk"])) if v["risk"] else None,
                "counts_per_seed": v["counts"],
                "feasible_seeds": v["feasible"],
                "rho": float(np.mean(v["rho"])) if v["rho"] else None,
                "n_degenerate_seeds": int(sum(1 for x in v["rho"] if x <= 0.02))}
            for a, v in out.items()}, k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=PROTO["datasets"])
    ap.add_argument("--out", default="results/confirmatory/u1_decisive.json")
    ap.add_argument("--ckpt-dir", default="models", help="models/seeds/sK for a retrained model")
    args = ap.parse_args()
    global CKPT_DIR
    CKPT_DIR = args.ckpt_dir
    seeds, delta = PROTO["seeds"], PROTO["delta"]
    res = {"_protocol": "results/protocol_decisive.json", "_ckpt_dir": args.ckpt_dir, "cells": {}}
    for name in args.datasets:
        P = prep(name)
        for rate in PROTO["missing_rates"]:
            for alpha in PROTO["alphas"]:
                r, k = run_cell(P, rate, alpha, delta, seeds)
                key = f"r{rate:.2f}_a{alpha:.2f}"
                res["cells"].setdefault(key, {})[name] = {"k_missing": k, "d": P["d"], **r}
                f = lambda a: (f"{r[a]['cov']*100:5.1f}" if r[a]["cov"] is not None else "  -  ")
                print(f"{name:15s} {key}  k={k:2d}  " + "  ".join(f"{a[:9]}={f(a)}" for a in ARMS),
                      flush=True)

    # ----- the pre-registered primary comparison -----
    binding = [c for c in res["cells"] if float(c[1:5]) >= 0.30 or float(c.split("_a")[1]) <= 0.05]
    per_ds = {}
    for c in binding:
        for name, v in res["cells"][c].items():
            a, b = v["quantile_floor"]["cov"], v["margin_adaptive"]["cov"]
            if a is not None and b is not None:
                per_ds.setdefault(name, []).append(100 * (a - b))
    gains = {n: float(np.mean(g)) for n, g in per_ds.items()}
    g = np.array(list(gains.values()))
    nz = g[g != 0]
    p = binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue if len(nz) else 1.0
    verdict = bool(g.mean() > 2.9 and p < 0.05) if len(g) else False
    res["_primary"] = {"binding_cells": binding, "per_dataset_gain_pp": gains,
                       "mean_gain_pp": float(g.mean()) if len(g) else None,
                       "wins": int((g > 0).sum()), "losses": int((g < 0).sum()),
                       "sign_p": float(p), "set_earns_its_place": verdict}
    print("\nPRIMARY (pre-registered): quantile_floor - margin_adaptive, binding cells, per dataset")
    for n_, v in gains.items():
        print(f"  {n_:15s} {v:+6.2f}pp")
    print(f"  mean {g.mean():+.2f}pp  wins {res['_primary']['wins']}  losses {res['_primary']['losses']}"
          f"  sign p = {p:.4f}\n  -> {'SET EARNS ITS PLACE' if verdict else 'set does NOT earn its place'}")
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
