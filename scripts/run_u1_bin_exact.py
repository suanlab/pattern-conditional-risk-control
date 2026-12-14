"""Exact instance of Prop. ccmv(iii): a mechanism whose ratio is constant on known cells.

Exploratory; added after an external audit found that the MAR experiment's binned arm
(run_u1_mar_v2.fit_binned) is not an instance of (iii): its score and bins were fitted
on the same sample as the bin counts, and the true ratio varies within its bins.

Here missingness depends on the two always-observed drivers only through their
training tertiles (a 3 x 3 grid of cells), so CCMV holds and the ratio w_m is exactly
constant on each cell. Cells are fixed from the training split (design). The declared
population P* is the held-out pool; in every redraw the nuisance is refitted from its
own i.i.d. sample of P* (drawn with replacement, independent of the calibration
sample): masks are drawn, cell frequencies of pattern-m and complete records give
one-sided Clopper-Pearson bounds (Bonferroni over 3 x 9 bounds at delta_w), and
omega_bar_c = upper(p_m(c)) / lower(p_0(c)), c_hat = sum_c upper(p_0(c)) omega_bar_c.
A possible cell with lower(p_0(c)) = 0 makes omega_bar infinite and the pattern
abstains; only cells outside the population's support are treated as impossible.
(Revised after a second audit: the first version drew the nuisance counts from the
training split rather than from P*.) The
calibration half is drawn with replacement from the held-out pool (the population),
records are kept with probability omega_bar_c / max omega_bar, and the walk runs at
level alpha / c_hat and confidence 1 - (delta - delta_w). We record separately how
often the envelope holds (omega_bar >= omega on every cell and c_hat >= E_0[omega_bar])
and how often the true pattern risk at the selection exceeds alpha.

Usage: python3 -u scripts/run_u1_bin_exact.py [--draws 1000]
Output: results/confirmatory/u1_bin_exact.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DATASET_LOADERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("mar", Path(__file__).parent / "run_u1_mar.py")
mar = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mar)
pat, dec = mar.pat, mar.dec
SIGNS, BASE = mar.SIGNS, mar.BASE
DELTA, DELTA_W = 0.05, 0.025
NC = 9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--datasets", nargs="+", default=["phoneme", "spambase", "adult"])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default="results/confirmatory/u1_bin_exact.json")
    args = ap.parse_args()
    res = {"_note": __doc__.strip().splitlines()[0], "delta": DELTA, "delta_w": DELTA_W, "datasets": {}}
    for name in args.datasets:
        P = dec.prep(name)
        Xtr = DATASET_LOADERS[name](test_size=0.2, random_state=42).X_train.float().numpy()
        drivers, pats, _, _ = mar.mechanism(P, P["med"], P["scale"])
        K = len(pats)
        # driver levels from training tertiles, keeping only cuts that leave at least 5%
        # of training records on each side (drivers with many ties, e.g. mostly zero,
        # otherwise produce empty levels); level = number of kept cuts the value exceeds
        cuts = []
        for j in drivers:
            kept = []
            for c in np.unique(np.quantile(Xtr[:, j], [1 / 3, 2 / 3])):
                above = (Xtr[:, j] > c).mean()
                if 0.05 <= above <= 0.95:
                    kept.append(c)
            cuts.append(np.array(kept))

        def cell(X):
            qa = (X[:, [drivers[0]]] > cuts[0][None, :]).sum(1)
            qb = (X[:, [drivers[1]]] > cuts[1][None, :]).sum(1)
            za = qa - len(cuts[0]) / 2.0
            zb = qb - len(cuts[1]) / 2.0
            return 3 * qa + qb, za, zb

        for gamma in args.gammas:
            def probs(X):
                c, za, zb = cell(X)
                L = np.stack([np.log(BASE[m]) + gamma * (s * za + t * zb) for m, (s, t) in enumerate(SIGNS)], 1)
                L -= L.max(1, keepdims=True); E = np.exp(L)
                return E / E.sum(1, keepdims=True), c
            r = run(P, pats, probs, Xtr, args.alpha, args.draws, 31_000 + int(10 * gamma))
            res["datasets"].setdefault(name, {})[f"g{gamma:.1f}_a{args.alpha:.2f}"] = r
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
            print(f"{name:10s} g={gamma:.1f} | envelope holds {100 * r['envelope_rate']:.1f}% | "
                  f"bin: viol {100 * r['bin']['violation_rate_max']:.1f}% cert {100 * r['bin']['coverage']:.1f} abst {r['bin']['abstain_rate_mean']:.2f} | "
                  f"true: viol {100 * r['true']['violation_rate_max']:.1f}% cert {100 * r['true']['coverage']:.1f} | "
                  f"MCAR: viol {100 * r['naive']['violation_rate_max']:.1f}% cert {100 * r['naive']['coverage']:.1f}", flush=True)
    print(f"saved -> {args.out}")
    return 0


def run(P, pats, probs, Xtr, alpha, draws, seed):
    d, n = P["d"], len(P["Xte"])
    K, G = len(pats), len(pat.TAUS)
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    S = np.zeros((K, d))
    for m, p in enumerate(pats):
        S[m, p] = 1.0
    W = np.zeros((G, n, K), dtype=np.float32); Cc = np.zeros((G, n, K), dtype=np.float32)
    for gi, t in enumerate(pat.TAUS):
        lo = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 0]) @ S.T
        hi = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 1]) @ S.T
        one, zero = lo > 0, hi < 0
        Cc[gi] = one | zero
        W[gi] = (one | zero) & (one.astype(int) != ref[:, None])
    Pi, cte = probs(P["Xte"])
    R_true = np.einsum("gnk,nk->gk", W, Pi) / Pi.sum(0)
    cov_w = Pi[:, 1:] / Pi[:, 1:].sum()
    # exact per-cell ratio in the population: omega_c = p_m(c) / p_0(c)
    pm = np.stack([np.bincount(cte, weights=Pi[:, m], minlength=NC) for m in range(K)], 1)
    pm = pm / pm.sum(0, keepdims=True)
    omega = np.where(pm[:, [0]] > 0, pm / np.maximum(pm[:, [0]], 1e-300), np.inf)   # (NC, K)
    ratio_true = omega[cte]                                          # per pool record
    eps = DELTA_W / (3 * NC)
    arms = ["naive", "true", "bin"]
    viol = {a: np.zeros(K) for a in arms}; abst = {a: np.zeros(K) for a in arms}
    cov = {a: [] for a in arms}; env_ok = 0
    rng = np.random.RandomState(seed)
    support = pm[:, 0] > 0                  # structural support of the declared population
    for b in range(draws):
        # nuisance, refitted in every redraw from its OWN i.i.d. sample of the declared
        # population P* (the held-out pool, drawn with replacement), independent of the
        # calibration sample below: masks, cell counts, Clopper-Pearson bounds
        rat = rng.choice(n, n, replace=True)
        Mr = np.minimum((rng.random_sample(n)[:, None] > np.cumsum(Pi[rat], 1)).sum(1), K - 1)
        cr = cte[rat]
        n0 = int((Mr == 0).sum()); k0 = np.bincount(cr[Mr == 0], minlength=NC)
        up0 = np.array([1.0 if k >= n0 else beta_dist.ppf(1 - eps, k + 1, n0 - k) for k in k0])
        lo0 = np.array([0.0 if k == 0 else beta_dist.ppf(eps, k, n0 - k + 1) for k in k0])
        om_bar, c_hat = np.full((NC, K), np.inf), np.full(K, np.inf)
        om_bar[:, 0] = 1.0
        ok_all = True
        for m in range(1, K):
            nm = int((Mr == m).sum()); km = np.bincount(cr[Mr == m], minlength=NC)
            upm = np.array([1.0 if k >= nm else beta_dist.ppf(1 - eps, k + 1, nm - k) for k in km])
            with np.errstate(divide="ignore"):
                om_bar[:, m] = np.where(lo0 > 0, upm / np.where(lo0 > 0, lo0, 1.0), np.inf)
            # cells outside the population's support carry no mass; a possible cell that
            # the nuisance sample happens to miss keeps an infinite bound (the pattern abstains)
            om_bar[~support, m] = 0.0
            c_hat[m] = float((up0[support] * om_bar[support, m]).sum()) if np.isfinite(om_bar[support, m]).all() else np.inf
            p0 = pm[:, 0]
            holds = np.all(om_bar[support, m] >= omega[support, m] - 1e-12) and \
                c_hat[m] >= float((p0[support] * om_bar[support, m]).sum()) - 1e-12
            ok_all &= bool(holds)
        env_ok += int(ok_all)
        cal = rng.choice(n, n // 2, replace=True)
        Mcal = np.minimum((rng.random_sample(len(cal))[:, None] > np.cumsum(Pi[cal], 1)).sum(1), K - 1)
        cc = cal[Mcal == 0]
        coins = rng.random_sample((len(cc), K))
        for a in arms:
            sel = np.full(K, -1)
            for m in range(1, K):
                if a == "naive":
                    rows, lvl, dl = cc, alpha, DELTA
                elif a == "true":
                    rows, lvl, dl = cc[coins[:, m] < (ratio_true[cc, m] / omega[:, m][np.isfinite(omega[:, m])].max())], alpha, DELTA
                else:
                    if not np.isfinite(c_hat[m]):
                        continue                                  # an unbounded cell: abstain
                    acc = om_bar[cte[cc], m] / om_bar[:, m].max()
                    rows, lvl, dl = cc[coins[:, m] < acc], alpha / c_hat[m], DELTA - DELTA_W
                if len(rows) == 0:
                    continue
                sel[m] = pat.first_pass_index(W[:, rows, m].sum(1).astype(int)[:, None],
                                              pat.cp_upper_table(len(rows), dl), lvl)[0]
            c = 0.0
            for m in range(1, K):
                if sel[m] < 0:
                    abst[a][m] += 1; continue
                viol[a][m] += R_true[sel[m], m] > alpha
                c += float((Cc[sel[m], :, m] * cov_w[:, m - 1]).sum())
            cov[a].append(c)
    out = {"n_pool": n, "draws": draws, "envelope_rate": env_ok / draws, "cells": NC}
    for a in arms:
        vr = viol[a][1:] / draws
        out[a] = {"violation_rate_per_pattern": vr.tolist(), "violation_rate_max": float(vr.max()),
                  "abstain_rate_mean": float((abst[a][1:] / draws).mean()), "coverage": float(np.mean(cov[a]))}
    return out


if __name__ == "__main__":
    sys.exit(main())
