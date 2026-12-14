"""E5 (protocol_r15.json): regression and AIPW estimators of the pattern risk under CCMV.

Design of scripts/run_u1_natural.py (transplanted learned mechanism, pool = naturally
complete held-out records, calibration halves with replacement, patterns drawn from the
mechanism). The evaluation loop below is that script's `evaluate` with the same random
stream; the stored arms naive, true and est_q95 are recomputed and must match
results/confirmatory/u1_natural_{dataset}.json. New arms, which also use the calibration
half's records that show pattern m (x_O only):
  reg   theta = mean over pattern-m records of mu_tau(x_O); bound theta + z sd / sqrt(n_m)
  aipw  theta = mean_m mu + (1/n_m) sum_complete odds (loss - mu); bound theta + z sd(phi)/sqrt(n)
mu_tau(x_O) = Pr(wrong certificate of the paper's box at tau | x_O) under a Gaussian law of
the hidden contribution sum given the observed contributions (naturally complete training
records); odds: the practitioner's estimated ratio, unclipped. z = 1.645 (delta = 0.05).

Usage: python3 -u research/r15/run_e5_aipw.py --dataset hmeq
Output: research/r15/e5_aipw_{dataset}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_nat as cn  # noqa: E402

PROTO = json.loads((Path(__file__).parent / "protocol_r15.json").read_text())["E5_aipw"]
DELTA, Z = 0.05, float(norm.ppf(0.95))
pat = cn.pat


def outcome_model(S, pats):
    """mu[g, i, m]: Gaussian-model probability that the box at grid point g certifies a wrong label."""
    P = S["Pc"]; c = P["c_te"].astype(np.float64); n, d = c.shape
    full = P["bias"] + c.sum(1)
    mu_c, Sig = S["ctr"].mean(0), np.cov(S["ctr"].T) + 1e-8 * np.eye(d)
    K, G = len(pats), len(pat.TAUS)
    P1 = np.zeros((n, K))
    for m, p in enumerate(pats):
        if not p:
            continue
        M = np.zeros(d, bool); M[p] = True; O = ~M
        b = np.linalg.solve(Sig[np.ix_(O, O)], Sig[np.ix_(O, M)].sum(1))
        mC = mu_c[M].sum() + (c[:, O] - mu_c[O]) @ b
        sC = np.sqrt(max(Sig[np.ix_(M, M)].sum() - Sig[np.ix_(M, O)].sum(0) @ b, 1e-12))
        base = full - c[:, M].sum(1)
        P1[:, m] = norm.cdf((base + mC) / sC)
    Smat = np.zeros((K, d))
    for m, p in enumerate(pats):
        Smat[m, p] = 1.0
    mu = np.zeros((G, n, K), dtype=np.float32)
    for gi, t in enumerate(pat.TAUS):
        lo = full[:, None] - (c - P["qb"][t][None, :, 0]) @ Smat.T
        hi = full[:, None] - (c - P["qb"][t][None, :, 1]) @ Smat.T
        mu[gi] = (lo > 0) * (1 - P1) + (hi < 0) * P1
    return mu


def walk(ucb, alpha):
    fail = ucb > alpha
    return (int(fail.argmax()) if fail.any() else len(ucb)) - 1


def evaluate(S, pats, Pi, ratio_true, acc, mu, odds, alpha, draws, seed):
    P = S["Pc"]; d, n = P["d"], len(P["Xte"])
    K, G = len(pats), len(pat.TAUS)
    full = P["bias"] + P["c_te"].sum(1); ref = P["ref"]
    Sm = np.zeros((K, d))
    for m, p in enumerate(pats):
        Sm[m, p] = 1.0
    W = np.zeros((G, n, K), dtype=np.float32); Cc = np.zeros((G, n, K), dtype=np.float32)
    for gi, t in enumerate(pat.TAUS):
        lo = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 0]) @ Sm.T
        hi = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 1]) @ Sm.T
        one, zero = lo > 0, hi < 0
        Cc[gi] = one | zero
        W[gi] = (one | zero) & (one.astype(int) != ref[:, None])
    R_true = np.einsum("gnk,nk->gk", W, Pi) / Pi.sum(0)
    cov_w = Pi[:, 1:] / Pi[:, 1:].sum()
    arms = ["naive"] + list(acc) + ["reg", "aipw"]
    viol = {a: np.zeros(K) for a in arms}; abst = {a: np.zeros(K) for a in arms}
    cov = {a: [] for a in arms}; kept = {a: [] for a in arms}; marg_over = []
    rng = np.random.RandomState(seed)
    for b in range(draws):
        cal = rng.choice(n, n // 2, replace=True)
        Mcal = np.minimum((rng.random_sample(len(cal))[:, None] > np.cumsum(Pi[cal], 1)).sum(1), K - 1)
        cc = cal[Mcal == 0]
        coins = rng.random_sample((len(cc), K))
        for a in arms:
            sel = np.full(K, -1)
            for m in range(1, K):
                if a in ("reg", "aipw"):
                    im = cal[Mcal == m]; nm = len(im)
                    kept[a].append(nm)
                    if nm == 0:
                        continue
                    if a == "reg":
                        x = mu[:, im, m]
                        se = x.std(1, ddof=1) / np.sqrt(nm) if nm > 1 else np.zeros(G)
                        sel[m] = walk(x.mean(1) + Z * se, alpha)
                    else:
                        nc = len(cal)
                        th1 = mu[:, im, m].mean(1)
                        resid = odds[cc, m][None, :] * (W[:, cc, m] - mu[:, cc, m])      # (G, |cc|)
                        th = th1 + resid.sum(1) / nm
                        phi2 = ((mu[:, im, m] - th[:, None]) ** 2).sum(1) + (resid ** 2).sum(1)
                        se = (nc / nm) * np.sqrt(phi2 / nc) / np.sqrt(nc)
                        sel[m] = walk(th + Z * se, alpha)
                    continue
                rows = cc if a == "naive" else cc[coins[:, m] < acc[a][cc, m]]
                kept[a].append(len(rows))
                if len(rows) == 0:
                    continue
                sel[m] = pat.first_pass_index(W[:, rows, m].sum(1).astype(int)[:, None],
                                              pat.cp_upper_table(len(rows), DELTA), alpha)[0]
            c = 0.0
            for m in range(1, K):
                if sel[m] < 0:
                    abst[a][m] += 1; continue
                viol[a][m] += R_true[sel[m], m] > alpha
                c += float((Cc[sel[m], :, m] * cov_w[:, m - 1]).sum())
            cov[a].append(c)
        freq = np.bincount(Mcal, minlength=K)[1:].astype(float)
        if freq.sum() > 0 and len(cc) > 0:
            mm = 1 + rng.choice(K - 1, size=len(cc), p=freq / freq.sum())
            s = pat.first_pass_index(W[:, cc, mm].sum(1).astype(int)[:, None], pat.cp_upper_table(len(cc), DELTA), alpha)[0]
            if s >= 0:
                marg_over.append(float((R_true[s, 1:] > alpha).mean()))
    out = {"n_pool": n, "draws": draws}
    for a in arms:
        vr = viol[a][1:] / draws
        out[a] = {"violation_rate_per_pattern": vr.tolist(), "violation_rate_max": float(vr.max()),
                  "conditional_violation_rate_max": float((viol[a][1:] / np.maximum(draws - abst[a][1:], 1)).max()),
                  "abstain_rate_mean": float((abst[a][1:] / draws).mean()), "coverage": float(np.mean(cov[a])),
                  "records_used_mean": float(np.mean(kept[a])) if kept[a] else 0.0}
    out["marginal"] = {"frac_patterns_truly_over_mean": float(np.mean(marg_over)) if marg_over else 0.0}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=PROTO["datasets_primary"] + PROTO["datasets_secondary"])
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args()
    S = cn.setup(args.dataset)
    pats = S["pats"]
    mu = outcome_model(S, pats)
    odds = cn.est_odds(S, S["X"])
    stored = json.loads((cn.ROOT / f"results/confirmatory/u1_natural_{args.dataset}.json").read_text())
    out = Path(__file__).parent / f"e5_aipw_{args.dataset}.json"
    res = {"patterns": [[S["names"][j] for j in p] for p in pats], "n_pool": len(S["X"]), "cells": {}, "reproduction": {}}
    for slope in (1.0, 2.0):
        Pi, ratio_true, _ = cn.learned_mechanism(S, slope)
        acc = {"true": ratio_true / ratio_true.max(0, keepdims=True), "est_q95": cn.est_acceptance(S, S["X"])}
        for alpha in (0.10, 0.05):
            key = f"s{slope:.1f}_a{alpha:.2f}"
            r = evaluate(S, pats, Pi, ratio_true, acc, mu, odds, alpha, args.draws, 7_000 + int(10 * slope) + int(1000 * alpha))
            st = stored["cells"][key]
            res["reproduction"][key] = all(r[a]["violation_rate_per_pattern"] == st[a]["violation_rate_per_pattern"]
                                           and abs(r[a]["coverage"] - st[a]["coverage"]) < 1e-12 for a in ("naive", "true", "est_q95"))
            res["cells"][key] = r
            out.write_text(json.dumps(res, indent=1) + "\n")
            f = lambda a: f"{a}: v{100 * r[a]['violation_rate_max']:5.1f} c{100 * r[a]['coverage']:5.1f} ab{100 * r[a]['abstain_rate_mean']:3.0f}"  # noqa: E731
            print(f"{args.dataset} {key} repro={res['reproduction'][key]} | " + " | ".join(f(a) for a in ["naive", "true", "est_q95", "reg", "aipw"]), flush=True)
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
