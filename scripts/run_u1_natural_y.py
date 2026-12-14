"""Outcome-dependent missingness learned from real data (results/protocol_natural_y.json, exp. 1).

As scripts/run_u1_natural.py, but the multinomial logistic mechanism of the natural
pattern is fitted on [standardised always-observed features, Y]. Transplanted onto the
naturally complete held-out records (whose labels are known), it makes missingness depend
on the outcome, so CCMV fails: p(x_m | x_O, M = m) != p(x_m | x_O, complete).

Arms (all walks on complete calibration records, the test pattern applied):
  naive    every complete record (the MCAR procedure)
  xo       rejection by c_m(x_A) = pi_m / pi_0 at Y = 0, walk at alpha (Y ignored)
  gamma    the same rejection, walk at alpha / Gamma_m, Gamma_m = exp(|Delta_m|), Delta_m the
           Y coefficient of m against the complete pattern (valid: the pattern-m law over the
           kept law has density ratio at most Gamma_m)
  full     rejection by the full-record ratio pi_m(x, y) / pi_0(x, y), walk at alpha
  est_q95  estimated observed-part ratio fitted on the real training records (clipped)
  xo_G     the xo rejection walked at alpha / G for G in GAMMAS (tipping point)
  marginal one walk, patterns drawn from calibration frequencies

Usage: python3 -u scripts/run_u1_natural_y.py --dataset hmeq [--ckpt-dir models/extra]
Output: results/confirmatory/u1_natural_y_{dataset}.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_spec = importlib.util.spec_from_file_location("nat", Path(__file__).parent / "run_u1_natural.py")
nat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nat)
D, pat, dec = nat.D, nat.pat, nat.dec
PROTO = json.loads(Path("results/protocol_natural_y.json").read_text())
DELTA = PROTO["delta"]
GAMMAS = [1.25, 1.5, 2.0, 3.0]


def setup(name):
    nat_tr, nat_te, cols, names = nat.natural_patterns(name)
    info = D.DATASET_LOADERS[name](test_size=0.2, random_state=42)
    Xtr, Xte_all = info.X_train.float().numpy(), info.X_test.float().numpy()
    ytr_lab = info.y_train.numpy().astype(int).ravel()
    yte_lab = info.y_test.numpy().astype(int).ravel()
    d = Xtr.shape[1]
    obs_always = [j for j in range(d) if j not in cols]
    keys_tr = [tuple(sorted(np.array(cols)[r])) for r in nat_tr]
    uniq, cnt = np.unique(np.array([",".join(map(str, k)) for k in keys_tr]), return_counts=True)
    keep = [u for u, c in zip(uniq, cnt) if c >= 0.001 * len(keys_tr)]
    pats = [[]] + [sorted(int(x) for x in u.split(",")) for u in keep if u != ""]
    lab = {",".join(map(str, p)): i for i, p in enumerate(pats)}
    mtr = np.array([lab.get(",".join(map(str, k)), -1) for k in keys_tr])
    ok = mtr >= 0
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    feats = lambda X, y: np.column_stack([(X[:, obs_always] - mu[obs_always]) / sd[obs_always], y])  # noqa: E731
    mech = LogisticRegression(max_iter=5000).fit(feats(Xtr[ok], ytr_lab[ok]), mtr[ok])
    est = {}
    for m in range(1, len(pats)):                      # practitioner's x_O ratio, real training patterns
        obs = [j for j in range(d) if j not in pats[m]]
        sel = (mtr == m) | (mtr == 0)
        Xs = (Xtr[sel][:, obs] - mu[obs]) / sd[obs]
        clf = LogisticRegression(max_iter=5000).fit(Xs, (mtr[sel] == m).astype(int))
        est[m] = (clf, obs, np.exp(clf.decision_function(Xs)))
    complete = ~nat_te.any(1)
    return dict(pats=pats, names=names, mech=mech, est=est, feats=feats, mu=mu, sd=sd,
                complete=complete, y_pool=yte_lab[complete], n_te=len(Xte_all),
                train_freq=np.bincount(mtr[ok], minlength=len(pats)).tolist())


def mechanism(S, X, y, slope):
    """pattern probabilities, full ratio, Y-ignored ratio and Delta_m at the given slope."""
    W, b = S["mech"].coef_, S["mech"].intercept_
    F = S["feats"](X, y)
    L = b[None, :] + slope * (F @ W.T)
    Pi = np.exp(L - L.max(1, keepdims=True)); Pi /= Pi.sum(1, keepdims=True)
    L0 = b[None, :] + slope * (S["feats"](X, np.zeros(len(X))) @ W.T)
    c = np.exp(L0 - L0[:, [0]])                          # pi_m / pi_0 at Y = 0
    delta = slope * (W[:, -1] - W[0, -1])                # Y log-odds against the complete pattern
    return Pi, Pi / Pi[:, [0]], c, delta


def evaluate(P, pats, Pi, acc, scale, alpha, draws, seed):
    """run_u1_natural.evaluate with per-arm (acceptance, alpha divisor per pattern)."""
    d, n = P["d"], len(P["Xte"])
    K, G = len(pats), len(pat.TAUS)
    full = P["bias"] + P["c_te"].sum(1)
    S = np.zeros((K, d))
    for m, p in enumerate(pats):
        S[m, p] = 1.0
    W = np.zeros((G, n, K), dtype=np.float32); Cc = np.zeros((G, n, K), dtype=np.float32)
    for gi, t in enumerate(pat.TAUS):
        lo = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 0]) @ S.T
        hi = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 1]) @ S.T
        one, zero = lo > 0, hi < 0
        Cc[gi] = one | zero
        W[gi] = (one | zero) & (one.astype(int) != P["ref"][:, None])
    R_true = np.einsum("gnk,nk->gk", W, Pi) / Pi.sum(0)
    cov_w = Pi[:, 1:] / Pi[:, 1:].sum()
    arms = list(acc)
    viol = {a: np.zeros(K) for a in arms}; abst = {a: np.zeros(K) for a in arms}
    cov = {a: [] for a in arms}; kept = {a: [] for a in arms}; marg_over = []
    ubs = {}
    rng = np.random.RandomState(seed)
    for b in range(draws):
        cal = rng.choice(n, n // 2, replace=True)
        Mcal = np.minimum((rng.random_sample(len(cal))[:, None] > np.cumsum(Pi[cal], 1)).sum(1), K - 1)
        cc = cal[Mcal == 0]
        coins = rng.random_sample((len(cc), K))
        for a in arms:
            sel = np.full(K, -1)
            for m in range(1, K):
                rows = cc if acc[a] is None else cc[coins[:, m] < acc[a][cc, m]]
                kept[a].append(len(rows))
                if len(rows) == 0:
                    continue
                key = (len(rows), round(alpha / scale[a][m], 12))
                if key not in ubs:
                    ubs[key] = pat.cp_upper_table(len(rows), DELTA)
                sel[m] = pat.first_pass_index(W[:, rows, m].sum(1).astype(int)[:, None], ubs[key], key[1])[0]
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
    ap.add_argument("--dataset", required=True, choices=list(PROTO["datasets"]))
    ap.add_argument("--draws", type=int, default=PROTO["draws"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"results/confirmatory/u1_natural_y_{args.dataset}.json"
    dec.CKPT_DIR = PROTO["datasets"][args.dataset].rstrip("/")
    S = setup(args.dataset)
    P = dec.prep(args.dataset)
    cm = S["complete"]
    Pc = {k: (v[cm] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == S["n_te"] else v) for k, v in P.items()}
    X, y = Pc["Xte"], S["y_pool"]
    pats, K = S["pats"], len(S["pats"])
    res = {"_note": __doc__.strip().splitlines()[0], "patterns": [[S["names"][j] for j in p] for p in pats],
           "train_pattern_freq": S["train_freq"], "n_pool_complete": int(cm.sum()), "cells": {}}
    proto = PROTO["experiment_1_outcome_dependent_mechanism"]
    for slope in (1.0, 2.0):
        Pi, ratio_full, c, delta = mechanism(S, X, y, slope)
        gam = np.exp(np.abs(delta))
        one = np.ones(K)
        est_cols = [np.ones(len(X))]
        for m in range(1, K):
            clf, obs, odds = S["est"][m]
            est_cols.append(np.minimum(1.0, np.exp(clf.decision_function((X[:, obs] - S["mu"][obs]) / S["sd"][obs])) / np.quantile(odds, 0.95)))
        acc = {"naive": None, "xo": c / c.max(0, keepdims=True), "full": ratio_full / ratio_full.max(0, keepdims=True),
               "est_q95": np.stack(est_cols, 1)}
        acc["gamma"] = acc["xo"]
        scale = {"naive": one, "xo": one, "full": one, "est_q95": one, "gamma": gam}
        for G in GAMMAS:
            acc[f"xo_G{G:g}"] = acc["xo"]; scale[f"xo_G{G:g}"] = G * one
        for alpha in PROTO["alphas"]:
            r = evaluate(Pc, pats, Pi, acc, scale, alpha, args.draws, 9_000 + int(10 * slope) + int(1000 * alpha))
            r["pattern_probs"] = Pi.mean(0).round(4).tolist()
            r["delta_y"] = delta.tolist(); r["gamma_m"] = gam.tolist()
            lim = 0.0707
            tip = [1.0] + GAMMAS
            ok = [g for g in tip if r["xo" if g == 1.0 else f"xo_G{g:g}"]["violation_rate_max"] <= lim]
            r["tipping_gamma"] = ok[0] if ok else None
            res["cells"][f"s{slope:.1f}_a{alpha:.2f}"] = r
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
            f = lambda a: f"{a}: v{100 * r[a]['violation_rate_max']:5.1f} c{100 * r[a]['coverage']:5.1f}"  # noqa: E731
            print(f"{args.dataset} slope={slope:.1f} a={alpha:.2f} | " + " | ".join(f(a) for a in ["naive", "xo", "gamma", "full", "est_q95"])
                  + f" | marg {100 * r['marginal']['frac_patterns_truly_over_mean']:.1f} | Gamma max {gam[1:].max():.2f} tip {r['tipping_gamma']}", flush=True)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
