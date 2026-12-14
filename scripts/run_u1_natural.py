"""Semi-synthetic check with a missingness mechanism learned from real incomplete data.

Exploratory; added after review. adult has natural missing values in workclass,
occupation and native-country (the loader encodes them as a category "missing").
We (1) read each record's natural missingness pattern, reproducing the loader's split;
(2) learn the mechanism P(M = m | always-observed features) from the TRAINING records
by multinomial logistic regression over the patterns that occur in at least 0.1% of
them; (3) take the held-out records that are naturally complete as the population,
so every pattern's risk is known; and (4) transplant the learned mechanism onto them.
The mechanism depends only on always-observed features, so CCMV holds; its shape and
strength are those of the real data. A second cell doubles the learned slopes.

The estimated-ratio arm is what a practitioner would fit: for each pattern, logistic
regression of "pattern m vs complete" on the features pattern m observes, fitted on
the REAL training records with their natural patterns.

diabetes130 (models/extra): natural missingness of the A1C test (not performed for 83%
of encounters), medical specialty and payer code.

sick (models/extra; added in the second review round): thyroid lab tests (TSH, T3, TT4, T4U,
FTI) missing where they were not ordered, and sex.

support2, hmeq, bank_nat, heloc_nat (models/extra; pre-registered in results/protocol_natural.json
before any model was trained): see src/data.py for each frame.

Usage: python3 -u scripts/run_u1_natural.py [--dataset adult|diabetes130|sick|support2|...] [--ckpt-dir DIR]
Output: results/confirmatory/u1_natural_{dataset}.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data as D  # noqa: E402

_spec = importlib.util.spec_from_file_location("v2", Path(__file__).parent / "run_u1_mar_v2.py")
v2 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(v2)
pat, dec = v2.pat, v2.dec
DELTA = 0.05
CONFIG = {
    # data_id, target column, positive-label substring, {missable column: missing marker}
    "adult": (1590, "class", ">50K", {"workclass": None, "occupation": None, "native-country": None}),
    "diabetes130": (4541, "readmitted", "<30", {"A1Cresult": "None", "medical_specialty": "?",
                                                "payer_code": "?"}),
    # thyroid data: lab tests missing where they were not ordered (see src/data._sick_frame)
    "sick": (38, "Class", "sick", {"TSH": None, "T3": None, "TT4": None, "T4U": None, "FTI": None, "sex": None}),
    # pre-registered natural-missingness datasets (results/protocol_natural.json)
    "support2": (46860, "hospdead", None, {c: None for c in D.SUPPORT2_MISSABLE}),
    "hmeq": (46483, "bad", None, {c: None for c in D.HMEQ_MISSABLE}),
    "bank_nat": (1461, "Class", None, {c: None for c in D.BANK_MISSABLE}),
    "heloc_nat": (None, "RiskPerformance", None, None),          # missable: every column with a gap
}
FRAMES = {"sick": D._sick_frame, "support2": D._support2_frame, "hmeq": D._hmeq_frame,
          "bank_nat": D._bank_nat_frame, "heloc_nat": D._heloc_nat_frame}


def natural_patterns(name):
    return natural_patterns_full(name)[:4]


def natural_patterns_full(name):
    """natural_patterns plus, for train and test, the records missing an unmodelled value."""
    data_id, target, pos, miss = CONFIG[name]
    if name in FRAMES:                                         # the loader's own frame
        X, y = FRAMES[name]()
        if miss is None:
            miss = {c: None for c in X.columns if X[c].isna().any()}
    else:
        df = fetch_openml(data_id=data_id, as_frame=True, parser="auto").frame
        X = df.drop(columns=[target])
        y = df[target].astype(str).str.replace(".", "", regex=False).str.contains(pos, regex=False).astype(int).values
    nat = np.stack([X[c].isna().values if mk is None else (X[c].astype(str).values == mk) | X[c].isna().values
                    for c, mk in miss.items()], 1)             # natural missingness, before encoding
    other = X[[c for c in X.columns if c not in miss]].isna().any(axis=1).values
    nat[other, :] = True        # a record missing an unmodelled value is neither complete nor a modelled pattern
    dfc, num, cat = D._prepare_mixed_dataframe(X)
    idx = np.arange(len(dfc))
    itr, ite = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    names = num + cat
    return nat[itr], nat[ite], [names.index(c) for c in miss], names, other[itr], other[ite]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--slopes", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--dataset", default="adult", choices=list(CONFIG))
    ap.add_argument("--ckpt-dir", default="models")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"results/confirmatory/u1_natural_{args.dataset}.json"
    dec.CKPT_DIR = args.ckpt_dir
    nat_tr, nat_te, cols, names = natural_patterns(args.dataset)
    info = D.DATASET_LOADERS[args.dataset](test_size=0.2, random_state=42)
    Xtr, Xte_all = info.X_train.float().numpy(), info.X_test.float().numpy()
    d = Xtr.shape[1]
    obs_always = [j for j in range(d) if j not in cols]
    # patterns present in >= 0.1% of training records
    keys_tr = [tuple(sorted(np.array(cols)[r])) for r in nat_tr]   # sorted, as the pattern labels below
    uniq, cnt = np.unique(np.array([",".join(map(str, k)) for k in keys_tr]), return_counts=True)
    keep = [u for u, c in zip(uniq, cnt) if c >= 0.001 * len(keys_tr)]
    pats = [[]] + [sorted(int(x) for x in u.split(",")) for u in keep if u != ""]
    lab = {",".join(map(str, p)): i for i, p in enumerate(pats)}
    ytr = np.array([lab.get(",".join(map(str, k)), -1) for k in keys_tr])
    ok = ytr >= 0
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = lambda X: (X[:, obs_always] - mu[obs_always]) / sd[obs_always]
    mech = LogisticRegression(max_iter=5000).fit(Z(Xtr[ok]), ytr[ok])
    # estimated ratio, fitted on the real training records and their natural patterns
    est = {}
    for m in range(1, len(pats)):
        obs = [j for j in range(d) if j not in pats[m]]
        sel = (ytr == m) | (ytr == 0)
        Xs = (Xtr[sel][:, obs] - mu[obs]) / sd[obs]
        clf = LogisticRegression(max_iter=5000).fit(Xs, (ytr[sel] == m).astype(int))
        odds = np.exp(clf.decision_function(Xs))
        est[m] = (clf, obs, odds)
    P = dec.prep(args.dataset)
    complete = ~nat_te.any(1)                                  # naturally complete held-out records
    res = {"_note": __doc__.strip().splitlines()[0], "patterns": [[names[j] for j in p] for p in pats],
           "train_pattern_freq": np.bincount(ytr[ok], minlength=len(pats)).tolist(),
           "n_pool_complete": int(complete.sum()), "cells": {}}
    Pc = {k: (v[complete] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(Xte_all) else v)
          for k, v in P.items()}
    X = Pc["Xte"]
    for slope in args.slopes:
        # scale only the feature-dependent part of the logits; keep the intercepts
        L = mech.intercept_[None, :] + slope * (Z(X) @ mech.coef_.T)
        Pi = np.exp(L - L.max(1, keepdims=True)); Pi /= Pi.sum(1, keepdims=True)
        ratio_true = Pi / Pi[:, [0]]
        acc = {"true": ratio_true / ratio_true.max(0, keepdims=True)}
        for qname, q in (("est_max", None), ("est_q95", 0.95)):
            cols_ = [np.ones(len(X))]
            for m in range(1, len(pats)):
                clf, obs, odds = est[m]
                B = odds.max() if q is None else np.quantile(odds, q)
                cols_.append(np.minimum(1.0, np.exp(clf.decision_function((X[:, obs] - mu[obs]) / sd[obs])) / B))
            acc[qname] = np.stack(cols_, 1)
        for alpha in args.alphas:
            r = evaluate(Pc, pats, Pi, ratio_true, acc, alpha, args.draws, 7_000 + int(10 * slope) + int(1000 * alpha))
            r["pattern_probs"] = Pi.mean(0).round(4).tolist()
            res["cells"][f"s{slope:.1f}_a{alpha:.2f}"] = r
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
            f = lambda a: f"{a}: v{100 * r[a]['violation_rate_max']:4.1f} c{100 * r[a]['coverage']:5.1f}"
            print(f"slope={slope:.1f} a={alpha:.2f} | " + " | ".join(f(a) for a in ["naive", "true", "est_max", "est_q95", "web", "wcrc"])
                  + f" | marg over {100 * r['marginal']['frac_patterns_truly_over_mean']:.1f}", flush=True)
    print(f"saved -> {args.out}")
    return 0


def evaluate(P, pats, Pi, ratio_true, acc, alpha, draws, seed):
    """The corrected MAR design (run_u1_mar_v2.run) with a given mechanism."""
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
    R_true = np.einsum("gnk,nk->gk", W, Pi) / Pi.sum(0)
    cov_w = Pi[:, 1:] / Pi[:, 1:].sum()
    p0 = Pi[:, 0] / Pi[:, 0].sum()
    w_norm = ratio_true / (p0[:, None] * ratio_true).sum(0, keepdims=True)
    lg = np.log(2.0 / DELTA)
    tv = {}
    for a, A in acc.items():
        q = Pi[:, [0]] * A; q = q / q.sum(0, keepdims=True)
        tv[a] = (0.5 * np.abs(q - Pi / Pi.sum(0, keepdims=True)).sum(0))[1:].tolist()
    arms = ["naive"] + list(acc) + ["wcrc", "web"]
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
                if a in ("wcrc", "web"):
                    if len(cc) < 2:
                        continue
                    if a == "wcrc":
                        w = ratio_true[cc, m]; Bm = ratio_true[:, m].max()
                        ok = ((W[:, cc, m] * w[None, :]).sum(1) + Bm) / (w.sum() + Bm) <= alpha
                    else:
                        w = w_norm[cc, m]; Bw = w_norm[:, m].max(); nn = len(cc)
                        Zm = W[:, cc, m] * w[None, :]
                        ok = Zm.mean(1) + np.sqrt(2 * Zm.var(1, ddof=1) * lg / nn) + 7 * Bw * lg / (3 * (nn - 1)) <= alpha
                    fails = np.where(~ok)[0]
                    sel[m] = (fails[0] if len(fails) else G) - 1
                    kept[a].append(len(cc)); continue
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
        if a in tv:
            out[a]["tv_max"] = float(max(tv[a]))
    out["marginal"] = {"frac_patterns_truly_over_mean": float(np.mean(marg_over)) if marg_over else 0.0}
    return out


if __name__ == "__main__":
    sys.exit(main())
