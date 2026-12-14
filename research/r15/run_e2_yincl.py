"""E2 (protocol_r15.json): estimated ratios that include the label Y, outcome-dependent design.

scripts/run_u1_natural_y.py unchanged (setup, mechanism, evaluate, seeds); its arms are
recomputed and must match results/confirmatory/u1_natural_y_{dataset}.json. New arms,
fitted on the real training records with their natural patterns, rejection with
probability min(1, odds / training 95th percentile), labelled calibration records:
  est_y   logistic of 'pattern m vs complete' on the standardised features m observes and Y
  est_ay  the same on the standardised always-observed features and Y

Usage: python3 -u research/r15/run_e2_yincl.py --dataset hmeq
Output: research/r15/e2_yincl_{dataset}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_nat as cn  # noqa: E402

ny, nat, D = cn.ny, cn.nat, cn.D
PROTO = json.loads((Path(__file__).parent / "protocol_r15.json").read_text())["E2_y_inclusive_ratio"]


def y_fits(name, S):
    """est_y and est_ay classifiers, fitted as ny.setup fits est but with Y appended."""
    nat_tr, _, cols, _ = nat.natural_patterns(name)
    info = D.DATASET_LOADERS[name](test_size=0.2, random_state=42)
    Xtr = info.X_train.float().numpy(); ytr_lab = info.y_train.numpy().astype(int).ravel()
    d = Xtr.shape[1]
    obs_always = [j for j in range(d) if j not in cols]
    keys_tr = [tuple(sorted(np.array(cols)[r])) for r in nat_tr]
    lab = {",".join(map(str, p)): i for i, p in enumerate(S["pats"])}
    mtr = np.array([lab.get(",".join(map(str, k)), -1) for k in keys_tr])
    mu, sd = S["mu"], S["sd"]
    fits = {"est_y": {}, "est_ay": {}}
    for m in range(1, len(S["pats"])):
        sel = (mtr == m) | (mtr == 0)
        for arm, feats in (("est_y", [j for j in range(d) if j not in S["pats"][m]]), ("est_ay", obs_always)):
            F = np.column_stack([(Xtr[sel][:, feats] - mu[feats]) / sd[feats], ytr_lab[sel]])
            clf = LogisticRegression(max_iter=5000).fit(F, (mtr[sel] == m).astype(int))
            fits[arm][m] = (clf, feats, np.exp(clf.decision_function(F)))
    return fits


def acceptance(fits, S, X, y):
    cols = [np.ones(len(X))]
    for m in range(1, len(S["pats"])):
        clf, feats, odds = fits[m]
        F = np.column_stack([(X[:, feats] - S["mu"][feats]) / S["sd"][feats], y])
        cols.append(np.minimum(1.0, np.exp(clf.decision_function(F)) / np.quantile(odds, 0.95)))
    return np.stack(cols, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=PROTO["datasets"])
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args()
    ny.dec.CKPT_DIR = ny.PROTO["datasets"][args.dataset].rstrip("/")
    S = ny.setup(args.dataset)
    P = ny.dec.prep(args.dataset)
    cm = S["complete"]
    Pc = {k: (v[cm] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == S["n_te"] else v) for k, v in P.items()}
    X, y = Pc["Xte"], S["y_pool"]
    pats, K = S["pats"], len(S["pats"])
    fits = y_fits(args.dataset, S)
    stored = json.loads((cn.ROOT / f"results/confirmatory/u1_natural_y_{args.dataset}.json").read_text())
    out = Path(__file__).parent / f"e2_yincl_{args.dataset}.json"
    res = {"patterns": [[S["names"][j] for j in p] for p in pats], "n_pool": int(cm.sum()), "cells": {}, "reproduction": {}}
    for slope in (1.0, 2.0):
        Pi, ratio_full, c, delta = ny.mechanism(S, X, y, slope)
        gam = np.exp(np.abs(delta)); one = np.ones(K)
        est_cols = [np.ones(len(X))]
        for m in range(1, K):
            clf, obs, odds = S["est"][m]
            est_cols.append(np.minimum(1.0, np.exp(clf.decision_function((X[:, obs] - S["mu"][obs]) / S["sd"][obs])) / np.quantile(odds, 0.95)))
        acc = {"naive": None, "xo": c / c.max(0, keepdims=True), "full": ratio_full / ratio_full.max(0, keepdims=True),
               "est_q95": np.stack(est_cols, 1), "est_y": acceptance(fits["est_y"], S, X, y),
               "est_ay": acceptance(fits["est_ay"], S, X, y)}
        acc["gamma"] = acc["xo"]
        scale = {a: one for a in acc}; scale["gamma"] = gam
        for alpha in ny.PROTO["alphas"]:
            key = f"s{slope:.1f}_a{alpha:.2f}"
            r = ny.evaluate(Pc, pats, Pi, acc, scale, alpha, args.draws, 9_000 + int(10 * slope) + int(1000 * alpha))
            st = stored["cells"][key]
            res["reproduction"][key] = all(r[a]["violation_rate_per_pattern"] == st[a]["violation_rate_per_pattern"]
                                           and abs(r[a]["coverage"] - st[a]["coverage"]) < 1e-12
                                           for a in ("naive", "xo", "gamma", "full", "est_q95"))
            res["cells"][key] = r
            out.write_text(json.dumps(res, indent=1) + "\n")
            f = lambda a: f"{a}: v{100 * r[a]['violation_rate_max']:5.1f} c{100 * r[a]['coverage']:5.1f} ab{100 * r[a]['abstain_rate_mean']:3.0f}"  # noqa: E731
            print(f"{args.dataset} {key} repro={res['reproduction'][key]} | " + " | ".join(f(a) for a in ["naive", "xo", "full", "est_q95", "est_y", "est_ay"]), flush=True)
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
