"""E5 diagnosis (EXPLORATORY, added after E5's A1 failed; not part of protocol_r15.json).

Separates the two possible causes of the AIPW arm's violations on hmeq/sick:
  aipw_true  AIPW with the TRUE odds of the transplanted mechanism (Pi_m / Pi_0) in place
             of the practitioner's estimated odds; outcome model unchanged (Gaussian)
  bias       per pattern and grid point, the outcome model's population bias
             sum_i Pi_im mu_i / sum_i Pi_im - R_true (at the slope-1.0 mechanism)
If aipw_true stays within budget, the failure is nuisance misspecification (odds); if not,
the normal bound with a biased outcome model at these sizes is the cause.

Usage: python3 -u research/r15/run_e5b_diag.py --dataset hmeq
Output: research/r15/e5b_diag_{dataset}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_nat as cn  # noqa: E402
import run_e5_aipw as e5  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args()
    S = cn.setup(args.dataset)
    pats = S["pats"]
    mu = e5.outcome_model(S, pats)
    out = Path(__file__).parent / f"e5b_diag_{args.dataset}.json"
    res = {"_note": __doc__.strip().splitlines()[0], "patterns": [[S["names"][j] for j in p] for p in pats], "cells": {}}
    for slope in (1.0, 2.0):
        Pi, ratio_true, _ = cn.learned_mechanism(S, slope)
        acc = {"true": ratio_true / ratio_true.max(0, keepdims=True)}
        for alpha in (0.10, 0.05):
            key = f"s{slope:.1f}_a{alpha:.2f}"
            r = e5.evaluate(S, pats, Pi, ratio_true, acc, mu, ratio_true, alpha, args.draws, 7_000 + int(10 * slope) + int(1000 * alpha))
            res["cells"][key] = {"aipw_true": r["aipw"], "reg": r["reg"], "true": r["true"]}
            print(f"{args.dataset} {key} | aipw_true v{100 * r['aipw']['violation_rate_max']:5.1f} c{100 * r['aipw']['coverage']:5.1f}"
                  f" | reg v{100 * r['reg']['violation_rate_max']:5.1f}", flush=True)
        if slope == 1.0:
            P = S["Pc"]; d = P["d"]; n = len(P["Xte"]); K = len(pats)
            full = P["bias"] + P["c_te"].sum(1); Sm = np.zeros((K, d))
            for m, p in enumerate(pats):
                Sm[m, p] = 1.0
            bias = np.zeros((len(cn.pat.TAUS), K)); Rt = np.zeros_like(bias)
            for gi, t in enumerate(cn.pat.TAUS):
                lo = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 0]) @ Sm.T
                hi = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 1]) @ Sm.T
                W = ((lo > 0) | (hi < 0)) & ((lo > 0).astype(int) != P["ref"][:, None])
                Rt[gi] = (W * Pi).sum(0) / Pi.sum(0)
                bias[gi] = (mu[gi] * Pi).sum(0) / Pi.sum(0) - Rt[gi]
            res["outcome_model_bias"] = {"max_abs_per_pattern": np.abs(bias[:, 1:]).max(0).tolist(),
                                         "min_per_pattern": bias[:, 1:].min(0).tolist(),
                                         "share_patterns_underestimating_by_1pt": float((bias[:, 1:].min(0) < -0.01).mean())}
        out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
