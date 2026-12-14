"""E3 (protocol_r15.json): self-masking on top of mechanisms learned from real missingness.

The transplanted mechanism of scripts/run_u1_natural.py (learned slopes) gains
eta * sum_{j in m} tanh(z_j) on the logit of each incomplete pattern m, z_j the standardised
hidden value: missingness depends on the values it hides, so CCMV fails and the departure
is not identified from the data. Arms: naive, xo (rejection by the always-observed part, at
alpha), gamma (the same at alpha / exp(2 eta |m|), Prop. 2(v)), full (known full-record
ratio), est_q95 (the practitioner's estimated x_O ratio). Evaluation loop:
scripts/run_u1_natural_y.evaluate.

Usage: python3 -u research/r15/run_e3_selfmask.py --dataset hmeq
Output: research/r15/e3_selfmask_{dataset}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_nat as cn  # noqa: E402

PROTO = json.loads((Path(__file__).parent / "protocol_r15.json").read_text())["E3_self_masking"]
ETAS, ALPHAS, SLOPE, DRAWS = (0.25, 0.5, 1.0), (0.10, 0.05), 1.0, 1000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=PROTO["datasets_primary"] + PROTO["datasets_secondary"])
    ap.add_argument("--draws", type=int, default=DRAWS)
    args = ap.parse_args()
    S = cn.setup(args.dataset)
    K = len(S["pats"])
    sizes = np.array([len(p) for p in S["pats"]], float)
    out = Path(__file__).parent / f"e3_selfmask_{args.dataset}.json"
    res = {"patterns": [[S["names"][j] for j in p] for p in S["pats"]], "n_pool": len(S["X"]), "cells": {}}
    est = cn.est_acceptance(S, S["X"])
    for eta in ETAS:
        Pi, ratio_full, c = cn.learned_mechanism(S, SLOPE, eta)
        gam = np.exp(2 * eta * sizes)
        one = np.ones(K)
        acc = {"naive": None, "xo": c / c.max(0, keepdims=True), "full": ratio_full / ratio_full.max(0, keepdims=True),
               "est_q95": est}
        acc["gamma"] = acc["xo"]
        scale = {"naive": one, "xo": one, "full": one, "est_q95": one, "gamma": gam}
        for alpha in ALPHAS:
            r = cn.ny.evaluate(S["Pc"], S["pats"], Pi, acc, scale, alpha, args.draws, 11_000 + int(100 * eta) + int(1000 * alpha))
            r["gamma_m"] = gam.tolist(); r["pattern_probs"] = Pi.mean(0).round(4).tolist()
            res["cells"][f"eta{eta:g}_a{alpha:.2f}"] = r
            out.write_text(json.dumps(res, indent=1) + "\n")
            f = lambda a: f"{a}: v{100 * r[a]['violation_rate_max']:5.1f} c{100 * r[a]['coverage']:5.1f} ab{100 * r[a]['abstain_rate_mean']:3.0f}"  # noqa: E731
            print(f"{args.dataset} eta={eta:g} a={alpha:.2f} | " + " | ".join(f(a) for a in ["naive", "xo", "gamma", "full", "est_q95"])
                  + f" | marg {100 * r['marginal']['frac_patterns_truly_over_mean']:.1f}", flush=True)
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
