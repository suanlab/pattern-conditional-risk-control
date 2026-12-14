"""Correctness target calibrated on records that show the pattern (protocol_natural_y.json, exp. 2).

With labels, the loss 1{C != abstain, C != Y} needs only x_O and Y, so it can be calibrated
per pattern on the records that naturally show the pattern, under any mechanism. The
population of pattern m is the held-out records that naturally show m (real x_O, real
labels; patterns with >= 60 such records); the complete population is the naturally
complete held-out records. Calibration sets of half of each pool are redrawn i.i.d.;
truth is computed on the pattern-m pool.

Arms:
  corr_pattern    correctness loss on pattern-m draws (valid under any mechanism)
  corr_complete   correctness loss on complete draws with m applied (needs MCAR or CCMV)
  agree_complete  agreement loss on complete draws with m applied (the paper's MCAR procedure)
Agreement risk cannot be computed on the pattern-m records (y-hat needs the hidden values).

Usage: python3 -u scripts/run_u1_natural_corr.py --dataset hmeq
Output: results/confirmatory/u1_natural_corr_{dataset}.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_spec = importlib.util.spec_from_file_location("nat", Path(__file__).parent / "run_u1_natural.py")
nat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nat)
D, pat, dec = nat.D, nat.pat, nat.dec
PROTO = json.loads(Path("results/protocol_natural_y.json").read_text())
DELTA = PROTO["delta"]
MIN_POOL = 60


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(PROTO["datasets"]))
    ap.add_argument("--draws", type=int, default=PROTO["draws"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"results/confirmatory/u1_natural_corr_{args.dataset}.json"
    dec.CKPT_DIR = PROTO["datasets"][args.dataset].rstrip("/")
    _, nat_te, cols, names, _, other_te = nat.natural_patterns_full(args.dataset)
    info = D.DATASET_LOADERS[args.dataset](test_size=0.2, random_state=42)
    y = info.y_test.numpy().astype(int).ravel()
    P = dec.prep(args.dataset)
    d, n = P["d"], len(y)
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    clean = ~other_te                                     # records whose gaps are all modelled
    keys = np.array([",".join(map(str, sorted(np.array(cols)[r]))) for r in nat_te])
    comp = np.where(clean & ~nat_te.any(1))[0]
    uniq, cnt = np.unique(keys[clean & nat_te.any(1)], return_counts=True)
    pats = [(u, c) for u, c in zip(uniq, cnt) if c >= MIN_POOL]
    G = len(pat.TAUS)
    res = {"_note": __doc__.strip().splitlines()[0], "n_complete": int(len(comp)), "min_pool": MIN_POOL,
           "patterns_all": {",".join(names[int(j)] for j in u.split(",")): int(c) for u, c in zip(uniq, cnt)}, "cells": {}}

    def losses(rows, mvec, target):
        """(G, len(rows)) loss and certified indicator under pattern mvec."""
        Lo = np.zeros((G, len(rows)), dtype=np.float32); Ce = np.zeros((G, len(rows)), dtype=np.float32)
        for gi, t in enumerate(pat.TAUS):
            lo = full[rows] - ((P["c_te"][rows] - P["qb"][t][None, :, 0]) * mvec).sum(1)
            hi = full[rows] - ((P["c_te"][rows] - P["qb"][t][None, :, 1]) * mvec).sum(1)
            one, zero = lo > 0, hi < 0
            Ce[gi] = one | zero
            Lo[gi] = (one | zero) & (one.astype(int) != target[rows])
        return Lo, Ce

    for alpha in PROTO["alphas"]:
        cell = {}
        rng = np.random.RandomState(11_000 + int(1000 * alpha))
        for u, c in pats:
            mvec = np.zeros(d); mvec[[int(j) for j in u.split(",")]] = 1.0
            prow = np.where(clean & (keys == u))[0]
            Lp, Cp = losses(prow, mvec, y)                 # correctness on pattern-m records (truth and arm)
            Lcc, _ = losses(comp, mvec, y)                 # correctness on complete records, m applied
            Lca, _ = losses(comp, mvec, ref)               # agreement on complete records, m applied
            risk, covp = Lp.mean(1), Cp.mean(1)            # (G,) true correctness risk, certified, pattern pool
            np_, nc = len(prow), len(comp)
            Zp = np.stack([np.bincount(rng.choice(np_, np_ // 2, replace=True), minlength=np_) for _ in range(args.draws)]).astype(np.float32)
            Zc = np.stack([np.bincount(rng.choice(nc, nc // 2, replace=True), minlength=nc) for _ in range(args.draws)]).astype(np.float32)
            out = {"n_pool": int(np_), "pattern": [names[int(j)] for j in u.split(",")],
                   "label_rate_pool": float(y[prow].mean())}
            for arm, Z, Lx, ncal in (("corr_pattern", Zp, Lp, np_ // 2), ("corr_complete", Zc, Lcc, nc // 2),
                                     ("agree_complete", Zc, Lca, nc // 2)):
                E = np.rint(Z @ Lx.T).astype(int)          # (B, G)
                sel = pat.first_pass_index(E.T, pat.cp_upper_table(ncal, DELTA), alpha)
                r_ = np.where(sel >= 0, risk[np.maximum(sel, 0)], 0.0)
                c_ = np.where(sel >= 0, covp[np.maximum(sel, 0)], 0.0)
                out[arm] = {"violation_rate": float((r_ > alpha).mean()), "certified": float(c_.mean()),
                            "risk_mean": float(r_.mean()), "abstain_rate": float((sel < 0).mean()), "n_cal": int(ncal)}
            cell[",".join(out["pattern"])] = out
            print(f"{args.dataset} a={alpha:.2f} {','.join(out['pattern'])[:40]:40s} n={np_:5d} | "
                  + " | ".join(f"{a}: v{100 * out[a]['violation_rate']:5.1f} c{100 * out[a]['certified']:5.1f} r{100 * out[a]['risk_mean']:5.1f}"
                               for a in ("corr_pattern", "corr_complete", "agree_complete")), flush=True)
        res["cells"][f"a{alpha:.2f}"] = cell
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
