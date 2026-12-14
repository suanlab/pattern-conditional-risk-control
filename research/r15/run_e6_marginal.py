"""E6 (EXPLORATORY, protocol_r15.json amendment): marginal vs per-pattern calibration for the
conditional rules, in the design of scripts/run_u1_pattern_validity.py.

The paper's headline (marginal calibration leaves 12.9% of patterns over budget, per-pattern
1.1%) was measured for the box. Here the same comparison is made for box, cond and cavg:
each pool record carries its own MCAR mask (src.protocol_sampling.mask_table, seed 0, as in
run_u1_pattern_validity.py); the marginal walk calibrates on each calibration record's loss
under its own mask; the share of the 20 sampled patterns (those of T1) whose true pool risk
exceeds alpha at the marginal selection is recorded; the per-pattern walk is that of T1.

Usage: python3 -u research/r15/run_e6_marginal.py [--datasets ...]
Output: research/r15/e6_marginal.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("t1", ROOT / "research/breakthrough/t1/run_t1.py")
t1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(t1)
from src.protocol_sampling import mask_table, n_missing  # noqa: E402

pat = t1.pat
ARMS = ["box", "cond", "cavg"]
DELTA, G, DRAWS = t1.DELTA, t1.G, 1000


def own_mask_losses(D, k):
    """(G, n) wrong-certificate indicator of each record under its own MCAR mask, per arm."""
    c = D["c"]; n, d = c.shape
    masks = mask_table(np.zeros((n, d)), d, k, 0, "mcar")
    keys = {}
    for i in range(n):
        keys.setdefault(tuple(sorted(int(j) for j in masks[i])), []).append(i)
    Wm = {a: np.zeros((G, n), bool) for a in ARMS}
    for key, rows in keys.items():
        rows = np.array(rows)
        S1 = np.zeros((1, d)); S1[0, list(key)] = 1.0
        sub = dict(D, c=c[rows], ref=D["ref"][rows])
        L, _ = t1.arm_losses(sub, S1)
        for a in ARMS:
            Wm[a][:, rows] = L[a][0][:, :, 0]
    return Wm


def run_cell(D, k, alpha, rng):
    n = len(D["c"]); n_cal = n // 2
    ub = pat.cp_upper_table(n_cal, DELTA)
    if ub[0] > alpha:
        return None
    S = pat.sample_patterns(np.random.RandomState(700_000 + k), D["d"], k)[:t1.N_PAT].astype(np.float64)
    P = len(S)
    L, _ = t1.arm_losses(D, S)
    Wm = own_mask_losses(D, k)
    Z = np.stack([np.bincount(rng.choice(n, n_cal, replace=True), minlength=n) for _ in range(DRAWS)]).astype(np.float32)
    res = {"n_pool": n, "n_cal": n_cal, "k": k, "P": P}
    for a in ARMS:
        W, C = L[a]
        R, Cp = W.mean(1), C.mean(1)
        E = np.rint(Z @ W.transpose(1, 0, 2).reshape(n, G * P).astype(np.float32)).astype(int).reshape(DRAWS, G, P)
        fail = ub[E] > alpha
        sel = np.where(fail.any(1), fail.argmax(1), G) - 1
        vio = (sel >= 0) & (R[np.maximum(sel, 0), np.arange(P)[None, :]] > alpha)
        cov = np.where(sel >= 0, Cp[np.maximum(sel, 0), np.arange(P)[None, :]], 0.0)
        Em = np.rint(Z @ Wm[a].T.astype(np.float32)).astype(int)                  # (B, G)
        fm = ub[Em] > alpha
        sm = np.where(fm.any(1), fm.argmax(1), G) - 1
        ok = sm >= 0
        over = (R[np.maximum(sm, 0)] > alpha).mean(1)
        res[a] = {"pp_viol_mean": float(vio.mean()), "pp_viol_max": float(vio.mean(0).max()), "pp_cert": float(cov.mean()),
                  "marg_frac_over_mean": float(over[ok].mean()) if ok.any() else None,
                  "marg_cert": float(np.where(ok, Cp[np.maximum(sm, 0)].mean(1), 0.0).mean()),
                  "marg_marginal_risk_viol": float((ok & (Wm[a].mean(1)[np.maximum(sm, 0)] > alpha)).mean())}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=t1.CANONICAL)
    ap.add_argument("--out", default=str(Path(__file__).parent / "e6_marginal.json"))
    args = ap.parse_args()
    out_p = Path(args.out)
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for name in args.datasets:
        D = t1.load(name)
        seen = set()
        for rate in t1.RATES:
            k = n_missing(D["d"], rate)
            for alpha in t1.ALPHAS:
                key = f"k{k}_a{alpha:.2f}"
                if (k, alpha) in seen or key in res.get(name, {}):
                    continue
                seen.add((k, alpha))
                r = run_cell(D, k, alpha, np.random.RandomState(31_000 + 100 * k + int(1000 * alpha)))
                if r is None:
                    continue
                res.setdefault(name, {})[key] = r
                out_p.write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name:14s} {key:10s} | " + " ".join(
                    f"{a}: marg over {100 * (r[a]['marg_frac_over_mean'] or 0):5.1f} pp viol {100 * r[a]['pp_viol_mean']:4.1f} cert {100 * r[a]['marg_cert']:5.1f}/{100 * r[a]['pp_cert']:5.1f}"
                    for a in ARMS), flush=True)
    print(f"saved -> {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
