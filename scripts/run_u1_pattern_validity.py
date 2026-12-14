"""Direct check of the (1 - delta) guarantee of pattern-conditional calibration.

Exploratory; added after review, not pre-registered.

The main pattern experiment can only say whether a pattern's realised risk on a
small evaluation half is demonstrably above alpha, which cannot test
Pr(R_m(tau_m) <= alpha) >= 1 - delta. Here the held-out pool of each dataset (the
20% not used for training) is treated as the population: its pattern risks R_m(tau)
are known exactly. Calibration sets of half the pool's size are redrawn B times
with replacement (i.i.d. from the pool), the walk is run per pattern on each draw,
and we record how often the TRUE pool risk at the selected box exceeds alpha.
Proposition 3 says at most delta. The marginal walk is run on the same draws, each record under its
own MCAR mask, for comparison.

Design correction (review). The first version drew calibration halves WITHOUT
replacement from the pool that also defined the truth; the finite-population
correction then shrinks violation rates by construction (an audit computed 0.8%
where i.i.d. sampling gives 4.0%), so that run could not test delta. Calibration sets
are now drawn WITH replacement, i.e. i.i.d. from the pool's empirical distribution,
whose pattern risks are known exactly; and the walk is also run at delta = 0.10 and
0.20 as positive controls, to show the check can detect a looser guarantee. The two
alpha cells use separate draws.

Usage:
    python3 -u scripts/run_u1_pattern_validity.py [--draws 1000]
Output: results/confirmatory/u1_pattern_validity_iid.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol_sampling import mask_table, n_missing  # noqa: E402
from src.data import DATASET_LOADERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("pat", Path(__file__).parent / "run_u1_pattern.py")
pat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pat)
dec = pat.dec

DELTA = 0.05
DELTAS = [0.05, 0.10, 0.20, 0.05 / 20]  # 0.10, 0.20: positive controls; 0.05/20: Bonferroni over the 20 patterns
RATES = [0.30, 0.50]
ALPHAS = [0.10, 0.05]
N_PAT = 20


def run(P, k, alpha, draws, rng):
    d, n = P["d"], len(P["Xte"])
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    S = pat.sample_patterns(np.random.RandomState(700_000 + k), d, k)[:N_PAT]
    masks = mask_table(P["Xte"], d, k, 0, "mcar")
    M = np.zeros((n, d))
    for i in range(n):
        M[i, masks[i]] = 1.0
    G = len(pat.TAUS)
    W = np.zeros((G, n, len(S)), dtype=np.float32)       # error of record r under pattern p
    Cp = np.zeros((G, len(S)))                            # certified fraction of the pool under pattern p
    Wm = np.zeros((G, n), dtype=np.float32)              # error of record r under its own mask
    for gi, t in enumerate(pat.TAUS):
        D0 = P["c_te"] - P["qb"][t][None, :, 0]
        D1 = P["c_te"] - P["qb"][t][None, :, 1]
        for Pm, out in ((S, None), (M, "own")):
            if out is None:
                lo, hi = full[:, None] - D0 @ Pm.T, full[:, None] - D1 @ Pm.T
                one, zero = lo > 0, hi < 0
                W[gi] = (one | zero) & (one.astype(int) != ref[:, None])
                Cp[gi] = (one | zero).mean(0)
            else:
                lo, hi = full - (D0 * Pm).sum(1), full - (D1 * Pm).sum(1)
                one, zero = lo > 0, hi < 0
                Wm[gi] = (one | zero) & (one.astype(int) != ref)
    R_true = W.mean(1)                                    # (G, P): pool risk per pattern
    n_cal = n // 2
    if pat.cp_upper_table(n_cal, DELTA)[0] > alpha:
        return None                                       # below the floor of Prop. 5
    Z = np.zeros((draws, n), dtype=np.float32)
    for b in range(draws):
        Z[b] = np.bincount(rng.choice(n, n_cal, replace=True), minlength=n)   # i.i.d. draws
    E = np.rint(np.einsum("bn,gnp->bgp", Z, W, optimize=True)).astype(int)   # (B, G, P)
    Em = np.rint(Z @ Wm.T).astype(int)                                        # (B, G)
    out = {"n_pool": n, "n_cal": n_cal, "n_patterns": len(S), "draws": draws, "sampling": "with replacement"}
    for delta in DELTAS:
        ub = pat.cp_upper_table(n_cal, delta)
        pc_viol = np.zeros(len(S)); pc_abst = np.zeros(len(S)); marg_viol = []; marg_R_viol = 0
        any_viol = 0; covs = []
        extra = delta == DELTA                       # second review round: sizes and stricter levels
        ex_m, ex_p, cov_m = [], [], []
        strict = {f: {"over": [], "cov": []} for f in (2, 4)}
        for b in range(draws):
            sel = pat.first_pass_index(E[b], ub, alpha)
            any_viol += int(any(s_ >= 0 and R_true[s_, p_] > alpha for p_, s_ in enumerate(sel)))
            covs.append(float(np.mean([Cp[s_, p_] if s_ >= 0 else 0.0 for p_, s_ in enumerate(sel)])))
            for p_, s_ in enumerate(sel):
                if s_ < 0:
                    pc_abst[p_] += 1
                elif R_true[s_, p_] > alpha:
                    pc_viol[p_] += 1
                    if extra:
                        ex_p.append(float(R_true[s_, p_] - alpha))
            sm = pat.first_pass_index(Em[b][:, None], ub, alpha)[0]
            if sm >= 0:
                marg_viol.append(float((R_true[sm] > alpha).mean()))
                marg_R_viol += int(Wm[sm].mean() > alpha)
                if extra:
                    ex_m += [float(x - alpha) for x in R_true[sm] if x > alpha]
                    cov_m.append(float(Cp[sm].mean()))
            if extra:
                for f, st in strict.items():
                    ss = pat.first_pass_index(Em[b][:, None], ub, alpha / f)[0]
                    if ss >= 0:
                        st["over"].append(float((R_true[ss] > alpha).mean()))   # judged at the real budget
                        st["cov"].append(float(Cp[ss].mean()))
        sel_n = np.maximum(draws - pc_abst, 1)
        out[f"delta_{delta:.4f}".rstrip("0") if delta < 0.01 else f"delta_{delta:.2f}"] = {
            "pc_violation_rate_per_pattern": (pc_viol / draws).tolist(),
            "pc_violation_rate_mean": float((pc_viol / draws).mean()),
            "pc_violation_rate_max": float((pc_viol / draws).max()),
            "pc_conditional_violation_rate_max": float((pc_viol / sel_n).max()),
            "pc_always_abstain_rate_mean": float((pc_abst / draws).mean()),
            "pc_any_pattern_violation_rate": any_viol / draws,
            "pc_mean_certified_fraction": float(np.mean(covs)),
            "marg_frac_patterns_truly_over_mean": float(np.mean(marg_viol)) if marg_viol else None,
            "marg_marginal_risk_violation_rate": marg_R_viol / draws,
            **({"marg_excess_mean": float(np.mean(ex_m)) if ex_m else None,
                "marg_excess_max": float(np.max(ex_m)) if ex_m else None,
                "marg_n_over": len(ex_m),
                "pc_excess_mean": float(np.mean(ex_p)) if ex_p else None,
                "pc_excess_max": float(np.max(ex_p)) if ex_p else None,
                "marg_mean_certified_fraction": float(np.mean(cov_m)) if cov_m else None,
                **{f"marg_alpha_over_{f}_truly_over": (float(np.mean(st["over"])) if st["over"] else None)
                   for f, st in strict.items()},
                **{f"marg_alpha_over_{f}_certified": (float(np.mean(st["cov"])) if st["cov"] else None)
                   for f, st in strict.items()},
                **{f"marg_alpha_over_{f}_feasible": len(st["cov"]) / draws for f, st in strict.items()}}
               if extra else {})}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--datasets", nargs="+", default=pat.PROTO["datasets"])
    ap.add_argument("--out", default="results/confirmatory/u1_pattern_validity_iid.json")
    args = ap.parse_args()
    res = {"_note": "exploratory; held-out pool as population; see script docstring",
           "delta": DELTA, "datasets": {}}
    for name in args.datasets:
        P = dec.prep(name)
        seen = set()
        for rate in RATES:
            k = n_missing(P["d"], rate)
            for alpha in ALPHAS:
                if (k, alpha) in seen:
                    continue
                seen.add((k, alpha))
                r = run(P, k, alpha, args.draws, np.random.RandomState(12345 + 100 * k + int(1000 * alpha)))
                if r is None:
                    continue
                res["datasets"].setdefault(name, {})[f"k{k}_a{alpha:.2f}"] = r
                q = r["delta_0.05"]
                print(f"{name:15s} k={k:2d} a={alpha:.2f} n={r['n_pool']:5d} | pc viol max "
                      + " ".join(f"d{dl:.2f}={100 * r[f'delta_{dl:.2f}']['pc_violation_rate_max']:5.1f}%" for dl in DELTAS[:3])
                      + f" | bonf any-viol {100 * r['delta_0.0025']['pc_any_pattern_violation_rate']:4.1f}% cert "
                      + f"{100 * r['delta_0.05']['pc_mean_certified_fraction']:5.1f}->{100 * r['delta_0.0025']['pc_mean_certified_fraction']:5.1f}"
                      + f" | marg truly over {100 * (q['marg_frac_patterns_truly_over_mean'] or 0):5.1f}%", flush=True)
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
