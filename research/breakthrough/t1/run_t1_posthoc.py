"""T1 post-hoc (exploratory, NOT pre-registered): where does the +7.5 come from?

Adds two arms that use no observed-feature information, on the same patterns and the same
seeded draws as run_t1.py:
  umean  unconditional-mean imputation of the hidden sum (mu_M), certify sign if |base + mu_M| > t
  usd    unconditional interval base + mu_M +- q * sd(T_M)
and records, for every arm, how often the walk passes the least conservative grid point
(where the rule certifies every record), which flags ceiling effects. Outputs go to
research/breakthrough/t1/t1_posthoc_{set}.json; the protocol outputs are untouched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("t1", H / "run_t1.py")
t1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(t1)
G, pat = t1.G, t1.pat


def extra_losses(D, S):
    c, ref = D["c"], D["ref"]
    n, P = len(c), len(S)
    full = D["bias"] + c.sum(1)
    base = full[:, None] - c @ S.T
    mu, Sig = D["mu"], D["Sig"]
    mT = S @ mu
    sT = np.sqrt(np.array([Sig[np.ix_(S[p].astype(bool), S[p].astype(bool))].sum() for p in range(P)]))
    z = base + mT[None, :]
    ts, qs = np.linspace(D["tmax"], 0, G), np.linspace(8, 0, G)

    def make(lo_fn, hi_fn):
        W = np.zeros((G, n, P), bool); C = np.zeros((G, n, P), bool)
        for g in range(G):
            one, zero = lo_fn(g) > 0, hi_fn(g) < 0
            C[g] = one | zero
            W[g] = C[g] & (one.astype(int) != ref[:, None])
        return W, C

    return {"umean": make(lambda g: z - ts[g], lambda g: z + ts[g]),
            "usd": make(lambda g: z - qs[g] * sT[None, :], lambda g: z + qs[g] * sT[None, :])}


def run_cell(D, k, alpha, rng):
    n = len(D["c"]); n_cal = n // 2
    ub = pat.cp_upper_table(n_cal, t1.DELTA)
    if ub[0] > alpha:
        return None
    S = pat.sample_patterns(np.random.RandomState(700_000 + k), D["d"], k)[:t1.N_PAT].astype(np.float64)
    P = len(S)
    losses, _ = t1.arm_losses(D, S)
    losses.update(extra_losses(D, S))
    Z = np.stack([np.bincount(rng.choice(n, n_cal, replace=True), minlength=n) for _ in range(t1.DRAWS)]).astype(np.float32)
    res = {"n_pool": n, "k": k, "P": P}
    for a, (W, C) in losses.items():
        R, Cp = W.mean(1), C.mean(1)
        E = np.rint(Z @ W.transpose(1, 0, 2).reshape(n, G * P).astype(np.float32)).astype(int).reshape(t1.DRAWS, G, P)
        fail = ub[E] > alpha
        sel = np.where(fail.any(1), fail.argmax(1), G) - 1
        cov = np.where(sel >= 0, Cp[np.maximum(sel, 0), np.arange(P)[None, :]], 0.0)
        vio = (sel >= 0) & (R[np.maximum(sel, 0), np.arange(P)[None, :]] > alpha)
        res[a] = {"cert": float(cov.mean()), "viol_max": float(vio.mean(0).max()),
                  "pass_last": float((sel == G - 1).mean()), "cert_at_last": float(Cp[G - 1].mean())}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["primary", "canonical"], default="primary")
    args = ap.parse_args()
    names = t1.PRIMARY if args.set == "primary" else t1.CANONICAL
    out_p = H / f"t1_posthoc_{args.set}.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for name in names:
        D = t1.load(name)
        seen = set()
        for rate in t1.RATES:
            k = t1.n_missing(D["d"], rate)
            for alpha in t1.ALPHAS:
                key = f"k{k}_a{alpha:.2f}"
                if (k, alpha) in seen or key in res.get(name, {}):
                    continue
                seen.add((k, alpha))
                r = run_cell(D, k, alpha, np.random.RandomState(12345 + 100 * k + int(1000 * alpha)))
                if r is None:
                    continue
                res.setdefault(name, {})[key] = r
                out_p.write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name:14s} {key:10s} | " + " ".join(f"{a}={100 * r[a]['cert']:5.1f}[{100 * r[a]['pass_last']:3.0f}]"
                                                             for a in ("box", "margin_global", "umean", "usd", "cmean", "cond")), flush=True)
    print(f"saved -> {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
