"""Is per-pattern calibration model-agnostic? A boosted-tree model with a sampled certificate.

Exploratory; added after review (an audit asked whether the per-pattern gain is a
property of the calibration layer or of the NAM box). Thm. 1 and Prop. 1 hold for any
fixed decision rule, so here the model is a histogram gradient-boosted classifier
(scikit-learn defaults) trained on the same training split, and the certificate is
agreement among 32 completions drawn from the quantile box [Q_tau, Q_{1-tau}] of the
missing features (common random numbers across tau, so the boxes' samples are nested).
It has no every-completion guarantee: it is the "sampled agreement" rule. Loss: the
certificate fires and its label differs from the model's full-information decision.

Same splits, MCAR masks, and sampled patterns as the pattern experiment
(run_u1_pattern.py) at 30% missing; 20 sampled patterns per cell, a grid of 26 values
of tau in [0, 0.5], seeds 0-2. Per sampled pattern: the marginal walk (each calibration
record under its own mask) and the pattern-conditional walk (every calibration record
under that pattern); with the held-out pool as the population (as in the resampling
study), the fraction of sampled patterns whose TRUE risk exceeds alpha at the
selection, and the certified fraction, both over the whole pool.

Usage: python3 -u scripts/run_u1_model_agnostic.py
Output: results/confirmatory/u1_model_agnostic.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.data import DATASET_LOADERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("pat", Path(__file__).parent / "run_u1_pattern.py")
pat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pat)

TAUS = np.linspace(0.0, 0.5, 26)
N_SAMPLES, N_PAT, RATE = 32, 20, 0.30


def losses(model, X, rows, Pm, Q, u, yref, chunk_rows=400_000):
    """cert, wrong arrays of shape (G, len(rows)) for rows under patterns Pm (len(rows) x d).
    All grid points and samples go through the model in a few large predict calls."""
    G, S, R, d = len(TAUS), N_SAMPLES, len(rows), X.shape[1]
    Xr = X[rows].astype(np.float32)
    lo = np.stack([q[0] for q in Q]).astype(np.float32)          # (G, d)
    hi = np.stack([q[1] for q in Q]).astype(np.float32)
    per_g = S * R
    step = max(1, chunk_rows // per_g)
    L = np.empty((G, S, R), dtype=np.int8)
    for g0 in range(0, G, step):
        g1 = min(G, g0 + step)
        Z = lo[g0:g1, None, None, :] + u[None, :, None, :].astype(np.float32) * (hi - lo)[g0:g1, None, None, :]
        Xs = np.where(Pm[None, None].astype(bool), Z, Xr[None, None])          # (g, S, R, d)
        L[g0:g1] = model.predict(Xs.reshape(-1, d)).reshape(g1 - g0, S, R)
    agree = (L == L[:, :1]).all(1)                                         # (G, R)
    return agree, agree & (L[:, 0] != yref[rows][None, :])


def walk(W, ub, alpha):
    """Last passing grid index of a fixed-sequence walk on error counts W (G,), or -1."""
    s = -1
    for gi in range(len(W)):
        if ub[int(W[gi])] <= alpha:
            s = gi
        else:
            break
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=pat.PROTO["datasets"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/confirmatory/u1_model_agnostic.json")
    args = ap.parse_args()
    delta = pat.PROTO["delta"]
    out = {"_note": __doc__.strip().splitlines()[0], "rate": RATE, "samples": N_SAMPLES,
           "patterns": N_PAT, "grid": len(TAUS), "seeds": args.seeds, "datasets": {}}
    if Path(args.out).exists():
        out = json.loads(Path(args.out).read_text())
    for name in args.datasets:
        if name in out["datasets"]:
            continue
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        Xtr, ytr = info.X_train.numpy(), info.y_train.numpy().ravel().astype(int)
        X = info.X_test.numpy()
        d, n = X.shape[1], len(X)
        model = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
        yref = model.predict(X)
        Q = [(np.quantile(Xtr, t, axis=0), np.quantile(Xtr, 1 - t, axis=0)) for t in TAUS]
        k = n_missing(d, RATE)
        acc = {a: {"marg": {"over": [], "cov": []}, "pc": {"over": [], "cov": []}} for a in args.alphas}
        for seed in args.seeds:
            cal, ev = make_split(n, seed)
            masks = mask_table(X, d, k, seed, "mcar")
            M = np.zeros((n, d))
            for i in range(n):
                M[i, masks[i]] = 1.0
            S = pat.sample_patterns(np.random.RandomState(900_000 + 1000 * seed + k), d, k)[:N_PAT]
            u = np.random.RandomState(31_000 + seed).random_sample((N_SAMPLES, d))
            ub = pat.cp_upper_table(len(cal), delta)
            _, w_own = losses(model, X, cal, M[cal], Q, u, yref)          # marginal: own masks
            per = []
            for s in range(len(S)):
                Ps = np.repeat(S[s][None, :], n, 0)
                _, w_cal = losses(model, X, cal, Ps[cal], Q, u, yref)
                c_all, w_all = losses(model, X, np.arange(n), Ps, Q, u, yref)
                per.append((w_cal.sum(1), c_all, w_all))
            for a in args.alphas:
                s_m = walk(w_own.sum(1), ub, a)
                for arm in ("marg", "pc"):
                    overs, covs = [], []
                    for w_cal, c_ev, w_ev in per:
                        g = s_m if arm == "marg" else walk(w_cal, ub, a)
                        if g < 0:
                            covs.append(0.0); overs.append(False); continue
                        # the held-out pool is the population: true pattern risk at the selection
                        overs.append(float(w_ev[g].mean()) > a)
                        covs.append(float(c_ev[g].mean()))
                    if arm == "marg" and s_m < 0:
                        continue
                    acc[a][arm]["over"].append(float(np.mean(overs)))
                    acc[a][arm]["cov"].append(float(np.mean(covs)))
        out["datasets"][name] = {
            "k": k, "d": d, "acc_full": float((yref == info.y_test.numpy().ravel()).mean()),
            **{f"a{a:.2f}": {arm: {m: (float(np.mean(v)) if v else None) for m, v in r.items()} | {"seeds": len(r["cov"])}
                            for arm, r in acc[a].items()} for a in args.alphas}}
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        r = out["datasets"][name][f"a{args.alphas[0]:.2f}"]
        f = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"  # noqa: E731
        print(f"{name:15s} k={k:2d} | marg over {f(r['marg']['over'])} cov {f(r['marg']['cov'])} | "
              f"pc over {f(r['pc']['over'])} cov {f(r['pc']['cov'])}", flush=True)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
