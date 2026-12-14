"""Accuracy against true labels on certified and abstained instances.

Exploratory; added after review (an audit asked whether certification selects
instances on which the model is right, not only instances on which it agrees with
itself). Same models, splits, masks and grids as the pattern experiment
(run_u1_pattern.py): canonical models, seeds 0-4, MCAR masks, the risk box calibrated
per pattern (the paper's procedure) and marginally.

For every evaluation record under its own mask we record whether it is certified and
compare three predictions with the true label y: the full-information decision
y_hat(X), the certified label, and the median-imputed prediction. As a reference rule
we keep the same number of evaluation records by the confidence of the median-imputed
prediction (|logit|, largest first) and report its accuracy: this is selective
prediction with imputation at matched coverage.

Usage: python3 -u scripts/run_u1_selective_accuracy.py [--rates 0.1 0.3 0.5] [--alphas 0.10]
Output: results/confirmatory/u1_selective_accuracy.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.data import DATASET_LOADERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("pat", Path(__file__).parent / "run_u1_pattern.py")
pat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pat)
dec = pat.dec


def run_cell(P, y, k, alpha, delta, seeds):
    d, n = P["d"], len(P["Xte"])
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    D0 = {t: P["c_te"] - P["qb"][t][None, :, 0] for t in pat.TAUS}
    D1 = {t: P["c_te"] - P["qb"][t][None, :, 1] for t in pat.TAUS}
    Dm = P["c_te"] - P["c_med"][None, :]
    acc = {"cov": [], "acc_full_all": [], "acc_cert": [], "agree_cert": [], "acc_imputed_abst": [],
           "acc_imputed_all": [], "acc_conf_matched": [], "acc_full_cert": []}
    res = {"pc": {k_: [] for k_ in acc}, "marg": {k_: [] for k_ in acc}}
    for seed in seeds:
        cal, ev = make_split(n, seed)
        masks = mask_table(P["Xte"], d, k, seed, "mcar")
        M = np.zeros((n, d))
        for i in range(n):
            M[i, masks[i]] = 1.0
        ub = pat.cp_upper_table(len(cal), delta)

        def own(rows, t):
            lo = full[rows] - (D0[t][rows] * M[rows]).sum(1)
            hi = full[rows] - (D1[t][rows] * M[rows]).sum(1)
            return lo, hi

        # marginal walk
        s_m = -1
        for gi, t in enumerate(pat.TAUS):
            lo, hi = own(cal, t)
            one, zero = lo > 0, hi < 0
            w = (one | zero) & (one.astype(int) != ref[cal])
            if ub[int(w.sum())] <= alpha:
                s_m = gi
            else:
                break
        # pattern-conditional walk for the evaluation records' own patterns
        U, inv = np.unique(M[ev], axis=0, return_inverse=True)
        sel = np.full(len(U), -1)
        alive = np.arange(len(U))
        for gi, t in enumerate(pat.TAUS):
            if len(alive) == 0:
                break
            lo = full[cal, None] - D0[t][cal] @ U[alive].T
            hi = full[cal, None] - D1[t][cal] @ U[alive].T
            one, zero = lo > 0, hi < 0
            w = (one | zero) & (one.astype(int) != ref[cal, None])
            ok = ub[w.sum(0)] <= alpha
            sel[alive[ok]] = gi
            alive = alive[ok]
        xhat = full[ev] - (Dm[ev] * M[ev]).sum(1)            # median-imputed logit
        yimp = (xhat > 0).astype(int)
        for arm, per_rec in (("marg", np.full(len(ev), s_m)), ("pc", sel[inv])):
            if (per_rec < 0).all():
                continue
            cert = np.zeros(len(ev), bool); lab = np.zeros(len(ev), int)
            for gi in np.unique(per_rec[per_rec >= 0]):
                r = np.where(per_rec == gi)[0]
                lo, hi = own(ev[r], pat.TAUS[gi])
                c = (lo > 0) | (hi < 0)
                cert[r] = c; lab[r] = (lo > 0).astype(int)
            yt, yf = y[ev], ref[ev]
            nc = int(cert.sum())
            o = res[arm]
            o["cov"].append(cert.mean())
            o["acc_full_all"].append((yf == yt).mean())
            o["acc_imputed_all"].append((yimp == yt).mean())
            if nc:
                o["acc_cert"].append((lab[cert] == yt[cert]).mean())
                o["agree_cert"].append((lab[cert] == yf[cert]).mean())
                o["acc_full_cert"].append((yf[cert] == yt[cert]).mean())
                top = np.argsort(-np.abs(xhat))[:nc]
                o["acc_conf_matched"].append((yimp[top] == yt[top]).mean())
            if nc < len(ev):
                o["acc_imputed_abst"].append((yimp[~cert] == yt[~cert]).mean())
    return {arm: {k_: (float(np.mean(v)) if v else None) for k_, v in o.items()} | {"seeds": len(o["cov"])}
            for arm, o in res.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=pat.PROTO["datasets"])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10])
    ap.add_argument("--out", default="results/confirmatory/u1_selective_accuracy.json")
    args = ap.parse_args()
    seeds, delta = pat.PROTO["seeds"], pat.PROTO["delta"]
    out = {"_note": __doc__.strip().splitlines()[0], "delta": delta, "seeds": seeds, "datasets": {}}
    if Path(args.out).exists():
        out = json.loads(Path(args.out).read_text())
    for name in args.datasets:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        y = info.y_test.numpy().astype(int).ravel()
        P = None
        for rate in args.rates:
            k = n_missing(info.num_features, rate)
            for alpha in args.alphas:
                key = f"k{k}_a{alpha:.2f}"
                if key in out["datasets"].get(name, {}):
                    continue
                if P is None:
                    P = dec.prep(name)
                    assert len(y) == len(P["Xte"])
                r = run_cell(P, y, k, alpha, delta, seeds)
                out["datasets"].setdefault(name, {})[key] = {"rate": rate, "k": k, **r}
                Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
                pc = r["pc"]
                f = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"  # noqa: E731
                print(f"{name:15s} k={k:2d} a={alpha:.2f} | pc cov {f(pc['cov'])} acc_cert {f(pc['acc_cert'])} "
                      f"conf@same {f(pc['acc_conf_matched'])} abst(imputed) {f(pc['acc_imputed_abst'])} "
                      f"full {f(pc['acc_full_all'])}", flush=True)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
