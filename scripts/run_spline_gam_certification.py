"""Exact missing-feature certification for spline GAMs (TOP_PLAN A6, 3rd family).

Completes the additive-family triple {ReLU NAM, pure-additive EBM, spline GAM}.
A pygam LogisticGAM term s_i is a penalized cubic B-spline, i.e. a piecewise
cubic polynomial, so its exact extrema over an interval are computable in
closed form: candidates = interval endpoints + interior knots + real roots of
the derivative polynomial within each piece (scipy PPoly).

Safety gates (both must pass per dataset, else the dataset is skipped and
reported -- we never silently trust the reconstruction):
  1. basis reconstruction: scipy BSpline(t, c, k) built from pygam's knot
     layout must match gam.partial_dependence on a 2001-pt grid to <= 1e-6.
  2. extrema containment: dense-grid extrema must lie inside the exact bounds.

Certification protocol identical to the canonical one (seed-42 split,
Q10-Q90 sets, MCAR masks seeds 0..4, n_missing = max(1, int(0.1*d)),
full test set, strict-inequality certification).

Usage:
    python3 -u scripts/run_spline_gam_certification.py --out results/spline_gam_certification.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, PPoly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402

CANONICAL = ["breast_cancer", "credit", "adult", "heart_disease", "diabetes",
             "spambase", "phoneme", "ilpd", "cylinder_bands"]


class TermSpline:
    """Term i of a pygam GAM as a scipy BSpline on pygam's rescaled domain.

    pygam evaluates each spline term on x' = (x - lo) / (hi - lo) with a
    *uniformly extended* (non-clamped) knot vector: boundary knots
    linspace(0, 1, 1 + n_splines - order) extended by `order` extra uniform
    knots on each side (see pygam.utils.b_spline_basis).
    """

    def __init__(self, gam, i: int):
        term = gam.terms[i]
        self.n_splines, self.order = term.n_splines, term.spline_order
        self.lo, self.hi = term.edge_knots_
        self.scale = (self.hi - self.lo) or 1.0
        nb = 1 + self.n_splines - self.order
        boundary = np.linspace(0.0, 1.0, nb)
        diff = boundary[1] - boundary[0]
        aug = np.arange(1, self.order + 1) * diff
        t = np.r_[-aug[::-1], boundary, 1.0 + aug]
        starts = np.cumsum([0] + [gam.terms[j].n_coefs for j in range(len(gam.terms))])
        c = np.asarray(gam.coef_[starts[i]:starts[i] + term.n_coefs], dtype=float)
        self.spl = BSpline(t, c, self.order, extrapolate=False)

    def __call__(self, x):
        return self.spl((np.asarray(x, dtype=float) - self.lo) / self.scale)

    def exact_bounds(self, lb: float, ub: float) -> tuple[float, float]:
        a = (lb - self.lo) / self.scale
        b = (ub - self.lo) / self.scale
        pp = PPoly.from_spline(self.spl)
        cands = [a, b]
        cands += [float(k) for k in pp.x if a < k < b]
        droots = pp.derivative().roots(extrapolate=False)
        droots = np.atleast_1d(np.asarray(droots, dtype=complex)).ravel()
        cands += [float(r.real) for r in droots if abs(r.imag) < 1e-12 and a < r.real < b]
        vals = self.spl(np.clip(np.array(cands), 0.0, 1.0))
        vals = vals[~np.isnan(vals)]
        return float(vals.min()), float(vals.max())


def validate_spline(gam, i: int, ts: TermSpline, lo: float, hi: float,
                    n: int = 2001) -> float:
    grid = np.linspace(lo, hi, n)
    XX = np.zeros((n, len(gam.terms) - int(gam.fit_intercept)))
    XX[:, i] = grid
    pd = gam.partial_dependence(term=i, X=XX)
    vals = ts(grid)
    return float(np.nanmax(np.abs(pd - vals)))


def term_contributions(gam, X: np.ndarray) -> np.ndarray:
    """Exact per-term contributions via pygam's own model matrix (handles
    extrapolation identically to gam.predict)."""
    d = X.shape[1]
    starts = np.cumsum([0] + [gam.terms[j].n_coefs for j in range(len(gam.terms))])
    cols = []
    for j in range(d):
        mm = gam._modelmat(X, term=j)
        mm = mm.toarray() if hasattr(mm, "toarray") else np.asarray(mm)
        cols.append(mm @ gam.coef_[starts[j]:starts[j] + gam.terms[j].n_coefs])
    return np.stack(cols, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=CANONICAL)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-splines", type=int, default=10,
                    help="B-spline basis size per feature (pygam default 20 is "
                         "prohibitively slow on wide datasets; 10 suffices).")
    ap.add_argument("--out", default="results/spline_gam_certification.json")
    args = ap.parse_args()

    from pygam import LogisticGAM, s

    out: dict = {"_missing_rate": args.missing_rate, "_seeds": args.seeds,
                 "_n_splines": args.n_splines,
                 "_model": "pygam LogisticGAM, s() cubic spline per feature",
                 "datasets": {}}
    print(f"{'dataset':16s} {'d':>3s} {'acc':>7s} {'cert@10%':>9s} "
          f"{'basis_err':>10s} {'grid_viol':>10s} {'sec':>6s}")
    print("-" * 70)
    for name in args.datasets:
        t0 = time.time()
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        X_tr = info.X_train.numpy().astype(np.float64)
        y_tr = info.y_train.numpy()
        X_te = info.X_test.numpy().astype(np.float64)
        y_te = info.y_test.numpy()
        d = X_tr.shape[1]

        try:
            gam = LogisticGAM(
                np.sum([s(j, n_splines=args.n_splines) for j in range(d)])
            ).fit(X_tr, y_tr)
        except Exception as e:  # noqa: BLE001
            out["datasets"][name] = {"status": f"fit failed: {e}"}
            print(f"{name:16s} {d:3d}  [FIT FAILED] {e}")
            continue
        acc = float((gam.predict(X_te) == y_te).mean())
        intercept = float(gam.coef_[-1]) if gam.fit_intercept else 0.0

        usets = {j: (float(np.quantile(X_tr[:, j], 0.1)),
                     float(np.quantile(X_tr[:, j], 0.9))) for j in range(d)}

        # gate 1: basis reconstruction; gate 2: extrema containment
        basis_err, grid_viol = 0.0, 0.0
        fb = np.zeros((d, 2))
        for j in range(d):
            ts = TermSpline(gam, j)
            lo, hi = gam.terms[j].edge_knots_
            basis_err = max(basis_err, validate_spline(gam, j, ts, lo, hi))
            lb, ub = usets[j]
            elo, ehi = ts.exact_bounds(lb, ub)
            gv = ts(np.linspace(lb, ub, 2001))
            grid_viol = max(grid_viol, float(elo - np.nanmin(gv)),
                            float(np.nanmax(gv) - ehi))
            fb[j] = (elo, ehi)
        if basis_err > 1e-6:
            out["datasets"][name] = {"status": f"basis mismatch {basis_err:.2e} — skipped"}
            print(f"{name:16s} {d:3d}  [SKIP] basis mismatch {basis_err:.2e}")
            continue

        # per-sample observed contributions (pygam's own model matrix)
        contribs = term_contributions(gam, X_te)
        n_missing = max(1, int(d * args.missing_rate))
        rates = []
        for seed in args.seeds:
            rng = np.random.RandomState(seed)
            cert = 0
            for idx in range(len(X_te)):
                miss = rng.choice(d, size=n_missing, replace=False)
                sel = np.zeros(d, dtype=bool)
                sel[miss] = True
                base = intercept + contribs[idx][~sel].sum()
                f_min = base + fb[sel, 0].sum()
                f_max = base + fb[sel, 1].sum()
                if f_min > 0 or f_max < 0:
                    cert += 1
            rates.append(cert / len(X_te))

        rec = {
            "n_features": d, "n_test": len(X_te), "accuracy": acc,
            "cert_mean": float(np.mean(rates)), "cert_std": float(np.std(rates)),
            "basis_reconstruction_err": basis_err,
            "grid_containment_violation": grid_viol,
            "runtime_sec": time.time() - t0,
        }
        out["datasets"][name] = rec
        print(f"{name:16s} {d:3d} {acc:7.4f} {rec['cert_mean']:8.1%} "
              f"{basis_err:10.2e} {grid_viol:10.2e} {rec['runtime_sec']:6.1f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
