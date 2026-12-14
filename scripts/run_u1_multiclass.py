"""Multiclass extension of the calibrated certificate (TOP_PLAN C5).

Binary certification asks whether the sign of a single score is fixed over the
completion set. With K classes the question becomes whether the argmax is fixed,
which needs a bound per class:

    certify class c  <=>  L_c > max_{c' != c} U_{c'}

where L_c and U_c come from the same exact 1D oracle applied to class c's shape
functions. Everything downstream -- Prop. 1 (linking), Prop. 2 (monotone in the
box), Theorem U1 (RCPS on the certificate risk) -- carries over unchanged,
because the only property those proofs use is that widening the box widens every
per-class interval and therefore can only remove certificates. This script
checks that the calibration story survives the harder decision rule.

Covertype is subsampled (7 classes, 54 features) so the whole thing stays on
CPU; the subsample size is recorded in the output.

Usage:
    python3 -u scripts/run_u1_multiclass.py --out results/u1_multiclass.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402


def load_covertype_multiclass(test_size=0.2, random_state=42, max_samples=50000):
    """All 7 Covertype classes, loaded here rather than via src.data.

    src.data.load_covertype_data binarises (class 2 vs rest) and is wired into
    the canonical v1 numbers, so it must not be touched. This local loader keeps
    the labels intact and standardises with train-split statistics only.
    """
    from sklearn.datasets import fetch_covtype
    from sklearn.model_selection import train_test_split
    data = fetch_covtype()
    X, y = data.data.astype(np.float64), data.target.astype(int) - 1  # 0..6
    if max_samples and len(X) > max_samples:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(X), max_samples, replace=False)
        X, y = X[idx], y[idx]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte
from src.nam_multiclass import NAMMultiClass  # noqa: E402
from src.verifier_exact import (exact_feature_bounds,  # noqa: E402
                                exact_region_endpoints)

TAUS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50]


def cp_upper(k, n, delta):
    if n == 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def train_multiclass(X, y, n_classes, hidden=(32, 32, 16), epochs=30, lr=1e-3,
                     batch=512, seed=0, device="cpu"):
    torch.manual_seed(seed)
    d = X.shape[1]
    model = NAMMultiClass(num_features=d, num_classes=n_classes,
                          hidden_sizes=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    n = len(Xt)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


def class_bounds(model, Xtr, tau, d, K):
    """Exact per-(class, feature) contribution bounds over [Q_tau, Q_{1-tau}]."""
    lo_q = np.quantile(Xtr, tau, axis=0)
    hi_q = np.quantile(Xtr, 1.0 - tau, axis=0)
    B = np.zeros((K, d, 2))
    for c in range(K):
        for j in range(d):
            net = model.get_feature_network(c, j)
            B[c, j] = exact_feature_bounds(net, float(lo_q[j]), float(hi_q[j]))
    return B


def pairwise_min(model, Xtr, tau, d, K):
    """Exact min over the box of f_c(t) - f_c'(t), per (c, c', feature).

    The independent rule below bounds each class network separately and tests
    L_c > max_c' U_c'. That is sound but loose: min(f - g) is generally strictly
    greater than min(f) - max(g), so the argmax certificate fires less often than
    it should, and the paper attributed the resulting tau -> 0.5 degeneracy
    entirely to "K-1 comparisons at once". Since a difference of two univariate
    piecewise-linear functions is piecewise linear with breakpoints inside the
    union of theirs, the exact minimum is attained at one of those points.
    """
    lo_q = np.quantile(Xtr, tau, axis=0)
    hi_q = np.quantile(Xtr, 1.0 - tau, axis=0)
    P = np.zeros((K, K, d))
    for j in range(d):
        lo, hi = float(lo_q[j]), float(hi_q[j])
        nets = [model.get_feature_network(c, j) for c in range(K)]
        pts = set()
        ok = True
        for c in range(K):
            e = exact_region_endpoints(nets[c], lo, hi)
            if e is None:
                ok = False
                break
            pts.update(e)
        if not ok or not pts:
            P[:, :, j] = np.nan          # caller falls back to the sound rule
            continue
        grid = torch.tensor(sorted(pts), dtype=torch.float32).view(-1, 1)
        with torch.no_grad():
            vals = np.stack([nets[c](grid).view(-1).numpy() for c in range(K)])
        for c in range(K):
            for cc in range(K):
                if c != cc:
                    P[c, cc, j] = float((vals[c] - vals[cc]).min())
    return P


def certify_argmax(base, B, missing, K, P=None):
    """Certified class, or None. base[c] = observed part for class c.

    With P (exact pairwise minima) the test is
        base_c - base_c' + sum_j min_t (f_cj - f_c'j) > 0 for all c' != c,
    which is the exact argmax certificate. Without it, the looser independent
    rule L_c > max_c' U_c' is used.
    """
    L = np.array([base[c] + B[c, missing, 0].sum() for c in range(K)])
    if P is None or (len(missing) and np.isnan(P[:, :, missing]).any()):
        U = np.array([base[c] + B[c, missing, 1].sum() for c in range(K)])
        c = int(np.argmax(L))
        others = [cc for cc in range(K) if cc != c]
        return c if L[c] > max(U[cc] for cc in others) else None
    c = int(np.argmax(L))
    for cc in range(K):
        if cc == c:
            continue
        gap = base[c] - base[cc]
        if len(missing):
            gap += P[c, cc, missing].sum()
        if gap <= 0:
            return None
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="covertype")
    ap.add_argument("--subsample", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--exact-pairwise", action="store_true",
                    help="bound min(f_c - f_c\') directly instead of "
                         "min(f_c) - max(f_c\'), which is exact rather than "
                         "merely sound for the argmax rule")
    ap.add_argument("--out", default="results/u1_multiclass.json")
    args = ap.parse_args()

    if args.dataset == "covertype":
        Xtr_all, ytr_all, Xte_all, yte_all = load_covertype_multiclass()
    else:
        info = DATASET_LOADERS[args.dataset](test_size=0.2, random_state=42)
        Xtr_all = info.X_train.numpy().astype(np.float64)
        ytr_all = info.y_train.numpy().astype(int)
        Xte_all = info.X_test.numpy().astype(np.float64)
        yte_all = info.y_test.numpy().astype(int)
    K = int(max(ytr_all.max(), yte_all.max()) + 1)
    d = Xtr_all.shape[1]

    rs = np.random.RandomState(0)
    if len(Xtr_all) > args.subsample:
        sel = rs.choice(len(Xtr_all), args.subsample, replace=False)
        Xtr, ytr = Xtr_all[sel], ytr_all[sel]
    else:
        Xtr, ytr = Xtr_all, ytr_all
    n_te = min(len(Xte_all), args.subsample // 2)
    sel_te = rs.choice(len(Xte_all), n_te, replace=False)
    Xte, yte = Xte_all[sel_te], yte_all[sel_te]

    print(f"{args.dataset}: d={d} K={K} train={len(Xtr)} test={len(Xte)}")
    out = {"dataset": args.dataset, "d": d, "K": K, "n_train": len(Xtr),
           "n_test": len(Xte), "_alpha": args.alpha, "_delta": args.delta,
           "_taus": TAUS, "_epochs": args.epochs, "seeds": {}}

    for seed in args.seeds:
        t0 = time.time()
        model = train_multiclass(Xtr, ytr, K, epochs=args.epochs, seed=seed)
        with torch.no_grad():
            logits = model(torch.as_tensor(Xte, dtype=torch.float32)).numpy()
        pred_full = logits.argmax(axis=1)
        acc = float((pred_full == yte).mean())

        # per-class observed contributions at the true values
        with torch.no_grad():
            contrib = np.zeros((len(Xte), K, d))
            for c in range(K):
                for j in range(d):
                    contrib[:, c, j] = model.feature_contribution(
                        torch.as_tensor(Xte[:, j], dtype=torch.float32), c, j).numpy()
            biases = np.array([float(model.get_class_bias(c).item()) for c in range(K)])

        Bt = {tau: class_bounds(model, Xtr, tau, d, K) for tau in TAUS}
        Pt = ({tau: pairwise_min(model, Xtr, tau, d, K) for tau in TAUS}
              if args.exact_pairwise else {tau: None for tau in TAUS})

        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(Xte))
        cal, ev = perm[: len(Xte) // 2], perm[len(Xte) // 2:]
        k = max(1, int(d * args.missing_rate))
        masks = {i: rng.choice(d, size=k, replace=False) for i in range(len(Xte))}

        def stats(idx, tau):
            B, P = Bt[tau], Pt[tau]
            cert = err = 0
            for i in idx:
                m = masks[i]
                obs = np.ones(d, dtype=bool); obs[m] = False
                base = biases + contrib[i][:, obs].sum(axis=1)
                c = certify_argmax(base, B, m, K, P)
                if c is not None:
                    cert += 1
                    if c != pred_full[i]:
                        err += 1
            return cert, err, len(idx)

        curve = {}
        for tau in TAUS:
            cc, ce, cn = stats(cal, tau)
            ec, ee, en = stats(ev, tau)
            curve[tau] = {"cal_cov": cc / cn, "cal_risk": ce / cn,
                          "cal_ucb": cp_upper(ce, cn, args.delta),
                          "eval_cov": ec / en, "eval_risk": ee / en}
        tau_hat = None
        for tau in TAUS:
            if all(curve[t]["cal_ucb"] <= args.alpha for t in TAUS if t <= tau):
                tau_hat = tau
            else:
                break
        sel_c = curve[tau_hat] if tau_hat is not None else None
        base_c = curve[0.10]
        mono = all(curve[TAUS[i]]["cal_risk"] <= curve[TAUS[i + 1]]["cal_risk"] + 1e-12
                   for i in range(len(TAUS) - 1))
        out["seeds"][str(seed)] = {
            "accuracy_full": acc, "tau_hat": tau_hat, "monotone": mono,
            "baseline_q10q90": base_c, "selected": sel_c,
            "cov_gain_pp": (sel_c["eval_cov"] - base_c["eval_cov"]) * 100 if sel_c else None,
            "curve": {str(t): curve[t] for t in TAUS},
            "train_sec": time.time() - t0,
        }
        print(f"  seed {seed}: acc={acc:.3f} tau_hat={tau_hat} "
              f"cov {base_c['eval_cov']:.1%} -> {sel_c['eval_cov']:.1%} "
              f"(gain {(sel_c['eval_cov']-base_c['eval_cov'])*100:+.1f}pp) "
              f"risk {sel_c['eval_risk']:.4f} mono={mono} "
              f"[{time.time()-t0:.0f}s]", flush=True)

    ss = [v for v in out["seeds"].values() if v["selected"]]
    if ss:
        out["_summary"] = {
            "mean_accuracy": float(np.mean([v["accuracy_full"] for v in ss])),
            "mean_cov_baseline": float(np.mean([v["baseline_q10q90"]["eval_cov"] for v in ss])),
            "mean_cov_selected": float(np.mean([v["selected"]["eval_cov"] for v in ss])),
            "mean_cov_gain_pp": float(np.mean([v["cov_gain_pp"] for v in ss])),
            "mean_eval_risk": float(np.mean([v["selected"]["eval_risk"] for v in ss])),
            "all_monotone": all(v["monotone"] for v in ss),
            "risk_within_alpha": all(v["selected"]["eval_risk"] <= args.alpha for v in ss),
        }
        s = out["_summary"]
        print(f"\nsummary: acc {s['mean_accuracy']:.1%} | cov {s['mean_cov_baseline']:.1%}"
              f" -> {s['mean_cov_selected']:.1%} ({s['mean_cov_gain_pp']:+.1f}pp) | "
              f"risk {s['mean_eval_risk']:.4f} <= alpha? {s['risk_within_alpha']} | "
              f"monotone {s['all_monotone']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
