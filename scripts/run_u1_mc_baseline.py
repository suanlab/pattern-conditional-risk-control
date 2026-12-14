"""Is the exact bound load-bearing, or would Monte-Carlo agreement do?

Audit question: in *calibrated* mode the paper
explicitly disclaims box semantics -- "the box has no standalone meaning; what is
guaranteed is the end-to-end decision risk". If that is the claim, then
deterministic soundness may be buying nothing the guarantee references. Take ANY
predictor, define

    cert(x_O) = 1{ all K completions drawn from the tau-box give the same label }

and run the same fixed-sequence calibration on the same loss. That is also
finite-sample, distribution-free, and controls P(certified AND flip) <= alpha --
with no verifier, no additivity, no one-dimensional decomposition. Proposition 1
says soundness is a *sufficient* condition for the loss to vanish, which means it
is not a *necessary* one.

So the question this script answers is not "is the exact bound sound" (it is) but
"does it dominate on the (coverage, risk, radius) frontier the paper actually
sells". Three arms, identical splits, masks, tau grid and calibration rule:

    exact-NAM   ours: exact per-feature extrema over the box, sound
    mc-NAM      same model, same boxes, certificate by K-completion agreement
    mc-XGB      gradient-boosted trees, no additivity at all, same rule

The MC certificate is NOT sound: it can agree on K draws while some unsampled
completion flips. Calibration does not care -- it controls the realised risk
whatever the certificate is -- so if mc-NAM matches exact-NAM at matched alpha,
the machinery is not what the guarantee rests on, and we should say so.

Completions are drawn from the empirical TRAINING marginal restricted to the box,
which is the stronger baseline: a practitioner would not sample uniformly.

Usage:
    python3 -u scripts/run_u1_mc_baseline.py --out results/confirmatory/u1_mc_baseline.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]


def cp_upper(k, n, delta):
    if n == 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def fixed_sequence(errs, n, alpha, delta):
    """Walk the grid, stop at the first configuration whose UCB exceeds alpha."""
    best = None
    for t_i, tau in enumerate(TAUS):
        if cp_upper(errs[t_i], n, delta) <= alpha:
            best = t_i
        else:
            break
    return best


def box_pools(Xtr, d, tau, rng, n_pool=512):
    """Per-feature pool of training values lying inside [Q_tau, Q_{1-tau}]."""
    pools = []
    for j in range(d):
        lo, hi = np.quantile(Xtr[:, j], tau), np.quantile(Xtr[:, j], 1 - tau)
        v = Xtr[(Xtr[:, j] >= lo) & (Xtr[:, j] <= hi), j]
        if len(v) == 0:
            v = np.array([np.median(Xtr[:, j])])
        pools.append(v if len(v) <= n_pool else rng.choice(v, n_pool, replace=False))
    return pools


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--skip-xgb", action="store_true")
    ap.add_argument("--out", default="results/confirmatory/u1_mc_baseline.json")
    args = ap.parse_args()

    try:
        from xgboost import XGBClassifier
        have_xgb = not args.skip_xgb
    except Exception:
        have_xgb = False

    ARMS = ["exact_nam", "mc_nam"] + (["mc_xgb"] if have_xgb else [])
    out = {"_alpha": args.alpha, "_delta": args.delta, "_draws": args.draws,
           "_seeds": args.seeds, "_arms": ARMS,
           "_note": "identical splits, masks and tau grid across arms; the MC "
                    "certificate is not sound, calibration controls it anyway.",
           "datasets": {}}

    print(f"alpha={args.alpha} delta={args.delta} K={args.draws} seeds={args.seeds}")
    hdr = f"{'dataset':16s}" + "".join(f"{a+' cov':>13s}{'risk':>8s}{'rho':>6s}" for a in ARMS)
    print(hdr); print("-" * len(hdr))

    for name in args.datasets:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        Xtr = info.X_train.float().numpy()
        Xte = info.X_test.float().numpy()
        ytr = info.y_train.numpy()
        d, n = info.num_features, len(Xte)
        ckpt = Path(f"models/identifiable_nam_{name}.pt")
        if not ckpt.exists():
            print(f"{name:16s}  [skip]"); continue
        model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.eval()
        shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
        bias = model.bias.item()
        with torch.no_grad():
            contrib = np.stack([model.feature_contribution(
                torch.as_tensor(Xte[:, j]), j).numpy() for j in range(d)], axis=1)
        nam_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)

        xgb = None
        if have_xgb:
            xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                verbosity=0, n_jobs=4)
            xgb.fit(Xtr, ytr)
            xgb_label = xgb.predict(Xte).astype(int)

        # exact per-feature bounds per tau (ours)
        bounds = {}
        for tau in TAUS:
            lo = np.quantile(Xtr, tau, axis=0); hi = np.quantile(Xtr, 1 - tau, axis=0)
            b = np.zeros((d, 2))
            for j in range(d):
                elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                                float(lo[j]), float(hi[j]))
                b[j] = (elo - shifts[j], ehi - shifts[j])
            bounds[tau] = b

        k = n_missing(d, args.missing_rate)
        per_seed = {a: {"cov": [], "risk": [], "rho": []} for a in ARMS}
        for seed in args.seeds:
            cal_idx, ev_idx = make_split(n, seed)
            masks = mask_table(Xte, d, k, seed, "mcar")
            rng = np.random.RandomState(9_000_000 + seed)
            pools = {tau: box_pools(Xtr, d, tau, rng) for tau in TAUS}

            def tally(idx, tau, arm):
                cert = err = 0
                b = bounds[tau]
                for i in idx:
                    m = masks[int(i)]
                    if arm == "exact_nam":
                        obs = np.ones(d, dtype=bool); obs[m] = False
                        base = bias + contrib[i, obs].sum()
                        lo_ = base + b[m, 0].sum(); hi_ = base + b[m, 1].sum()
                        c = 1 if lo_ > 0 else (0 if hi_ < 0 else None)
                        ref = nam_label[i]
                    else:
                        # K completions drawn from the box, per missing feature
                        draw = np.stack([rng.choice(pools[tau][j], args.draws)
                                         for j in m], axis=1)      # (K, |m|)
                        if arm == "mc_nam":
                            obs = np.ones(d, dtype=bool); obs[m] = False
                            base = bias + contrib[i, obs].sum()
                            with torch.no_grad():
                                add = np.stack([model.feature_contribution(
                                    torch.as_tensor(draw[:, t].astype(np.float32)),
                                    int(j)).numpy() for t, j in enumerate(m)], axis=1)
                            lab = ((base + add.sum(axis=1)) > 0).astype(int)
                            ref = nam_label[i]
                        else:
                            X = np.repeat(Xte[i][None, :], args.draws, axis=0)
                            X[:, m] = draw
                            lab = xgb.predict(X).astype(int)
                            ref = xgb_label[i]
                        c = int(lab[0]) if lab.min() == lab.max() else None
                    if c is not None:
                        cert += 1
                        err += int(c != ref)
                return cert, err

            for arm in ARMS:
                cal = [tally(cal_idx, t, arm)[1] for t in TAUS]
                t_i = fixed_sequence(cal, len(cal_idx), args.alpha, args.delta)
                if t_i is None:
                    continue
                c, e = tally(ev_idx, TAUS[t_i], arm)
                per_seed[arm]["cov"].append(c / len(ev_idx))
                per_seed[arm]["risk"].append(e / len(ev_idx))
                per_seed[arm]["rho"].append(1 - 2 * TAUS[t_i])

        rec = {a: {kk: (float(np.mean(v)) if v else None)
                   for kk, v in per_seed[a].items()} for a in ARMS}
        out["datasets"][name] = rec
        line = f"{name:16s}"
        for a in ARMS:
            r = rec[a]
            line += (f"{r['cov']:13.1%}{r['risk']:8.4f}{r['rho']:6.2f}"
                     if r["cov"] is not None else f"{'n/a':>27s}")
        print(line)

    ds = out["datasets"]
    summ = {}
    for a in ARMS:
        cov = [v[a]["cov"] for v in ds.values() if v[a]["cov"] is not None]
        rk = [v[a]["risk"] for v in ds.values() if v[a]["risk"] is not None]
        rho = [v[a]["rho"] for v in ds.values() if v[a]["rho"] is not None]
        summ[a] = {"mean_cov": float(np.mean(cov)), "max_risk": float(np.max(rk)),
                   "mean_rho": float(np.mean(rho)), "n": len(cov),
                   "violations": int(sum(r > args.alpha for r in rk))}
    out["_summary"] = summ
    print("-" * len(hdr))
    for a in ARMS:
        s = summ[a]
        print(f"  {a:10s} cov {s['mean_cov']:.1%}  max risk {s['max_risk']:.4f}  "
              f"rho {s['mean_rho']:.2f}  violations {s['violations']}/{s['n']}")
    if "mc_nam" in summ:
        gap = (summ["exact_nam"]["mean_cov"] - summ["mc_nam"]["mean_cov"]) * 100
        print(f"\n  exact - MC coverage gap on the SAME model: {gap:+.1f} pp")
        print("  " + ("the exact bound is load-bearing" if gap > 2.0 else
                      "the exact bound is NOT what the calibrated guarantee rests on"))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
