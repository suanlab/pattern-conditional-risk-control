"""What is doing the work: the completion set, or the calibrated selection?

An internal audit raised one objection. The headline k-sweep compares a
*calibrated* quantile box against an *uncalibrated* conformal box pinned at
alpha/k, so it measures calibration rather than the box family; and the
Monte-Carlo ablation already showed the exact verifier is not load-bearing at
the selected operating point. The natural hypothesis is that the completion set
barely matters and the risk-calibrated selection is the whole effect.

This tests it directly. Four arms share splits, masks, loss and the
fixed-sequence walk at level delta, and differ only in what the knob indexes:

    quantile   [Q_tau, Q_{1-tau}] training box + exact 1-D bounds   (ours)
    conformal  per-feature split-conformal box + exact bounds -- the k-sweep
               comparator, but given the SAME walk over its own level instead
               of being pinned at alpha/k
    mc         same quantile box, certificate by K-completion agreement: no
               soundness, no verifier
    margin     NO SET AT ALL. Median-impute the missing coordinates and abstain
               when |f(x_hat)| < t, calibrating t by the same walk. Needs no
               box, no verifier, no additivity, no one-dimensional structure.

If `margin` ties the rest, the contribution is calibrated selective prediction
under missingness, not certification, and the paper should say so.

Also reported, because the paper never estimated it: the empirical containment
Pr(X_M in U) at each arm's selected configuration, and the per-dataset radius --
which is how one sees that a "certificate" can sit on a degenerate box.

Usage:
    python3 -u scripts/run_u1_what_does_the_work.py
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
# larger beta => narrower conformal interval, so this family nests exactly the
# way the tau chain does and the walk over it is structurally identical
BETAS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
DATASETS = ["adult", "spambase", "heart_disease", "credit", "breast_cancer",
            "diabetes", "phoneme", "ilpd", "cylinder_bands"]
ARMS = ["quantile", "conformal", "mc", "margin"]


def cp_upper(k, n, delta):
    return 1.0 if n == 0 or k >= n else float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def conformal_interval(v, aj):
    v = np.sort(v)
    n = len(v)
    lo = max(int(np.floor((aj / 2) * (n + 1))) - 1, 0)
    hi = min(int(np.ceil((1 - aj / 2) * (n + 1))) - 1, n - 1)
    return float(v[lo]), float(v[hi])


def box_pool(Xtr, j, lo, hi, med):
    v = Xtr[(Xtr[:, j] >= lo) & (Xtr[:, j] <= hi), j]
    return v if len(v) else np.array([med[j]])


def prep(name):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    d = info.num_features
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if not ckpt.exists():
        return None
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()
    Xtr = info.X_train.float().numpy()
    Xte = info.X_test.float().numpy()
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack([model.feature_contribution(
            torch.as_tensor(Xte[:, j]), j).numpy() for j in range(d)], axis=1)
    ref = ((bias + contrib.sum(axis=1)) > 0).astype(int)
    med = np.median(Xtr, axis=0)
    with torch.no_grad():
        contrib_med = np.array([float(model.feature_contribution(
            torch.as_tensor(np.array([med[j]], dtype=np.float32)), j).numpy()[0])
            for j in range(d)])

    qbox, qbounds, qpool = {}, {}, {}
    for t in TAUS:
        lo, hi = np.quantile(Xtr, t, axis=0), np.quantile(Xtr, 1 - t, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            e0, e1 = exact_feature_bounds(model.get_feature_network(j),
                                          float(lo[j]), float(hi[j]))
            b[j] = (e0 - shifts[j], e1 - shifts[j])
        qbox[t] = (lo, hi)
        qbounds[t] = b
        qpool[t] = [box_pool(Xtr, j, lo[j], hi[j], med) for j in range(d)]
    return dict(d=d, model=model, Xtr=Xtr, Xte=Xte, shifts=shifts, bias=bias,
                contrib=contrib, ref=ref, med=med, contrib_med=contrib_med,
                qbox=qbox, qbounds=qbounds, qpool=qpool)


def eval_dataset(name, alpha, delta, rate, seeds, draws, cache):
    if name not in cache:
        cache[name] = prep(name)
    P = cache[name]
    if P is None:
        return None
    d, Xte, bias = P["d"], P["Xte"], P["bias"]
    contrib, ref = P["contrib"], P["ref"]
    n, k = len(Xte), n_missing(d, rate)
    # thresholds descend so the walk starts at the safest (most abstaining) end,
    # matching the tau/beta chains which start at the widest box
    tmax = float(np.abs(bias + contrib.sum(axis=1)).max())
    THRESH = list(np.linspace(tmax, 0.0, len(TAUS)))

    per = {a: {"cov": [], "risk": [], "rho": [], "contain": []} for a in ARMS}
    for seed in seeds:
        cal, ev = make_split(n, seed)
        masks = mask_table(Xte, d, k, seed, "mcar")
        rng = np.random.RandomState(11_000 + seed)

        Xc = Xte[cal]
        cbounds, cbox = {}, {}
        for bt in BETAS:
            lo = np.empty(d); hi = np.empty(d); bb = np.zeros((d, 2))
            for j in range(d):
                lo[j], hi[j] = conformal_interval(Xc[:, j], bt)
                e0, e1 = exact_feature_bounds(P["model"].get_feature_network(j),
                                              float(lo[j]), float(hi[j]))
                bb[j] = (e0 - P["shifts"][j], e1 - P["shifts"][j])
            cbounds[bt] = bb
            cbox[bt] = (lo, hi)

        def tally(idx, arm, step):
            cert = err = 0
            for i in idx:
                m = masks[int(i)]
                obs = np.ones(d, dtype=bool); obs[m] = False
                base = bias + contrib[i, obs].sum()
                if arm in ("quantile", "conformal"):
                    B = P["qbounds"][TAUS[step]] if arm == "quantile" else cbounds[BETAS[step]]
                    lo_ = base + B[m, 0].sum(); hi_ = base + B[m, 1].sum()
                    c = 1 if lo_ > 0 else (0 if hi_ < 0 else None)
                elif arm == "mc":
                    pool = P["qpool"][TAUS[step]]
                    dr = np.stack([rng.choice(pool[j], draws) for j in m], axis=1)
                    with torch.no_grad():
                        add = np.stack([P["model"].feature_contribution(
                            torch.as_tensor(dr[:, a].astype(np.float32)), int(j)
                        ).numpy() for a, j in enumerate(m)], axis=1)
                    lab = ((base + add.sum(axis=1)) > 0).astype(int)
                    c = int(lab[0]) if lab.min() == lab.max() else None
                else:
                    val = base + P["contrib_med"][m].sum()
                    c = int(val > 0) if abs(val) >= THRESH[step] else None
                if c is not None:
                    cert += 1
                    err += int(c != ref[i])
            return cert, err

        def containment(lo, hi):
            return float(np.mean([
                float(all(lo[j] <= Xte[i, j] <= hi[j] for j in masks[int(i)]))
                for i in ev]))

        for arm in ARMS:
            grid = BETAS if arm == "conformal" else TAUS
            sel = None
            for s in range(len(grid)):
                _, e = tally(cal, arm, s)
                if cp_upper(e, len(cal), delta) <= alpha:
                    sel = s
                else:
                    break
            if sel is None:
                continue
            c, e = tally(ev, arm, sel)
            per[arm]["cov"].append(c / len(ev))
            per[arm]["risk"].append(e / len(ev))
            if arm in ("quantile", "mc"):
                t = TAUS[sel]
                lo, hi = P["qbox"][t]
                per[arm]["rho"].append(1 - 2 * t)
                per[arm]["contain"].append(containment(lo, hi))
            elif arm == "conformal":
                lo, hi = cbox[BETAS[sel]]
                w = np.array([np.mean((P["Xtr"][:, j] >= lo[j]) & (P["Xtr"][:, j] <= hi[j]))
                              for j in range(d)])
                per[arm]["rho"].append(float(w.mean()))
                per[arm]["contain"].append(containment(lo, hi))

    arms = {a: {kk: (float(np.mean(x)) if x else None) for kk, x in v.items()}
            for a, v in per.items() if v["cov"]}
    return {"d": d, "k_missing": k, "arms": arms}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/confirmatory/u1_what_does_the_work.json")
    args = ap.parse_args()

    out = {"_alpha": args.alpha, "_delta": args.delta, "_seeds": args.seeds,
           "_draws": args.draws, "_arms": ARMS,
           "_note": "identical splits, masks, loss and walk; arms differ only in "
                    "what the knob indexes. 'margin' uses no completion set.",
           "datasets": {}}
    hdr = f"{'dataset':16s}" + "".join(f"{a:>11s}" for a in ARMS) + f"{'rho(q)':>8s}{'contain':>9s}"
    print(f"alpha={args.alpha} delta={args.delta} seeds={args.seeds}  (certified coverage)")
    print(hdr)
    print("-" * len(hdr))
    cache = {}
    for name in args.datasets:
        r = eval_dataset(name, args.alpha, args.delta, args.missing_rate,
                         args.seeds, args.draws, cache)
        if not r:
            print(f"{name:16s}  [skip]")
            continue
        out["datasets"][name] = r
        line = f"{name:16s}"
        for a in ARMS:
            v = r["arms"].get(a)
            line += f"{v['cov']:11.1%}" if v else f"{'n/a':>11s}"
        q = r["arms"].get("quantile")
        if q and q["rho"] is not None:
            line += f"{q['rho']:8.2f}{q['contain']:9.1%}"
        print(line)

    ds = out["datasets"]
    summ = {}
    for a in ARMS:
        cov = [v["arms"][a]["cov"] for v in ds.values() if a in v["arms"]]
        rk = [v["arms"][a]["risk"] for v in ds.values() if a in v["arms"]]
        s = {"mean_cov": float(np.mean(cov)), "max_risk": float(np.max(rk)), "n": len(cov)}
        rh = [v["arms"][a]["rho"] for v in ds.values()
              if a in v["arms"] and v["arms"][a]["rho"] is not None]
        ct = [v["arms"][a]["contain"] for v in ds.values()
              if a in v["arms"] and v["arms"][a]["contain"] is not None]
        if rh:
            s["mean_rho"] = float(np.mean(rh))
            s["mean_containment"] = float(np.mean(ct))
            s["n_degenerate"] = int(sum(1 for x in rh if x <= 0.02))
        summ[a] = s
    out["_summary"] = summ
    print("-" * len(hdr))
    for a in ARMS:
        s = summ[a]
        extra = (f"  rho {s['mean_rho']:.2f}  contains truth {s['mean_containment']:.1%}"
                 f"  degenerate {s['n_degenerate']}/{s['n']}"
                 if "mean_rho" in s else "  (no completion set)")
        print(f"  {a:10s} cov {s['mean_cov']:.1%}  max risk {s['max_risk']:.4f}{extra}")
    gap = 100 * (summ["quantile"]["mean_cov"] - summ["margin"]["mean_cov"])
    out["_summary"]["quantile_minus_margin_pp"] = gap
    print(f"\n  quantile - margin = {gap:+.1f} pp  (retraining noise floor is 2.9pp)")
    print("  " + ("the completion set earns its place" if gap > 2.9 else
                  "the completion set does NOT beat a set-free calibrated threshold"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
