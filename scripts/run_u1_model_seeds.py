"""Model-training variance: does the calibration conclusion survive retraining?

Every other v2 experiment holds the checkpoint and the data split fixed and varies
only the calibration/evaluation partition and the masks. So the
spread we report is the spread of the calibration procedure, not of the pipeline.
This script supplies the missing axis: retrain the shape functions from scratch
under several torch seeds and re-run the calibration on each.

What must survive for the paper's claims to hold:
  (1) the selected box still keeps the realised risk at or below alpha,
  (2) calibration still raises coverage over the Q10-Q90 default,
  (3) the default box still spends a small fraction of the budget.

Checkpoints go to models/seeds/ and never touch models/, which the v1 canonical
artifacts and `make verify` are pinned to.

Usage:
    python3 -u scripts/run_u1_model_seeds.py --datasets credit ilpd diabetes \
        --model-seeds 0 1 2 --out results/confirmatory/u1_model_seeds.json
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
from src.train_identifiable import train_identifiable_nam  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]
DEFAULT_TAU = 0.10
SEED_DIR = Path("models/seeds")


def cp_upper(k, n, delta):
    if n == 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def get_model(name, info, model_seed, epochs, tv_weight, retrain):
    """Canonical checkpoint for model_seed < 0, otherwise a freshly trained one."""
    d = info.num_features
    if model_seed < 0:
        ckpt = Path(f"models/identifiable_nam_{name}.pt")
        if not ckpt.exists():
            return None, None
        m = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        m.eval()
        return m, None
    tgt = SEED_DIR / f"s{model_seed}" / f"identifiable_nam_{name}.pt"
    if tgt.exists() and not retrain:
        m = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        m.load_state_dict(torch.load(tgt, map_location="cpu", weights_only=False))
        m.eval()
        return m, None
    tgt.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(model_seed)
    np.random.seed(model_seed)
    m, acc = train_identifiable_nam(info, epochs=epochs, tv_weight=tv_weight,
                                    save_dir=str(tgt.parent))
    m.eval()
    return m, acc


def calibrate(model, info, alpha, delta, missing_rate, cal_seeds):
    """Risk-calibrated selection and the default box, on one trained model."""
    Xtr = info.X_train.float().numpy()
    Xte = info.X_test.float()
    d = info.num_features
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    bounds = {}
    for tau in TAUS:
        lo, hi = np.quantile(Xtr, tau, axis=0), np.quantile(Xtr, 1 - tau, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                            float(lo[j]), float(hi[j]))
            b[j] = (elo - shifts[j], ehi - shifts[j])
        bounds[tau] = b
    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack(
            [model.feature_contribution(Xte[:, j], j).numpy() for j in range(d)], axis=1)
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)
    n = len(Xte)
    k = max(1, int(d * missing_rate))

    sel_risk, sel_cov, sel_tau, def_risk, def_cov = [], [], [], [], []
    risk_by_seed = {}
    for seed in cal_seeds:
        cal_idx, ev_idx = make_split(n, seed)
        masks = mask_table(Xte.numpy(), d, k, seed, "mcar")

        def stats(idx, tau):
            b = bounds[tau]
            cert = err = 0
            for i in idx:
                m = masks[i]
                obs = np.ones(d, dtype=bool); obs[m] = False
                base = bias + contrib[i, obs].sum()
                lo_ = base + b[m, 0].sum(); hi_ = base + b[m, 1].sum()
                if lo_ > 0 or hi_ < 0:
                    cert += 1
                    if (1 if lo_ > 0 else 0) != true_label[i]:
                        err += 1
            return cert, err, len(idx)

        tau_hat = None
        for tau in TAUS:
            c, e, nn = stats(cal_idx, tau)
            if cp_upper(e, nn, delta) <= alpha:
                tau_hat = tau
            else:
                break
        if tau_hat is None:
            continue
        c, e, nn = stats(ev_idx, tau_hat)
        sel_tau.append(tau_hat); sel_cov.append(c / nn); sel_risk.append(e / nn)
        risk_by_seed[str(seed)] = e / nn
        c0, e0, _ = stats(ev_idx, DEFAULT_TAU)
        def_cov.append(c0 / nn); def_risk.append(e0 / nn)
    if not sel_tau:
        return None
    f = lambda v: float(np.mean(v))
    # Per-cell violations are the quantity to compare against delta: the theorem
    # bounds the probability that a calibration draw yields R > alpha, so the
    # right check is the FRACTION of (model, cal seed) cells over budget, not
    # whether any single one is. Realised risk is also only a noisy estimate of
    # R on eval sets this small, so this is an upper-bound-flavoured diagnostic.
    return {"tau_hat": f(sel_tau), "sel_cov": f(sel_cov), "sel_risk": f(sel_risk),
            "def_cov": f(def_cov), "def_risk": f(def_risk),
            "max_sel_risk": float(np.max(sel_risk)),
            "n_cal_seeds": len(sel_risk),
            "n_cells_over_alpha": int(sum(r > alpha for r in sel_risk)),
            # Which calibration split failed, not just how many. Reporting only
            # the count let four violations look like four independent draws
            # when they may be one unlucky split re-measured on four models.
            "risk_by_cal_seed": risk_by_seed,
            "violating_cal_seeds": sorted(s for s, r in risk_by_seed.items() if r > alpha),
            "cov_gain_pp": 100 * (f(sel_cov) - f(def_cov))}


def main() -> int:
    ap = argparse.ArgumentParser()
    # The default was the superseded 6-dataset pilot while the confirmatory
    # artifact this script writes covers 9. Running it bare therefore silently
    # replaced a 225-cell study with a 150-cell one at the same path.
    ap.add_argument("--datasets", nargs="+",
                    default=["adult", "spambase", "heart_disease", "credit",
                             "breast_cancer", "diabetes", "phoneme", "ilpd",
                             "cylinder_bands"])
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cal-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--tv-weight", type=float, default=0.001)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--out", default="results/confirmatory/u1_model_seeds.json")
    args = ap.parse_args()

    out = {"_model_seeds": args.model_seeds, "_cal_seeds": args.cal_seeds,
           "_alpha": args.alpha, "_delta": args.delta, "_epochs": args.epochs,
           "_note": "model_seed -1 is the canonical checkpoint the rest of the "
                    "paper uses; the others are independent retrainings.",
           "datasets": {}}
    print(f"model seeds {args.model_seeds} (plus canonical), cal seeds "
          f"{args.cal_seeds}, alpha={args.alpha}")
    print(f"{'dataset':16s} {'model':>7s} {'tau^':>6s} {'sel cov':>8s} "
          f"{'sel risk':>9s} {'def cov':>8s} {'def risk':>9s} {'gain pp':>8s}")
    print("-" * 78)
    for name in args.datasets:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        recs = {}
        for ms in [-1] + list(args.model_seeds):
            model, _ = get_model(name, info, ms, args.epochs, args.tv_weight,
                                 args.retrain)
            if model is None:
                continue
            r = calibrate(model, info, args.alpha, args.delta, args.missing_rate,
                          args.cal_seeds)
            if r is None:
                print(f"{name:16s} {('canon' if ms < 0 else f's{ms}'):>7s} "
                      f"{'INFEASIBLE':>50s}")
                continue
            recs["canonical" if ms < 0 else f"seed{ms}"] = r
            print(f"{name:16s} {('canon' if ms < 0 else f's{ms}'):>7s} "
                  f"{r['tau_hat']:6.2f} {r['sel_cov']:8.1%} {r['sel_risk']:9.4f} "
                  f"{r['def_cov']:8.1%} {r['def_risk']:9.4f} {r['cov_gain_pp']:+8.1f}")
        if recs:
            retr = [v for kk, v in recs.items() if kk != "canonical"]
            out["datasets"][name] = {
                "per_model": recs,
                "retrained_sel_cov_mean": float(np.mean([v["sel_cov"] for v in retr])),
                "retrained_sel_cov_sd": float(np.std([v["sel_cov"] for v in retr])),
                "retrained_max_sel_risk": float(np.max([v["max_sel_risk"] for v in retr])),
                "retrained_min_cov_gain_pp": float(np.min([v["cov_gain_pp"] for v in retr])),
                "retrained_max_def_risk": float(np.max([v["def_risk"] for v in retr])),
            }

    ds = out["datasets"]
    if ds:
        retr_cells = [r for v in ds.values() for kk, r in v["per_model"].items()
                      if kk != "canonical"]
        n_cells = sum(r["n_cal_seeds"] for r in retr_cells)
        n_over = sum(r["n_cells_over_alpha"] for r in retr_cells)
        # The pooled binomial treats 225 cells as independent trials. They are
        # not: cells within a dataset share a test pool and a checkpoint, and the
        # paper's own bootstrap resamples datasets for exactly that reason. A
        # audit showed the violations are also maximally clustered, so the
        # pooled bound is the wrong one. Report both, and the concentration.
        per_ds_viol = {n: sum(r["n_cells_over_alpha"] for k, r in v["per_model"].items()
                              if k != "canonical") for n, v in ds.items()}
        per_ds_n = {n: sum(r["n_cal_seeds"] for k, r in v["per_model"].items()
                           if k != "canonical") for n, v in ds.items()}
        rng_c = np.random.RandomState(20260908)
        names = list(per_ds_viol)
        vv = np.array([per_ds_viol[n] for n in names])
        nn = np.array([per_ds_n[n] for n in names])
        idx = rng_c.randint(0, len(names), size=(200000, len(names)))
        rates = vv[idx].sum(1) / nn[idx].sum(1)
        # If the same calibration split fails on every model, the cells are not
        # even independent within a dataset: it is one unlucky partition of one
        # test pool, re-measured. That is a second, tighter level of clustering
        # than the per-dataset one and it changes what the count means.
        viol_splits = {}
        for n, v in ds.items():
            for k, r in v["per_model"].items():
                if k == "canonical":
                    continue
                for s in r.get("violating_cal_seeds", []):
                    viol_splits.setdefault(f"{n}:seed{s}", []).append(k)
        split_conc = {kk: sorted(vv) for kk, vv in viol_splits.items()}
        out["_summary"] = {
            "n_datasets": len(ds),
            "violations_by_dataset": per_ds_viol,
            "n_datasets_with_any_violation": int(sum(v > 0 for v in per_ds_viol.values())),
            "violating_dataset_split_pairs": split_conc,
            "n_distinct_violating_splits": len(split_conc),
            "cluster_bootstrap_upper_95": float(np.percentile(rates, 95)),
            "cluster_bound_within_delta": bool(np.percentile(rates, 95) <= args.delta),
            "n_retrained_cells": n_cells,
            "n_cells_over_alpha": n_over,
            "cell_violation_rate": n_over / n_cells if n_cells else None,
            "violation_rate_within_delta": bool(n_cells and n_over / n_cells <= args.delta),
            "max_selected_risk_over_all_models": float(
                max(v["retrained_max_sel_risk"] for v in ds.values())),
            "min_coverage_gain_pp": float(min(v["retrained_min_cov_gain_pp"]
                                              for v in ds.values())),
            "coverage_gain_positive_everywhere": bool(
                min(v["retrained_min_cov_gain_pp"] for v in ds.values()) > 0),
            "max_default_box_risk": float(max(v["retrained_max_def_risk"]
                                              for v in ds.values())),
            "max_coverage_sd_pp": float(100 * max(v["retrained_sel_cov_sd"]
                                                  for v in ds.values())),
        }
        s = out["_summary"]
        print("-" * 78)
        print(f"across {s['n_datasets']} datasets x {len(args.model_seeds)} retrainings "
              f"x {len(args.cal_seeds)} calibration splits:")
        print(f"  distinct (dataset, cal split) pairs behind them: "
              f"{s['n_distinct_violating_splits']} -> {s['violating_dataset_split_pairs']}")
        print(f"  cells with realised risk > alpha  : {s['n_cells_over_alpha']}"
              f"/{s['n_retrained_cells']} = {s['cell_violation_rate']:.1%} "
              f"(delta = {args.delta:.0%}) -> "
              f"{'within' if s['violation_rate_within_delta'] else 'ABOVE'} budget")
        print(f"  worst single cell                 : "
              f"{s['max_selected_risk_over_all_models']:.4f}")
        print(f"  coverage gain positive everywhere : "
              f"{s['coverage_gain_positive_everywhere']} "
              f"(min {s['min_coverage_gain_pp']:+.1f}pp)")
        print(f"  default-box risk, worst model     : {s['max_default_box_risk']:.4f} "
              f"({s['max_default_box_risk']/args.alpha:.0%} of budget)")
        print(f"  coverage sd across retrainings    : "
              f"up to {s['max_coverage_sd_pp']:.1f}pp")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
