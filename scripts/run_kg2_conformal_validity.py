"""KG2 (TOP_PLAN Week 2-3): empirical test of the C2 end-to-end validity claim.

Claim under test: if the admissible set for each missing feature j is a split-
conformal interval calibrated to level 1 - alpha_j (with alpha_j = alpha / k for
k missing features, union allocation), then an exact certificate over the product
box satisfies

    P(certificate is issued AND label at the TRUE missing value contradicts it) <= alpha.

We compare two admissible-set constructions on the SAME masks:
  - conformal(alpha): per-feature two-sided split-conformal interval, union alloc.
  - marginal Q10-Q90 : the uncalibrated default set (uncalibrated; nominal 0.2/feature).

Calibration split is carved from the held-out TEST set (the checkpoints were
trained on X_train only), so calibration and evaluation points are exchangeable
under MCAR. We report, over ALL eval points:
  - cert coverage           = fraction certified
  - certificate error rate  = fraction (certified AND true-value label != cert label)
The guarantee predicts certificate_error_rate <= alpha for the conformal set,
with no such bound for the marginal set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS
from src.nam_identifiable import IdentifiableNAM
from src.protocol_sampling import make_split, mask_table, n_missing
from src.verifier_exact import exact_feature_bounds
from src.verifier_missing import _eval_centering_shift


def conformal_interval(cal_vals: np.ndarray, alpha_j: float) -> tuple[float, float]:
    """Two-sided split-conformal interval for a scalar feature value.

    Returns [lo, hi] s.t. a new exchangeable value lies inside with prob >= 1-alpha_j
    (finite-sample, distribution-free). Uses conformal order statistics with the
    (n+1) correction; falls back to min/max when the level exceeds what n supports.
    """
    v = np.sort(cal_vals)
    n = len(v)
    lo_rank = int(np.floor((alpha_j / 2.0) * (n + 1))) - 1  # 0-indexed
    hi_rank = int(np.ceil((1.0 - alpha_j / 2.0) * (n + 1))) - 1
    lo_rank = max(lo_rank, 0)
    hi_rank = min(hi_rank, n - 1)
    return float(v[lo_rank]), float(v[hi_rank])


def _pick_missing(rng, d, k, x_np, cal_median, mask_mode):
    """Return the set of missing feature indices for one sample.

    mcar    : uniform random k features.
    extreme : the k features whose TRUE value is farthest from the calibration
              median (self-masking MNAR) -- systematically puts true missing
              values in the tails, the adversarial case for a marginal box.
    """
    if mask_mode == "extreme":
        dev = np.abs(x_np - cal_median)
        return np.argsort(dev)[-k:]
    return rng.choice(d, size=k, replace=False)


def eval_dataset(name, alpha, missing_rate, seed, cal_frac=0.5, mask_mode="mcar"):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    X_train = info.X_train.float()
    X_test = info.X_test.float()
    y_test = info.y_test
    d = info.num_features
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if not ckpt.exists():
        return None
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()

    n = len(X_test)
    cal_idx, eval_idx = make_split(n, seed)
    X_cal = X_test[cal_idx].numpy()
    # MNAR reference from TRAINING data: the mask mechanism must not depend on
    # the calibration sample. The conformal INTERVAL is still
    # calibration-derived, which is the point of this arm.
    ref_median = np.median(X_train.numpy(), axis=0)
    k = n_missing(d, missing_rate)
    # Masks are drawn ONCE, outside the arm loop. Drawing them inside gave the
    # conformal arm the first n_eval draws and the marginal arm the next ones, so
    # the two constructions this script exists to compare were never evaluated on
    # the same missing sets -- despite the docstring promising exactly that.
    masks = mask_table(X_test.numpy(), d, k, seed, mask_mode, ref_median)
    alpha_j = alpha / k  # union allocation

    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])

    # Precompute per-feature admissible intervals -> exact contribution bounds.
    # conformal interval depends on alpha_j (feature-independent count k), so one set.
    conf_bounds = np.zeros((d, 2))
    marg_bounds = np.zeros((d, 2))
    q10 = np.quantile(X_train.numpy(), 0.10, axis=0)
    q90 = np.quantile(X_train.numpy(), 0.90, axis=0)
    for j in range(d):
        clo, chi = conformal_interval(X_cal[:, j], alpha_j)
        elo, ehi = exact_feature_bounds(model.get_feature_network(j), clo, chi)
        conf_bounds[j] = (elo - shifts[j], ehi - shifts[j])
        mlo, mhi = exact_feature_bounds(model.get_feature_network(j), float(q10[j]), float(q90[j]))
        marg_bounds[j] = (mlo - shifts[j], mhi - shifts[j])

    bias = model.bias.item()
    with torch.no_grad():
        contrib_all = np.stack(
            [model.feature_contribution(X_test[:, j], j).numpy() for j in range(d)],
            axis=1,
        )  # (n, d) exact contributions at TRUE values
        true_logit = bias + contrib_all.sum(axis=1)
    true_label = (true_logit > 0).astype(int)

    out = {}
    for tag, mbounds in (("conformal", conf_bounds), ("marginal", marg_bounds)):
        cert = 0
        cert_err = 0
        n_eval = 0
        for i in eval_idx:
            missing = masks[int(i)]
            obs = np.ones(d, dtype=bool)
            obs[missing] = False
            f_base = bias + contrib_all[i, obs].sum()
            fmin = f_base + mbounds[missing, 0].sum()
            fmax = f_base + mbounds[missing, 1].sum()
            certified = fmin > 0 or fmax < 0
            n_eval += 1
            if certified:
                cert += 1
                cert_label = 1 if fmin > 0 else 0
                if cert_label != true_label[i]:
                    cert_err += 1
        out[tag] = {
            "cert_coverage": cert / n_eval,
            "cert_error_rate": cert_err / n_eval,          # must be <= alpha (conformal)
            "cert_error_among_certified": (cert_err / cert) if cert else 0.0,
            "n_eval": n_eval,
        }
    out["_alpha"] = alpha
    out["_alpha_per_feature"] = alpha_j
    out["_k_missing"] = k
    out["_d"] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["credit", "adult", "spambase"])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mask-mode", choices=["mcar", "extreme"], default="mcar")
    ap.add_argument("--out", default="results/kg2_conformal_validity.json")
    args = ap.parse_args()

    # self-describing provenance: an audit found this artifact recorded no seed set,
    # so which run produced a cited number was unverifiable from the file
    results = {"_seeds": args.seeds, "_datasets": args.datasets,
               "_alphas": args.alphas, "_missing_rate": args.missing_rate,
               "_mask_mode": args.mask_mode, "datasets": {}}
    hdr = f"{'dataset':12s} {'alpha':>5s} | {'set':9s} {'cov':>7s} {'certErr':>8s} {'guar?':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for name in args.datasets:
        results["datasets"][name] = {}
        for alpha in args.alphas:
            agg = {"conformal": [], "marginal": []}
            for seed in args.seeds:
                r = eval_dataset(name, alpha, args.missing_rate, seed, mask_mode=args.mask_mode)
                if r is None:
                    break
                agg["conformal"].append(r["conformal"])
                agg["marginal"].append(r["marginal"])
            if not agg["conformal"]:
                print(f"{name:12s}  [SKIP] no checkpoint")
                continue
            row = {"alpha": alpha}
            for tag in ("conformal", "marginal"):
                cov = float(np.mean([x["cert_coverage"] for x in agg[tag]]))
                err = float(np.mean([x["cert_error_rate"] for x in agg[tag]]))
                erc = float(np.mean([x["cert_error_among_certified"] for x in agg[tag]]))
                row[tag] = {"cert_coverage": cov, "cert_error_rate": err,
                            "cert_error_among_certified": erc}
                ok = "OK" if err <= alpha + 1e-9 else "VIOL"
                print(f"{name:12s} {alpha:5.2f} | {tag:9s} {cov*100:6.1f}% {err*100:7.2f}% {ok:>6s}")
            results["datasets"][name][f"alpha_{alpha}"] = row
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nWritten: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
