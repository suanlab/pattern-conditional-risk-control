"""Strong tabular baselines under the same missingness protocol (TOP_PLAN 3.1).

The objection this answers is "you only compared against weak
interpretable models". So we put CatBoost, XGBoost and LightGBM -- all of which
handle NaN natively -- on exactly the masks our certificates are evaluated on,
and report what each side can and cannot deliver.

The honest expectation is that the boosted models are MORE accurate under
missingness. That is fine and should be stated plainly: they optimise average
accuracy, we optimise decision invariance, and the two are different products.
What they cannot do is tell you whether the decision would survive another
admissible completion. We quantify that gap directly:

  acc_missing     accuracy on the masked test set (their native NaN handling;
                  median imputation for the NAM, matching our degenerate tau)
  flip_rate       fraction of predictions that some completion INSIDE the same
                  [Q10,Q90] box flips. Estimated by Monte Carlo, so it is a
                  LOWER bound on flippability -- never an upper bound.
  cert_coverage   fraction the NAM certifies (baselines: not available)
  abst_acc        accuracy on the certified subset (baselines: not available)

Usage:
    python3 -u scripts/run_strong_baselines.py --out results/strong_baselines.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import mask_table, n_missing  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

CANONICAL = ["breast_cancer", "credit", "adult", "heart_disease", "diabetes",
             "spambase", "phoneme", "ilpd", "cylinder_bands"]
N_MC = 64          # completions drawn per sample when probing flippability


# Matched search budget. The NAM these baselines are compared against was tuned
# per dataset over a 5 x 3 grid on a 20% validation split
# (src/train_identifiable.py::tune_and_train_identifiable_nam), so comparing it to
# boosted models pinned at one hardcoded configuration was not like for like --
# an audit read the section heading "strong baselines are not more accurate" as
# doing exactly that. Each baseline now gets 15 configurations on the same split.
N_CONFIGS = 15
_GRID = {"n_estimators": [200, 500, 1000],
         "max_depth": [3, 6, 9],
         "learning_rate": [0.03, 0.1, 0.3]}


def _config_list(seed):
    """15 configurations sampled without replacement from the 27-point grid."""
    import itertools
    full = [dict(zip(_GRID, v)) for v in itertools.product(*_GRID.values())]
    idx = np.random.RandomState(seed).choice(len(full), N_CONFIGS, replace=False)
    return [full[i] for i in idx]


def _build(kind, cfg, seed):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    if kind == "XGBoost":
        return XGBClassifier(n_estimators=cfg["n_estimators"],
                             max_depth=cfg["max_depth"],
                             learning_rate=cfg["learning_rate"],
                             random_state=seed, verbosity=0, tree_method="hist")
    if kind == "LightGBM":
        return LGBMClassifier(n_estimators=cfg["n_estimators"],
                              max_depth=cfg["max_depth"],
                              learning_rate=cfg["learning_rate"],
                              random_state=seed, verbose=-1)
    return CatBoostClassifier(iterations=cfg["n_estimators"],
                              depth=cfg["max_depth"],
                              learning_rate=cfg["learning_rate"],
                              random_seed=seed, verbose=0)


TUNE = True


def fit_baselines(Xtr, ytr, seed, tune=True, chosen=None):
    """Three boosted models with native NaN support, tuned like the NAM was."""
    kinds = ("XGBoost", "LightGBM", "CatBoost")
    if not tune:
        cfg = {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1}
        return {k: _build(k, cfg, seed).fit(Xtr, ytr) for k in kinds}, \
               {k: dict(cfg, tuned=False) for k in kinds}

    from sklearn.model_selection import train_test_split
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=seed,
                                      stratify=ytr if len(set(ytr)) > 1 else None)
    out, picked = {}, {}
    for k in kinds:
        best, best_acc = None, -1.0
        for cfg in _config_list(seed):
            m = _build(k, cfg, seed).fit(Xa, ya)
            acc = float((m.predict(Xv) == yv).mean())
            if acc > best_acc:
                best, best_acc = cfg, acc
        out[k] = _build(k, best, seed).fit(Xtr, ytr)      # refit on all of train
        picked[k] = dict(best, val_accuracy=best_acc, tuned=True,
                         n_configs=N_CONFIGS)
    return out, picked


def mc_flip_rate(predict_fn, X_masked, masks, box_lo, box_hi, rng, base_pred):
    """Fraction of samples whose prediction some in-box completion changes.

    Monte Carlo, so this under-counts: a sample counted as stable may still be
    flippable by a completion we did not draw.
    """
    n = len(X_masked)
    flipped = np.zeros(n, dtype=bool)
    for _ in range(N_MC):
        Xc = X_masked.copy()
        for i in range(n):
            m = masks[i]
            Xc[i, m] = rng.uniform(box_lo[m], box_hi[m])
        p = predict_fn(Xc)
        flipped |= (p != base_pred)
    return float(flipped.mean())


def eval_dataset(name, missing_rate, seed):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    Xtr = info.X_train.numpy().astype(np.float64)
    ytr = info.y_train.numpy()
    Xte = info.X_test.numpy().astype(np.float64)
    yte = info.y_test.numpy()
    d = Xtr.shape[1]

    rng = np.random.RandomState(seed)   # MC flip probe only
    k = max(1, int(d * missing_rate))
    # Shared protocol source. This script used to roll its own masks, so the
    # flip and accuracy columns were drawn on a different stream from every other
    # arm in the paper -- the exact defect the mask-pairing amendment claims to
    # have closed, surviving because the gate checked the module and not its
    # callers.
    mt = mask_table(Xte, d, k, seed, "mcar")
    masks = [mt[i] for i in range(len(Xte))]
    box_lo = np.quantile(Xtr, 0.10, axis=0)
    box_hi = np.quantile(Xtr, 0.90, axis=0)

    X_nan = Xte.copy()
    X_med = Xte.copy()
    med = np.median(Xtr, axis=0)
    for i, m in enumerate(masks):
        X_nan[i, m] = np.nan
        X_med[i, m] = med[m]

    out = {}
    models, chosen = fit_baselines(Xtr, ytr, seed, tune=TUNE)
    for nm, mdl in models.items():
        pred = mdl.predict(X_nan)
        acc = float((pred == yte).mean())
        fl = mc_flip_rate(lambda Z: mdl.predict(Z), X_nan, masks, box_lo, box_hi,
                          np.random.RandomState(seed + 7), pred)
        out[nm] = {"acc_missing": acc, "flip_rate": fl,
                   "cert_coverage": None, "abst_acc": None,
                   "hyperparameters": chosen[nm]}

    # ---- our NAM: accuracy by imputation, plus what only we can report
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if ckpt.exists():
        model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.eval()
        shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
        B = np.zeros((d, 2))
        for j in range(d):
            lo, hi = exact_feature_bounds(model.get_feature_network(j),
                                          float(box_lo[j]), float(box_hi[j]))
            B[j] = (lo - shifts[j], hi - shifts[j])
        bias = model.bias.item()
        with torch.no_grad():
            contrib = np.stack([model.feature_contribution(
                torch.tensor(Xte[:, j], dtype=torch.float32), j).numpy()
                for j in range(d)], axis=1)
            contrib_med = np.stack([model.feature_contribution(
                torch.tensor(X_med[:, j], dtype=torch.float32), j).numpy()
                for j in range(d)], axis=1)
        pred_imp = ((bias + contrib_med.sum(axis=1)) > 0).astype(int)
        acc_imp = float((pred_imp == yte).mean())

        cert = np.zeros(len(Xte), dtype=bool)
        cert_lab = np.zeros(len(Xte), dtype=int)
        for i, m in enumerate(masks):
            obs = np.ones(d, dtype=bool); obs[m] = False
            base = bias + contrib[i, obs].sum()
            lo = base + B[m, 0].sum(); hi = base + B[m, 1].sum()
            if lo > 0 or hi < 0:
                cert[i] = True
                cert_lab[i] = 1 if lo > 0 else 0
        cov = float(cert.mean())
        abst = float((cert_lab[cert] == yte[cert]).mean()) if cert.any() else float("nan")
        out["Ours"] = {
            # NOT a measurement: soundness makes this exactly 0 on the CERTIFIED
            # subset. acc_missing is the median-imputation predictor, which
            # answers on all samples and whose own flip rate is not zero -- the
            # two fields describe different subpopulations and the table says so.
            "acc_missing": acc_imp, "flip_rate": 0.0,
            "flip_rate_is_measured": False,
            "flip_rate_scope": "certified subset only (%.3f of samples)" % cov,
            "cert_coverage": cov, "abst_acc": abst}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=CANONICAL)
    ap.add_argument("--missing-rate", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/strong_baselines.json")
    ap.add_argument("--no-tune", action="store_true",
                    help="use the old hardcoded configuration instead of the "
                         "matched 15-config search")
    args = ap.parse_args()
    global TUNE
    TUNE = not args.no_tune

    out = {"_missing_rate": args.missing_rate, "_seeds": args.seeds,
           "_n_mc": N_MC, "datasets": {}}
    METHODS = ["XGBoost", "LightGBM", "CatBoost", "Ours"]
    print(f"{'dataset':16s} " + " ".join(f"{m:>17s}" for m in METHODS))
    print(f"{'':16s} " + " ".join(f"{'acc / flip%':>17s}" for _ in METHODS))
    print("-" * 90)
    agg = {m: {"acc": [], "flip": []} for m in METHODS}
    for name in args.datasets:
        recs = [eval_dataset(name, args.missing_rate, s) for s in args.seeds]
        per = {}
        for m in METHODS:
            if m not in recs[0]:
                continue
            a = float(np.mean([r[m]["acc_missing"] for r in recs]))
            f = float(np.mean([r[m]["flip_rate"] for r in recs]))
            per[m] = {"acc_missing": a, "flip_rate": f}
            # carry the provenance fields the aggregation used to drop: which
            # hyperparameters were selected, and whether the flip rate is a
            # measurement at all
            for extra in ("hyperparameters", "flip_rate_is_measured",
                          "flip_rate_scope"):
                if extra in recs[0][m]:
                    per[m][extra] = recs[0][m][extra]
            if recs[0][m].get("cert_coverage") is not None:
                per[m]["cert_coverage"] = float(np.mean([r[m]["cert_coverage"] for r in recs]))
                per[m]["abst_acc"] = float(np.nanmean([r[m]["abst_acc"] for r in recs]))
            agg[m]["acc"].append(a); agg[m]["flip"].append(f)
        out["datasets"][name] = per
        print(f"{name:16s} " + " ".join(
            f"{per[m]['acc_missing']:7.1%} /{per[m]['flip_rate']:6.1%}" if m in per
            else f"{'-':>17s}" for m in METHODS))

    out["_summary"] = {m: {"mean_acc": float(np.mean(v["acc"])),
                           "mean_flip": float(np.mean(v["flip"]))}
                       for m, v in agg.items() if v["acc"]}
    print("\nmean over datasets:")
    for m, v in out["_summary"].items():
        print(f"  {m:18s} acc {v['mean_acc']:.1%}  in-box flip rate {v['mean_flip']:.1%}")
    cov = [v["cert_coverage"] for v in
           (out["datasets"][d].get("Ours", {}) for d in out["datasets"])
           if v.get("cert_coverage") is not None]
    if cov:
        print(f"  Ours certifies {np.mean(cov):.1%} of samples; "
              f"baselines certify nothing.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
