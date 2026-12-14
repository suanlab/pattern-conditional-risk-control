"""Train the per-dataset checkpoints the confirmatory pipeline consumes.

An audit noted that no pipeline step produced `models/identifiable_nam_*.pt`:
every experiment did `if not ckpt.exists(): return None`, so a fresh clone got a
silent per-dataset skip rather than an error. This closes that gap.

Honesty note. The shipped canonical checkpoints were trained before this script
existed and their training seed was not recorded, so re-running here produces
*different* weights. They are statistically equivalent, not identical: the
model-seed study (Sec. 6) retrains all nine datasets five times and finds the
guarantee holds throughout, coverage moving by up to 2.9pp of standard deviation.
To reproduce the paper's exact numbers, use the shipped checkpoints; to check that
the conclusions do not depend on them, use this script and expect coverage to move
within that band.

Usage:
    python3 -u scripts/train_canonical_models.py --out-dir models/retrained
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.train_identifiable import train_identifiable_nam  # noqa: E402

DATASETS = ["adult", "spambase", "heart_disease", "credit", "breast_cancer",
            "diabetes", "phoneme", "ilpd", "cylinder_bands"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--out-dir", default="models/retrained")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--tv-weight", type=float, default=0.001)
    ap.add_argument("--force", action="store_true",
                    help="overwrite models/ in place (the pipeline's default path)")
    args = ap.parse_args()

    out = Path("models") if args.force else Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.force:
        print("WARNING: --force overwrites the shipped canonical checkpoints; the "
              "paper's exact numbers will no longer reproduce.")

    rec = {"_seed": args.seed, "_epochs": args.epochs, "_tv_weight": args.tv_weight,
           "_note": "retrained checkpoints differ from the shipped canonical ones; "
                    "see the docstring", "datasets": {}}
    print(f"{'dataset':16s} {'n_train':>8s} {'d':>4s} {'test acc':>9s} {'sec':>7s}")
    print("-" * 50)
    for name in args.datasets:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        t0 = time.time()
        _, acc = train_identifiable_nam(info, epochs=args.epochs,
                                        tv_weight=args.tv_weight,
                                        save_dir=str(out))
        dt = time.time() - t0
        rec["datasets"][name] = {"test_accuracy": float(acc), "seconds": round(dt, 1),
                                 "n_train": len(info.X_train),
                                 "d": info.num_features}
        print(f"{name:16s} {len(info.X_train):8d} {info.num_features:4d} "
              f"{acc:9.4f} {dt:7.1f}")

    p = out / "training_log.json"
    p.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\n{len(rec['datasets'])} checkpoints -> {out}/  (log: {p})")
    return 0


if __name__ == "__main__":
    main()
