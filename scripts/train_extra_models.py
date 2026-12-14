"""Train NAMs for the two fresh datasets of the pre-registered replication.

protocol_mar.json (part B) fixes the datasets and the non-degeneracy rule but not the
training settings. The canonical settings (batch 256, 100 epochs) took over ten
minutes per epoch on covertype because the TV regulariser loops over the feature
networks per batch, so these models use batch 2048 and 30 epochs; everything else is
the canonical recipe. Recorded in models/extra/training_log.json.

Usage: python3 -u scripts/train_extra_models.py --dataset covertype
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--out-dir", default="models/extra")
    args = ap.parse_args()
    torch.set_num_threads(4)
    info = DATASET_LOADERS[args.dataset](test_size=0.2, random_state=42)
    torch.manual_seed(0)
    np.random.seed(0)
    t0 = time.time()
    _, acc = train_identifiable_nam(info, epochs=args.epochs, batch_size=args.batch_size,
                                    tv_weight=0.001, save_dir=args.out_dir)
    log = Path(args.out_dir) / f"training_log_{args.dataset}.json"
    rec = {"test_accuracy": float(acc), "seconds": round(time.time() - t0, 1),
           "epochs": args.epochs, "batch_size": args.batch_size, "seed": 0,
           "n_train": len(info.X_train), "d": info.num_features}
    log.write_text(json.dumps(rec, indent=1) + "\n")
    print(args.dataset, rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
