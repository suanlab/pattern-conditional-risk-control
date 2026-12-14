"""Contingent non-degeneracy rule of protocol_mar.json for the fresh datasets.

A newly trained NAM (models/extra) is used only if the fraction of held-out records
whose full-information decision is 1 lies in [0.05, 0.95].

Usage: python3 scripts/check_partB_degeneracy.py [--out PATH]
Output: results/confirmatory/partB_degeneracy.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("pat", Path(__file__).parent / "run_u1_pattern.py")
pat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pat)
dec = pat.dec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["covertype", "diabetes130"])
    ap.add_argument("--out", default="results/confirmatory/partB_degeneracy.json")
    args = ap.parse_args()
    dec.CKPT_DIR = "models/extra"
    res = {}
    for name in args.datasets:
        P = dec.prep(name)
        frac = float((P["ref"] == 1).mean())
        res[name] = {"frac_decision_1": frac, "non_degenerate": 0.05 <= frac <= 0.95}
        print(name, res[name], flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
