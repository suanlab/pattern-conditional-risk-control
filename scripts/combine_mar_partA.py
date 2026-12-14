"""Part A decision rules (protocol_mar.json) over the pre-registered datasets plus the
contingent covertype.

Inputs:  results/confirmatory/u1_mar.json (phoneme, spambase, adult; pre-registered run)
         results/confirmatory/u1_mar_partA_covertype.json (covertype, models/extra)
         results/confirmatory/partB_degeneracy.json (which contingent datasets qualify)
Output:  results/confirmatory/u1_mar_partA_combined.json

Usage: python3 scripts/combine_mar_partA.py [--out PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

C = Path("results/confirmatory")
_spec = importlib.util.spec_from_file_location("mar", Path(__file__).parent / "run_u1_mar.py")
mar = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mar)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C / "u1_mar_partA_combined.json"))
    args = ap.parse_args()
    base = json.loads((C / "u1_mar.json").read_text())
    extra = json.loads((C / "u1_mar_partA_covertype.json").read_text())
    ok = {k for k, v in json.loads((C / "partB_degeneracy.json").read_text()).items() if v["non_degenerate"]}
    res = {"_protocol": base["_protocol"],
           "_note": "part A decision rules over the pre-registered datasets plus the contingent covertype "
                    "(diabetes130 excluded as degenerate)",
           "datasets": dict(base["datasets"])}
    for name, cells in extra["datasets"].items():
        if name in ok:
            res["datasets"][name] = cells
    mar.primary(res)
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
