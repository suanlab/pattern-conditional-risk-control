"""Decision rules of results/protocol_natural.json on the pre-registered datasets.

Usage: python3 scripts/eval_natural_prereg.py
Output: results/confirmatory/natural_prereg_decisions.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROTO = json.loads(Path("results/protocol_natural.json").read_text())
DEG = json.loads(Path("results/confirmatory/natural_degeneracy.json").read_text())


def main() -> int:
    rules, cell = PROTO["decision_rules"], "s{slope:.1f}_a{alpha:.2f}".format(**PROTO["primary_cell"])
    out = {"primary_cell": cell, "datasets": {}}
    for name in PROTO["datasets"]:
        if not DEG[name]["non_degenerate"]:
            out["datasets"][name] = {"included": False, "frac_decision_1": DEG[name]["frac_decision_1"]}
            continue
        r = json.loads(Path(f"results/confirmatory/u1_natural_{name}.json").read_text())["cells"][cell]
        out["datasets"][name] = {
            "included": True, "frac_decision_1": DEG[name]["frac_decision_1"],
            "n_pool": r["n_pool"], "n_patterns": len(r["true"]["violation_rate_per_pattern"]),
            "true_max": r["true"]["violation_rate_max"],
            "true_mean": float(np.mean(r["true"]["violation_rate_per_pattern"])),
            "naive_max": r["naive"]["violation_rate_max"],
            "marg_over": r["marginal"]["frac_patterns_truly_over_mean"],
            "cov_true": r["true"]["coverage"], "cov_naive": r["naive"]["coverage"],
        }
    inc = [v for v in out["datasets"].values() if v["included"]]
    out["P1"] = all(v["true_max"] <= rules["P1_true_max"] for v in inc)
    out["P2"] = sum(v["naive_max"] > rules["P2_naive_fail"] for v in inc) >= len(inc) / 2
    out["P3"] = all(v["marg_over"] > v["true_mean"] for v in inc)
    Path("results/confirmatory/natural_prereg_decisions.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
