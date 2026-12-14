"""Decision rules of results/protocol_natural_y.json and summary statistics.

Usage: python3 scripts/eval_natural_y.py
Output: results/confirmatory/natural_y_decisions.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

C = Path("results/confirmatory")
PROTO = json.loads(Path("results/protocol_natural_y.json").read_text())
LIM = 0.0707


def main() -> int:
    ds = list(PROTO["datasets"])
    e1 = {n: json.loads((C / f"u1_natural_y_{n}.json").read_text()) for n in ds}
    e2 = {n: json.loads((C / f"u1_natural_corr_{n}.json").read_text()) for n in ds}
    p = "s1.0_a0.10"
    out = {"exp1": {}, "exp2": {}}
    for n in ds:
        c = e1[n]["cells"][p]
        out["exp1"][n] = {a: {"viol_max": c[a]["violation_rate_max"], "coverage": c[a]["coverage"],
                              "abstain": c[a]["abstain_rate_mean"], "records": c[a]["records_used_mean"]}
                          for a in ("naive", "xo", "gamma", "full", "est_q95")}
        out["exp1"][n]["gamma_max"] = max(c["gamma_m"][1:])
        out["exp1"][n]["tipping_gamma"] = c["tipping_gamma"]
        out["exp1"][n]["marg_over"] = c["marginal"]["frac_patterns_truly_over_mean"]
    out["Y1"] = all(out["exp1"][n][a]["viol_max"] <= LIM for n in ds for a in ("gamma", "full"))
    out["Y2"] = any(out["exp1"][n]["xo"]["viol_max"] > 0.10 for n in ds)
    out["exp1_any_arm_violates_except_hmeq"] = sorted({n for n in ds if n != "hmeq" for k, c in e1[n]["cells"].items()
                                                      for a in ("naive", "xo", "gamma", "full", "est_q95") if c[a]["violation_rate_max"] > LIM})
    for al in ("a0.10", "a0.05"):
        rows = [(n, k, v) for n in ds for k, v in e2[n]["cells"][al].items()]
        out["exp2"][al] = {
            "n_patterns": len(rows),
            "corr_pattern_viol_max": max(v["corr_pattern"]["violation_rate"] for _, _, v in rows),
            "corr_pattern_cert_mean": float(np.mean([v["corr_pattern"]["certified"] for _, _, v in rows])),
            "agree_complete_cert_mean": float(np.mean([v["agree_complete"]["certified"] for _, _, v in rows])),
            "corr_complete_cert_mean": float(np.mean([v["corr_complete"]["certified"] for _, _, v in rows])),
            "agree_complete_corr_risk_over_alpha": sum(v["agree_complete"]["violation_rate"] > 0.5 for _, _, v in rows),
            "corr_complete_viol_over_lim": [f"{n}:{k}" for n, k, v in rows if v["corr_complete"]["violation_rate"] > LIM],
            "corr_pattern_cert_ge_40": [f"{n}:{k}" for n, k, v in rows if v["corr_pattern"]["certified"] >= 0.40],
            "per_pattern": {f"{n}:{k}": {a: v[a] for a in ("corr_pattern", "corr_complete", "agree_complete")} | {"n_pool": v["n_pool"]} for n, k, v in rows},
        }
    out["C1"] = out["exp2"]["a0.10"]["corr_pattern_viol_max"] <= LIM and all(
        v["corr_pattern"]["violation_rate"] <= LIM for n in ds for v in e2[n]["cells"]["a0.10"].values())
    (C / "natural_y_decisions.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "exp2"} | {"exp2": {al: {k: v for k, v in x.items() if k != "per_pattern"} for al, x in out["exp2"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
