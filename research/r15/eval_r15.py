"""Apply the decision rules of protocol_r15.json to the round-15 outputs.

Usage: python3 research/r15/eval_r15.py   (writes research/r15/r15_decisions.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

H = Path(__file__).parent
PR = json.loads((H / "protocol_r15.json").read_text())
LIM = PR["common"]["validity_threshold"]
load = lambda p: json.loads(p.read_text()) if p.exists() else None  # noqa: E731


def merge(set_):
    out = {}
    for f in sorted((H / ("parts_exact" if (H / "parts_exact").exists() else "parts")).glob(f"e14_{set_}_*.json")):
        out.update(json.loads(f.read_text()))
    return out


T1 = {s: json.loads((H.parents[0] / f"breakthrough/t1/t1_{s}.json").read_text()) for s in ("primary", "canonical")}


def repro_ok(set_, n, key, c):
    """T1 arms recomputed: violation rates equal, certified fractions within 1e-12 (summation order)."""
    st = T1[set_].get(n, {}).get(key)
    return bool(st) and all(abs(c[a]["cert"] - st[a]["cert"]) < 1e-12 and c[a]["viol_max"] == st[a]["viol_max"]
                            and c[a]["abstain"] == st[a]["abstain"] for a in ("box", "cmean", "cavg", "cond"))


def e1(r, names, set_="primary"):
    g_box, g_best, v_ok, rows, repro = {}, {}, True, {}, True
    for n in names:
        cs = r.get(n, {})
        if not cs:
            continue
        g_box[n] = 100 * float(np.mean([c["cbox"]["cert"] - c["box"]["cert"] for c in cs.values()]))
        g_best[n] = 100 * float(np.mean([c["cbox"]["cert"] - max(c[a]["cert"] for a in ("cmean", "cavg", "cond")) for c in cs.values()]))
        v_ok &= all(c["cbox"]["viol_max"] <= LIM for c in cs.values())
        repro &= all(repro_ok(set_, n, k_, c) for k_, c in cs.items())
        rows[n] = {a: 100 * float(np.mean([c[a]["cert"] for c in cs.values()])) for a in ("box", "mbox", "cbox", "cond", "cmean", "cavg")}
        rows[n].update({f"contain_{a}": 100 * float(np.mean([c[a]["containment"] for c in cs.values() if c[a]["containment"] is not None] or [np.nan]))
                        for a in ("box", "mbox", "cbox")})
        rows[n]["cbox_viol_max"] = 100 * max(c["cbox"]["viol_max"] for c in cs.values())
        rows[n]["grid_error_max"] = max(c["grid_error_max"] for c in cs.values())
    return g_box, g_best, v_ok, rows, repro


def main() -> int:
    dec = {}
    prim, can = merge("primary"), merge("canonical")
    P4 = PR["E1_conditional_box"]["datasets_primary"]
    gb, gbest, vok, rows, rep = e1(prim, P4)
    if len(gb) == 4:
        dec["E1"] = {"C1": bool(np.mean(list(gb.values())) >= 2.9 and sum(v > 0 for v in gb.values()) >= 3),
                     "C1_mean": float(np.mean(list(gb.values()))), "C1_per_dataset": gb,
                     "C2": bool(np.mean(list(gbest.values())) >= -1.0), "C2_mean": float(np.mean(list(gbest.values()))),
                     "C2_per_dataset": gbest, "V": bool(vok), "reproduction_primary": rep, "rows_primary": rows}
    if can:
        gb9, gbest9, vok9, rows9, rep9 = e1(can, list(can), "canonical")
        dec["E1_secondary"] = {"cbox_minus_box_mean": float(np.mean(list(gb9.values()))), "per_dataset": gb9,
                               "cbox_minus_best_conditional_mean": float(np.mean(list(gbest9.values()))),
                               "per_dataset_best": gbest9, "cbox_valid_all": bool(vok9), "reproduction": rep9, "rows": rows9}
    # E4
    for tag, r, names in (("E4", prim, P4), ("E4_secondary", can, list(can))):
        if not r or (tag == "E4" and len(r) < 4):
            continue
        out = {}
        for a in ("box", "cond", "cavg"):
            cells = [c[a] for n in names for c in r.get(n, {}).values()]
            out[a] = {"selective_viol_max": max(c["selective_walk"]["selective_viol_max"] for c in cells),
                      "SR1_holds": all(c["selective_walk"]["selective_viol_max"] <= LIM for c in cells),
                      "cert_selective_mean": 100 * float(np.mean([c["selective_walk"]["cert"] for c in cells])),
                      "cert_joint_mean": 100 * float(np.mean([c["cert"] for c in cells])),
                      "joint_walk_selective_viol_max": max(c["joint_walk_selective_viol_max"] for c in cells),
                      "abstain_selective_mean": 100 * float(np.mean([c["selective_walk"]["abstain"] for c in cells]))}
        if tag == "E4":
            out["SR1"] = all(out[a]["SR1_holds"] for a in ("box", "cond", "cavg"))
        dec[tag] = out
    # E2
    e2 = {d: load(H / f"e2_yincl_{d}.json") for d in PR["E2_y_inclusive_ratio"]["datasets"]}
    if all(e2.values()):
        c = {d: r["cells"]["s1.0_a0.10"] for d, r in e2.items()}
        dec["E2"] = {"EY1": all(v["est_y"]["violation_rate_max"] <= LIM for v in c.values()),
                     "EY2": all(v["est_ay"]["violation_rate_max"] <= LIM for v in c.values()),
                     "reproduction": all(all(r["reproduction"].values()) for r in e2.values()),
                     "primary_cell": {d: {a: {"viol_max": v[a]["violation_rate_max"], "coverage": v[a]["coverage"],
                                              "abstain": v[a]["abstain_rate_mean"], "cond_viol_max": v[a]["conditional_violation_rate_max"]}
                                          for a in ("naive", "xo", "gamma", "full", "est_q95", "est_y", "est_ay")} for d, v in c.items()}}
    # E3
    pe3 = PR["E3_self_masking"]
    e3 = {d: load(H / f"e3_selfmask_{d}.json") for d in pe3["datasets_primary"] + pe3["datasets_secondary"]}
    if all(e3[d] for d in pe3["datasets_primary"]):
        cells = {d: {k: v for k, v in e3[d]["cells"].items() if k.endswith("a0.10")} for d in pe3["datasets_primary"]}
        dec["E3"] = {"S1": all(v[a]["violation_rate_max"] <= LIM for cs in cells.values() for v in cs.values() for a in ("gamma", "full")),
                     "S2": any(v["xo"]["violation_rate_max"] > 0.10 for cs in cells.values() for v in cs.values()),
                     "table": {d: {k: {a: {"viol_max": v[a]["violation_rate_max"], "coverage": v[a]["coverage"],
                                           "abstain": v[a]["abstain_rate_mean"]} for a in ("naive", "xo", "gamma", "full", "est_q95")}
                                   for k, v in r["cells"].items()} for d, r in e3.items() if r}}
    # E5
    pe5 = PR["E5_aipw"]
    e5 = {d: load(H / f"e5_aipw_{d}.json") for d in pe5["datasets_primary"] + pe5["datasets_secondary"]}
    if all(e5[d] for d in pe5["datasets_primary"]):
        c = {d: r["cells"]["s1.0_a0.10"] for d, r in e5.items() if r}
        dec["E5"] = {"A1": all(c[d]["aipw"]["violation_rate_max"] <= LIM for d in pe5["datasets_primary"]),
                     "reproduction": all(all(r["reproduction"].values()) for r in e5.values() if r),
                     "A2_hmeq": {a: {"coverage": c["hmeq"][a]["coverage"], "viol_max": c["hmeq"][a]["violation_rate_max"],
                                     "abstain": c["hmeq"][a]["abstain_rate_mean"]} for a in ("naive", "true", "est_q95", "reg", "aipw")},
                     "all_cells": {d: {k: {a: {"viol_max": v[a]["violation_rate_max"], "coverage": v[a]["coverage"]}
                                           for a in ("naive", "true", "est_q95", "reg", "aipw")} for k, v in r["cells"].items()}
                                   for d, r in e5.items() if r}}
    (H / "r15_decisions.json").write_text(json.dumps(dec, indent=1) + "\n")
    for k, v in dec.items():
        print(k, {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
