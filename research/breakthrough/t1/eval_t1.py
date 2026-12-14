"""Decision rules of protocol_t1.json. Usage: python3 research/breakthrough/t1/eval_t1.py"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).parent
SETFREE, CONDRULES = ("margin_global", "margin_sd", "margin_asym"), ("cmean", "cavg")


def gains(res):
    out = {}
    for n, cells in res.items():
        g1 = [100 * (c["cond"]["cert"] - max(c[a]["cert"] for a in SETFREE)) for c in cells.values()]
        g2 = [100 * (c["cond"]["cert"] - max(c[a]["cert"] for a in CONDRULES)) for c in cells.values()]
        gb = [100 * (c["cond"]["cert"] - c["box"]["cert"]) for c in cells.values()]
        gc = [100 * (c["cmean"]["cert"] - max(c[a]["cert"] for a in SETFREE)) for c in cells.values()]
        out[n] = {"cells": len(cells), "vs_setfree": float(np.mean(g1)), "vs_condrule": float(np.mean(g2)), "vs_box": float(np.mean(gb)),
                  "cmean_vs_setfree": float(np.mean(gc)), "R2": float(np.mean([c["R2"] for c in cells.values()])),
                  "cond_viol_max": max(c["cond"]["viol_max"] for c in cells.values()),
                  "all_arms_viol_max": {a: max(c[a]["viol_max"] for c in cells.values()) for a in next(iter(cells.values())) if isinstance(next(iter(cells.values()))[a], dict)}}
    return out


res = {}
for s in ("primary", "canonical"):
    g = gains(json.loads((H / f"t1_{s}.json").read_text()))
    m = lambda k: float(np.mean([v[k] for v in g.values()]))  # noqa: E731
    pos = lambda k: sum(v[k] > 0 for v in g.values())  # noqa: E731
    res[s] = {"per_dataset": g, "mean_vs_setfree": m("vs_setfree"), "pos_vs_setfree": pos("vs_setfree"),
              "mean_vs_condrule": m("vs_condrule"), "pos_vs_condrule": pos("vs_condrule"), "mean_vs_box": m("vs_box"),
              "mean_cmean_vs_setfree": m("cmean_vs_setfree"), "n": len(g),
              "cond_viol_max": max(v["cond_viol_max"] for v in g.values())}
p = res["primary"]
res["H1"] = p["mean_vs_setfree"] >= 2.9 and p["pos_vs_setfree"] >= 3
res["H2"] = p["mean_vs_condrule"] >= 2.0 and p["pos_vs_condrule"] >= 3
res["V"] = p["cond_viol_max"] <= 0.0707
res["kill"] = p["mean_vs_condrule"] < 1.0
(H / "t1_decisions.json").write_text(json.dumps(res, indent=1) + "\n")
for s in ("primary", "canonical"):
    r = res[s]
    print(f"[{s}] n={r['n']}  cond-setfree {r['mean_vs_setfree']:+.2f} (pos {r['pos_vs_setfree']})  cond-condrule {r['mean_vs_condrule']:+.2f} (pos {r['pos_vs_condrule']})  cond-box {r['mean_vs_box']:+.2f}  cmean-setfree {r['mean_cmean_vs_setfree']:+.2f}  cond viol max {100*r['cond_viol_max']:.1f}%")
    for n, v in r["per_dataset"].items():
        print(f"   {n:15s} R2={v['R2']:.2f} vs_setfree {v['vs_setfree']:+6.2f} vs_condrule {v['vs_condrule']:+5.2f} vs_box {v['vs_box']:+6.2f} worst viol {max(v['all_arms_viol_max'].values())*100:.1f}%")
print("H1", res["H1"], "H2", res["H2"], "V", res["V"], "kill", res["kill"])
