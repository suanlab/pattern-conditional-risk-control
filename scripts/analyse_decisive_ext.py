"""Exploratory re-analysis requested by review, on all six models.

Three aggregation changes relative to the pre-registered analysis, each asked for
by an audit, and two added arms:
  * cells are defined by the actual number of missing features k, so a dataset
    whose rates round to the same k (phoneme: k = 1 at 10% and 30%) is counted once;
  * a seed on which a method selects nothing counts as zero coverage (it always
    abstains), instead of being dropped from that method's mean;
  * a common-cell variant uses only the alpha = 0.10 cells at 30% and 50% missing,
    feasible for every dataset;
  * contain_quantile: containment walk on the SAME quantile family as the risk box;
  * margin_asym: asymmetric per-feature margin rule, no set over inputs.
This is post hoc and labelled as such; it does not replace the pre-registered result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

C = Path("results/confirmatory")
SEEDS = 5
SETFREE_OLD = ["margin_global", "margin_adaptive"]
SETFREE_ALL = ["margin_global", "margin_adaptive", "margin_asym"]


def cov0(v):
    """Coverage with infeasible seeds counted as always-abstain."""
    return 0.0 if v["cov"] is None else v["cov"] * v["feasible_seeds"] / SEEDS


def per_dataset(res, A, Bs, cells_fn):
    out = {}
    for name in next(iter(res["cells"].values())):
        seen, gains = set(), []
        for c, block in res["cells"].items():
            v = block[name]
            rate, alpha = float(c[1:5]), float(c.split("_a")[1])
            if not cells_fn(rate, alpha):
                continue
            key = (v["k_missing"], alpha)           # one cell per actual k
            if key in seen:
                continue
            seen.add(key)
            if v[A]["feasible_seeds"] == 0 and all(v[b]["feasible_seeds"] == 0 for b in Bs):
                continue                              # nothing selectable by anyone
            gains.append(100 * (cov0(v[A]) - max(cov0(v[b]) for b in Bs)))
        if gains:
            out[name] = float(np.mean(gains))
    return out


def summarise(g):
    x = np.array(list(g.values())); nz = x[x != 0]
    p = binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else 1.0
    return x.mean(), int((x > 0).sum()), int((x < 0).sum()), p


def main() -> int:
    global C
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(C))
    C = Path(ap.parse_args().dir)
    canon = C / "u1_decisive_ext_counts.json"      # the canonical rerun with per-seed counts
    if not canon.exists():
        canon = C / "u1_decisive_ext.json"
    runs = {"canonical": json.loads(canon.read_text())}
    for s in range(SEEDS):
        runs[f"s{s}"] = json.loads((C / f"u1_decisive_ext_seed{s}.json").read_text())
    binding = lambda r, a: r >= 0.30 or a <= 0.05
    common = lambda r, a: a == 0.10 and r >= 0.30
    comps = [
        ("risk box - containment (symmetric, as in paper)", "quantile_free", ["contain_walk"]),
        ("risk box - containment (same quantile family)", "quantile_free", ["contain_quantile"]),
        ("risk box - best of old set-free (global, adaptive)", "quantile_free", SETFREE_OLD),
        ("risk box - best of all set-free (+ asymmetric)", "quantile_free", SETFREE_ALL),
        ("risk box - asymmetric margin alone", "quantile_free", ["margin_asym"]),
        ("floored box - best of all set-free", "quantile_floor", SETFREE_ALL),
    ]
    report = {}
    for label, A, Bs in comps:
        for cname, fn in (("binding, k-cells", binding), ("common cells", common)):
            rows = {m: summarise(per_dataset(r, A, Bs, fn)) for m, r in runs.items()}
            means = [v[0] for v in rows.values()]
            print(f"{label:52s} [{cname:16s}] canonical {rows['canonical'][0]:+6.2f} "
                  f"(W{rows['canonical'][1]}/L{rows['canonical'][2]}, p={rows['canonical'][3]:.3f}) | "
                  f"six models {min(means):+6.2f}..{max(means):+6.2f}, "
                  f"retrained mean {np.mean(means[1:]):+6.2f}")
            report[f"{label} | {cname}"] = {m: {"mean": v[0], "wins": v[1], "losses": v[2], "sign_p": v[3]}
                                           for m, v in rows.items()}
    Path(C / "u1_decisive_ext_summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print("saved -> results/confirmatory/u1_decisive_ext_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
