"""Main table and figure of the rebuilt paper, from the decisive-experiment artifacts.

Inputs:  results/confirmatory/u1_decisive_ext.json (canonical model)
         results/confirmatory/u1_decisive_ext_seed{0..4}.json (retrained models)
         (the extended runs reproduce the pre-registered arms exactly and add the
         same-family containment walk and the asymmetric margin rule)
Outputs: paper/tables/decisive_table.tex, paper/figures/fig_decisive.{pdf,png}

Every cell averages over the datasets on which ALL arms have a selection, so the
arms are compared on the same datasets; the count is printed in the table.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = Path("results/confirmatory")
ARMS = ["quantile_free", "quantile_floor", "margin_global", "margin_adaptive", "margin_asym",
        "contain_walk", "contain_quantile"]
RATES, ALPHAS = [0.10, 0.30, 0.50], [0.10, 0.05, 0.02]
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a84"


COUNTS = None


def selective(res, key, names):
    if COUNTS is None or res is not COUNTS_SRC:
        return float("nan")
    vals = []
    for n in names:
        cs = COUNTS["cells"][key][n]["quantile_free"].get("counts_per_seed") or []
        e = sum(c[2] for c in cs); a = sum(c[1] for c in cs)
        if a > 0:
            vals.append(e / a)
    return float(np.mean(vals)) if vals else float("nan")


COUNTS_SRC = None


def cell_means(res, rate, alpha):
    key = f"r{rate:.2f}_a{alpha:.2f}"
    rows = [v for v in res["cells"][key].values() if all(v[a]["cov"] is not None for a in ARMS)]
    if not rows:
        return None
    m = lambda f: 100 * float(np.mean([f(v) for v in rows]))
    return {"n": len(rows),
            "box": m(lambda v: v["quantile_free"]["cov"]),
            "setfree": m(lambda v: max(v["margin_global"]["cov"], v["margin_adaptive"]["cov"],
                                       v["margin_asym"]["cov"])),
            "contain": m(lambda v: v["contain_quantile"]["cov"]),
            "contain_sym": m(lambda v: v["contain_walk"]["cov"]),
            "floor": m(lambda v: v["quantile_floor"]["cov"]),
            "rho": float(np.mean([v["quantile_free"]["rho"] for v in rows])),
            # realised selective risk of the risk box, from per-seed counts: wrong / certified,
            # pooled over the seeds of a dataset, then averaged over datasets (NaN if the
            # counts artifact is absent -- never the old max-risk / mean-coverage proxy)
            "S": selective(res, key, [n for n, v in res["cells"][key].items()
                                      if all(v[a]["cov"] is not None for a in ARMS)])}


def main() -> int:
    Path("paper/figures").mkdir(parents=True, exist_ok=True)
    global COUNTS, COUNTS_SRC
    canon = json.loads((C / "u1_decisive_ext.json").read_text())
    cf = C / "u1_decisive_ext_counts.json"
    if cf.exists():
        COUNTS = json.loads(cf.read_text())
        # the counts rerun must reproduce the canonical run exactly
        for key, blk in canon["cells"].items():
            for n, v in blk.items():
                for a in ARMS:
                    if v[a]["cov"] is not None:
                        assert abs(COUNTS["cells"][key][n][a]["cov"] - v[a]["cov"]) < 1e-12, (key, n, a)
        COUNTS_SRC = canon
    reps = [json.loads((C / f"u1_decisive_ext_seed{s}.json").read_text()) for s in range(5)]
    allm = [canon] + reps

    lines = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{rr r rrrrr rr}", r"\toprule",
             r"missing & $\alpha$ & \#ds & risk box & best set-free & contain. (quantile) & contain. (symmetric) & box, $\rho\ge0.5$ & $\bar\rho$ & $S$ \\",
             r"\midrule"]
    for rate in RATES:
        for alpha in ALPHAS:
            c = cell_means(canon, rate, alpha)
            if c is None:
                continue
            lines.append(f"{int(rate*100)}\\% & {alpha:.2f} & {c['n']} & {c['box']:.1f} & "
                         f"{c['setfree']:.1f} & {c['contain']:.1f} & {c['contain_sym']:.1f} & {c['floor']:.1f} & {c['rho']:.2f} & {c['S']:.3f} \\\\")
        if rate != RATES[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path("paper/tables/decisive_table.tex").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9), sharey=True)
    plt.subplots_adjust(left=0.065, right=0.99, top=0.84, bottom=0.2, wspace=0.08)
    series = [("box", "risk-calibrated box", BLUE, "o"), ("setfree", "best set-free rule", GREY, "s"),
              ("floor", "risk box, $\\rho\\geq0.5$", ORANGE, "^"), ("contain", "containment-calibrated box (same family)", AQUA, "D")]
    for ax, alpha in zip(axes, ALPHAS):
        for key, lab, col, mk in series:
            mean, lo, hi = [], [], []
            for rate in RATES:
                vals = [cell_means(r, rate, alpha)[key] for r in allm if cell_means(r, rate, alpha)]
                mean.append(np.mean(vals)); lo.append(np.min(vals)); hi.append(np.max(vals))
            x = [100 * r for r in RATES]
            ax.plot(x, mean, marker=mk, color=col, lw=1.8, ms=5, label=lab)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        n = cell_means(canon, 0.10, alpha)["n"]
        ax.set_title(f"$\\alpha = {alpha:.2f}$   ({n} datasets feasible for every arm)", fontsize=8.5)
        ax.set_xticks([10, 30, 50]); ax.set_xlabel("features missing (%)", fontsize=8.5)
        ax.grid(True, color="#e2e2de", lw=0.6); ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("certified fraction (%)", fontsize=8.5)
    axes[0].legend(fontsize=7.2, loc="lower left", frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(f"paper/figures/fig_decisive.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print(Path("paper/tables/decisive_table.tex").read_text())
    print("saved -> paper/figures/fig_decisive.pdf|.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
