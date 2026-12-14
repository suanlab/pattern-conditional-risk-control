"""Figure 2: what the guarantee costs when the mask model is unknown, and when
it is unobtainable at all.

(a) Prop. U3. Calibrating only under MCAR breaks the budget on 3/9 datasets once
    the deployment mechanism is self-masking MNAR. Calibrating over the family
    fixes that on every dataset and lands within 1.3pp of the oracle that knows
    the mechanism; the premium is paid in MCAR coverage.
(b) Prop. U2. Below n = ln(1/delta)/ln(1/(1-alpha)) calibration points no
    configuration is selectable even with zero observed errors, so small
    datasets cannot buy a small alpha at any price.

Inputs: results/u1_robust_mnar.json
Output: paper/figures/fig_u1_robust.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9a94", "#dededa"
DELTA = 0.05
# calibration-half sizes actually available per dataset (n_test // 2)
N_CAL = {"adult": 4884, "spambase": 460, "heart_disease": 30, "credit": 100,
         "breast_cancer": 57, "diabetes": 77, "phoneme": 540, "ilpd": 58,
         "cylinder_bands": 54}


from pathlib import Path as _P


def _load(name):
    """Prefer the confirmatory artifacts so figures and prose cannot disagree."""
    c = _P("results/confirmatory") / name
    return json.load(open(c if c.exists() else _P("results") / name))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=7.5, length=3, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)


def main():
    blob = _load("u1_robust_mnar_unsplit.json")   # per-mechanism rule at level delta (Prop. 5)
    # _summary averages each arm over the datasets where that arm is feasible, so
    # naive/oracle land on n=9 and robust on n=8 -- the same unmatched-population
    # defect the text fixed and the figure kept. Recompute on the matched set.
    dsets = blob["datasets"]
    common = [n for n, v in dsets.items()
              if v["mcar"].get("robust") and v["extreme"].get("robust")]
    rob = {s: {m: {"mean_cov": float(np.mean([dsets[n][m][s]["cov"] for n in common])),
                   "violations": int(sum(dsets[n][m][s]["violation"] for n in common)),
                   "n": len(common)}
               for m in ("mcar", "extreme")}
           for s in ("naive", "oracle", "robust")}
    n_dropped = len(dsets) - len(common)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    plt.subplots_adjust(left=0.085, right=0.985, top=0.85, bottom=0.19, wspace=0.34)

    # ---- (a) cost of not knowing the mechanism ----
    ax = axes[0]; style(ax)
    strat = ["naive", "oracle", "robust"]
    labels = ["naive\n(MCAR only)", "oracle\n(knows mech.)", "robust\n(mechanism family)"]
    x = np.arange(3); w = 0.36
    for off, mech, color, name in ((-w / 2, "mcar", BLUE, "deploy MCAR"),
                                   (w / 2, "extreme", ORANGE, "deploy MNAR")):
        cov = [rob[s][mech]["mean_cov"] for s in strat]
        ax.bar(x + off, cov, w, color=color, edgecolor="white", linewidth=1.2,
               label=name, zorder=3)
        for xi, c, s in zip(x + off, cov, strat):
            v = rob[s][mech]["violations"]; n = rob[s][mech]["n"]
            ax.text(xi, c + 0.012, f"{c:.0%}", ha="center", fontsize=6.9,
                    color=INK2)
            if v:
                ax.text(xi, c / 2, f"{v}/{n}\nover\nbudget", ha="center",
                        va="center", fontsize=5.6, color="white",
                        fontweight="bold", linespacing=1.15)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.4, color=INK2)
    ax.set_ylabel("certification coverage", fontsize=8, color=INK2)
    ax.set_ylim(0, 1.25)   # headroom so the legend clears the bar labels
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])   # coverage cannot exceed 100%
    ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0%}")
    ax.set_title("(a)  the price of not knowing the mask model", fontsize=8.5,
                 color=INK, loc="left", pad=7)
    leg = ax.legend(fontsize=6.9, loc="upper right", frameon=True, framealpha=0.96,
                    edgecolor=GRID, borderpad=0.4, handletextpad=0.5)
    leg.get_frame().set_linewidth(0.6)

    # ---- (b) feasibility floor ----
    ax = axes[1]; style(ax)
    a = np.linspace(0.004, 0.30, 400)
    n_req = np.log(1 / DELTA) / np.log(1 / (1 - a))
    ax.fill_between(a, 1, n_req, color=ORANGE, alpha=0.10, lw=0, zorder=1)
    ax.plot(a, n_req, "-", color=ORANGE, lw=1.8, zorder=4,
            label=r"$n=\ln(1/\delta)/\ln\frac{1}{1-\alpha}$")
    ax.set_yscale("log"); ax.set_xscale("log")
    # each dataset sits on the curve at the smallest alpha its n can support,
    # alpha_min = 1 - delta^(1/n); reading right from a point gives its budget floor
    pts = {k: (1.0 - DELTA ** (1.0 / v), v) for k, v in N_CAL.items()}
    ax.plot([a for a, _ in pts.values()], [n for _, n in pts.values()], "o",
            color=BLUE, ms=4.6, mec="white", mew=0.8, zorder=6)
    for nm, key, dx, dy in (("heart (n=30)", "heart_disease", -6, -13),
                            ("credit (100)", "credit", 6, 4),
                            ("spambase (460)", "spambase", 6, 3),
                            ("adult (4884)", "adult", 7, 0)):
        a_, n_ = pts[key]
        ax.annotate(nm, xy=(a_, n_), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.6, color=INK2,
                    ha="right" if dx < 0 else "left", va="center")
    ax.text(0.105, 4.2, "infeasible: no τ selectable\neven with 0 errors",
            fontsize=7.0, color=ORANGE, ha="center", linespacing=1.3)
    ax.set_xlabel(r"risk budget  $\alpha$", fontsize=8, color=INK2)
    ax.set_ylabel(r"calibration points  $n$", fontsize=8, color=INK2)
    ax.set_title(r"(b)  small data cannot buy a small $\alpha$", fontsize=8.5,
                 color=INK, loc="left", pad=7)
    ax.set_xlim(0.005, 0.30); ax.set_ylim(1.5, 9000)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_xticklabels(["0.01", "0.02", "0.05", "0.10", "0.20"])
    leg = ax.legend(fontsize=7.0, loc="upper right", frameon=True, framealpha=0.96,
                    edgecolor=GRID, borderpad=0.4)
    leg.get_frame().set_linewidth(0.6)

    out = Path("paper/figures"); out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_u1_robust.{ext}", dpi=220, bbox_inches="tight",
                    facecolor="white")
    print(f"saved -> {out}/fig_u1_robust.pdf|.png")


if __name__ == "__main__":
    main()
