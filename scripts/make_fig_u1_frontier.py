"""Figure 1: the certificate operating frontier.

Three panels, one story:
  (a) The default box is an arbitrary point that spends almost none of the budget.
      The frontier through it is a real curve, and every point on it now carries
      a finite-sample guarantee.
  (b) Coverage is bought with robustness radius, not for free. A radius floor
      lets the user pick where to sit; the guarantee is unchanged.
  (c) The guarantee is conditional on the mask mechanism: calibrate under MCAR,
      deploy under self-masking MNAR, and the budget breaks on 4/9 datasets
      (confirmatory; the exploratory 3-seed run showed 2/9).

Inputs: results/u1_pilot.json, results/u1_stress.json
Output: paper/figures/fig_u1_frontier.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Validated categorical slots 1-3 (all-pairs safe in light mode).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9a94"
GRID = "#dededa"
ALPHA_BUDGET = 0.10

DATASETS = ["adult", "spambase", "heart_disease", "credit", "breast_cancer",
            "diabetes", "phoneme", "ilpd", "cylinder_bands"]
SHORT = {"adult": "adult", "spambase": "spambase", "heart_disease": "heart",
         "credit": "credit", "breast_cancer": "breast", "diabetes": "diabetes",
         "phoneme": "phoneme", "ilpd": "ilpd", "cylinder_bands": "cylinder"}


from pathlib import Path as _P


def _load(name):
    """Prefer the confirmatory artifacts so figures and prose cannot disagree."""
    c = _P("results/confirmatory") / name
    return json.load(open(c if c.exists() else _P("results") / name))


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=7.5, length=3, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)


def main():
    pilot = _load("u1_pilot.json")
    stress = _load("u1_stress.json")

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.05))
    plt.subplots_adjust(left=0.055, right=0.995, top=0.86, bottom=0.20, wspace=0.30)

    # ---------------- (a) frontier, all nine datasets ----------------
    # This panel used to plot credit at seed 0 while the paragraph beside it made
    # nine-dataset claims, and credit is one of the datasets whose default-box
    # risk is exactly zero -- the most flattering cell available. It now shows
    # every dataset's curve plus their mean, from the multiseed artifact.
    ax = axes[0]; style(ax)
    cm = _load("u1_curve_multiseed.json")
    taus = [float(x) for x in cm["_taus"]]
    i0 = taus.index(0.10)
    curves = []
    for nm, v in cm["datasets"].items():
        r = np.array([v["curve"][str(t)]["mean_risk"] for t in taus])
        c = np.array([v["curve"][str(t)]["mean_cov"] for t in taus])
        curves.append((r, c))
        ax.plot(r, c, "-", color=MUTED, lw=0.7, alpha=0.55, zorder=2)
        ax.plot(r[i0], c[i0], "o", color=ORANGE, ms=2.8, alpha=0.8, zorder=3)
    R = np.array([c[0] for c in curves]).mean(axis=0)
    Cv = np.array([c[1] for c in curves]).mean(axis=0)
    ax.plot(R, Cv, "-", color=BLUE, lw=1.9, zorder=4)
    ax.plot(R, Cv, "o", color=BLUE, ms=3.4, mec="white", mew=0.7, zorder=5)
    ax.axvline(ALPHA_BUDGET, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.plot(R[i0], Cv[i0], "s", color=ORANGE, ms=7.5, mec="white", mew=1.0, zorder=6)

    worst = max(c[0][i0] for c in curves)
    y_br = 0.545
    ax.annotate("", xy=(worst, y_br), xytext=(ALPHA_BUDGET, y_br),
                arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.1,
                                shrinkA=0, shrinkB=0))
    ax.text(ALPHA_BUDGET - 0.003, y_br + 0.013,
            f"≥{np.floor(1000 * (1 - worst / ALPHA_BUDGET)) / 10:.1f}% of budget unused\non every dataset",   # floored: 94.81% must not print as 95%
            fontsize=7.0, color=ORANGE, ha="right", va="bottom", style="italic",
            linespacing=1.3)
    # This sat at x=0.032 and printed straight over the "widest box" label on
    # the leftmost point of the mean curve, making both unreadable in the PDF.
    ax.annotate("Q10–Q90 default\narbitrary, no guarantee",
                xy=(R[i0], Cv[i0]), xytext=(0.060, 0.655),
                fontsize=7.2, color=INK, linespacing=1.3, ha="left",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8,
                                shrinkA=2, shrinkB=5))
    ax.text(ALPHA_BUDGET - 0.0035, 1.005, "budget α", fontsize=7.2, color=INK2,
            ha="right", va="top", rotation=90)
    # below the orange budget arrow (y = 0.545), which it used to overlap
    ax.text(0.004, 0.508, f"thin lines: {len(curves)} datasets", fontsize=6.8, color=MUTED)
    ax.annotate("widest box, ρ=1.0", xy=(R[0], Cv[0]), xytext=(11, 4),
                textcoords="offset points", fontsize=6.8, color=MUTED, va="center")
    ax.set_xlabel("realized certificate risk  P(certified ∧ flip)", fontsize=8, color=INK2)
    ax.set_ylabel("certification coverage", fontsize=8, color=INK2)
    ax.set_title("(a)  the frontier the default sits on", fontsize=8.5,
                 color=INK, loc="left", pad=7)
    ax.set_xlim(-0.010, 0.122)
    ax.set_ylim(0.50, 1.05)
    ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0%}")

    # ---------------- (b) coverage is bought with radius ----------------
    ax = axes[1]; style(ax)
    # x ordered so the radius floor decreases left to right: the trade reads directly.
    conds = ["ρ ≥ 0.8", "ρ ≥ 0.5", "no floor\n(ρ→0.2)"]
    base = pilot["by_alpha"]["0.1"]["datasets"]
    s08 = stress["settings"]["(b) radius floor rho>=0.8"]["datasets"]
    s05 = stress["settings"]["(b) radius floor rho>=0.5"]["datasets"]
    s00 = stress["settings"]["A0 baseline (matched MCAR)"]["datasets"]
    rows, defaults = [], []
    for d in DATASETS:
        if d in base and d in s08 and d in s05 and d in s00:
            rows.append([s08[d]["eval_cov"], s05[d]["eval_cov"], s00[d]["eval_cov"]])
            defaults.append(base[d]["mean_cov_baseline"])
    rows, defaults = np.array(rows), np.array(defaults)
    x = np.arange(3)
    for r in rows:
        ax.plot(x, r, "-", color=MUTED, lw=0.7, alpha=0.5, zorder=2)
    m = rows.mean(axis=0)
    ax.plot(x, m, "-", color=BLUE, lw=2.0, zorder=4)
    ax.plot(x, m, "o", color=BLUE, ms=5.5, mec="white", mew=1.0, zorder=5)
    for xi, mi in zip(x, m):
        dy = -15 if xi == 0 else 9          # first point sits under the default line
        ax.annotate(f"{mi:.0%}", xy=(xi, mi), xytext=(0, dy), textcoords="offset points",
                    ha="center", fontsize=7.4, color=BLUE, fontweight="bold")
    dm = defaults.mean()
    ax.axhline(dm, color=ORANGE, lw=1.1, ls=(0, (4, 3)), zorder=3)
    ax.text(2.42, dm - 0.018, f"Q10–Q90 default ({dm:.0%})", fontsize=7.0,
            color=ORANGE, ha="right", va="top")
    ax.text(0.02, 0.60, "thin lines: 9 datasets", fontsize=6.8, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=7.4, color=INK2)
    ax.set_xlim(-0.28, 2.45)
    ax.set_ylabel("certification coverage", fontsize=8, color=INK2)
    ax.set_xlabel("robustness radius floor  ρ", fontsize=8, color=INK2)
    ax.set_title("(b)  coverage is bought with radius", fontsize=8.5,
                 color=INK, loc="left", pad=7)
    ax.set_ylim(0.55, 1.06)
    ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0%}")

    # ---------------- (c) the guarantee is conditional on the mask ----------------
    ax = axes[2]; style(ax)
    a0 = stress["settings"]["A0 baseline (matched MCAR)"]["datasets"]
    sh = stress["settings"]["(a) P3 shift: calibrate MCAR -> test MNAR"]["datasets"]
    mn = stress["settings"]["(a) matched MNAR (theorem should hold)"]["datasets"]
    names = [d for d in DATASETS if d in a0 and d in sh and d in mn]
    y = np.arange(len(names))
    ax.axvline(ALPHA_BUDGET, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.axvspan(ALPHA_BUDGET, 0.175, color=ORANGE, alpha=0.07, lw=0, zorder=1)
    ax.plot([a0[d]["eval_risk"] for d in names], y, "o", color=BLUE, ms=5,
            mec="white", mew=0.8, label="calibrate MCAR → test MCAR", zorder=4)
    ax.plot([mn[d]["eval_risk"] for d in names], y, "^", color=AQUA, ms=5,
            mec="white", mew=0.8, label="calibrate MNAR → test MNAR", zorder=4)
    ax.plot([sh[d]["eval_risk"] for d in names], y, "s", color=ORANGE, ms=5,
            mec="white", mew=0.8, label="calibrate MCAR → test MNAR", zorder=5)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[d] for d in names], fontsize=7.4)
    ax.set_ylim(len(names) - 0.4, -3.35)   # headroom above the top row for the legend
    ax.text(ALPHA_BUDGET + 0.005, len(names) - 0.55, "α exceeded",
            fontsize=7.0, color=ORANGE, va="bottom")
    ax.set_xlabel("realized certificate risk", fontsize=8, color=INK2)
    ax.set_title("(c)  the guarantee needs the right mask model", fontsize=8.5,
                 color=INK, loc="left", pad=7)
    ax.set_xlim(-0.006, 0.178)
    leg = ax.legend(fontsize=6.6, loc="upper left", bbox_to_anchor=(0.0, 1.015), frameon=True, framealpha=0.96,
                    edgecolor=GRID, borderpad=0.45, handletextpad=0.4,
                    labelspacing=0.32)
    leg.get_frame().set_linewidth(0.6)

    out = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_u1_frontier.{ext}", dpi=220,
                    bbox_inches="tight", facecolor="white")
    print(f"saved -> {out}/fig_u1_frontier.pdf|.png")
    print("(b) mean coverage by condition: "
          f"{dict(zip(['rho>=.8', 'rho>=.5', 'no floor'], np.round(m, 3)))} "
          f"| Q10-Q90 default {dm:.3f}")


if __name__ == "__main__":
    main()
