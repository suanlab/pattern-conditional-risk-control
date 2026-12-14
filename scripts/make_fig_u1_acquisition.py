"""Figure 3: the certify-acquire-abstain loop and what acquisition policies buy.

(a) The operating loop, drawn rather than described: certify over the calibrated
    completion set, and when that fails acquire the widest-bound feature until it
    succeeds, otherwise abstain.
(b) Acquisitions needed to certify, per policy, against the exhaustive oracle.
    The point of the panel is that the safety-driven criterion is not beaten by
    the utility-driven ones -- including a learned dynamic feature-selection policy trained on
    our own model -- and that none of them reach the oracle.

Inputs: results/confirmatory/u1_acquisition.json, results/u1_learned_afa.json
Output: paper/figures/fig_u1_acquisition.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9a94", "#dededa"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=7.5, length=3, width=0.8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)


def box(ax, xy, w, h, text, fc, ec, fs=7.2, tc=INK):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                                fc=fc, ec=ec, lw=1.1, zorder=3))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=4, linespacing=1.3)


def arrow(ax, a, b, label=None, color=INK2, rad=0.0, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=1.0, zorder=3,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, fontsize=6.6,
                color=color, ha="center", va="center", zorder=4)


def main():
    acq = json.load(open("results/confirmatory/u1_acquisition.json"))
    lrn = None
    p = Path("results/u1_learned_afa.json")
    if p.exists():
        lrn = json.load(open(p))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7),
                             gridspec_kw={"width_ratios": [1.05, 1.0]})
    plt.subplots_adjust(left=0.02, right=0.985, top=0.88, bottom=0.22, wspace=0.20)

    # ---------------- (a) the loop ----------------
    ax = axes[0]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("(a)  certify — acquire — abstain", fontsize=8.5, color=INK,
                 loc="left", pad=7)
    box(ax, (0.03, 0.66), 0.35, 0.20, "partial input\n$x_O$, missing $M$", "#f7f7f5", GRID)
    box(ax, (0.03, 0.36), 0.35, 0.22,
        "certify over\ncalibrated set $U(\\hat\\tau)$", "#eaf2fc", BLUE)
    box(ax, (0.60, 0.62), 0.37, 0.20, "certified label", "#e8f6f0", AQUA)
    box(ax, (0.60, 0.30), 0.37, 0.20, "acquire widest-bound\nfeature, retry", "#fdeee7", ORANGE)
    box(ax, (0.60, 0.03), 0.37, 0.16, "abstain\n(budget spent)", "#f7f7f5", MUTED)
    arrow(ax, (0.205, 0.66), (0.205, 0.585))
    arrow(ax, (0.38, 0.50), (0.60, 0.72), "certified", ly=0.05, lx=-0.02)
    arrow(ax, (0.38, 0.45), (0.60, 0.40), "fails", ly=-0.045)
    arrow(ax, (0.785, 0.30), (0.785, 0.20))
    arrow(ax, (0.60, 0.40), (0.38, 0.47), color=ORANGE, rad=0.42)
    ax.text(0.49, 0.20, "loop until certified\nor budget spent", fontsize=6.6,
            color=ORANGE, ha="center", linespacing=1.3)
    # This panel used to assert that Theorem U1 covered the whole loop. It does
    # not -- acquisition enlarges the certified set, so the loop needs its own
    # calibration (Prop. loop). The figure printed the retracted claim for four
    # commits after the text retracted it, because nothing checks figure text.
    # Sits under the panel, not over it: at va="bottom" this block ran up into
    # the panel title and the first box.
    ax.text(0.0, -0.055, "The loop is covered only if the walk is calibrated on the LOOP "
                         "loss; the\none-shot certificate's calibration is unsound here "
                         "(8/45 dataset-seed cells over budget).",
            transform=ax.transAxes, fontsize=6.6, color=INK2, va="top",
            linespacing=1.35)

    # ---------------- (b) policies ----------------
    ax = axes[1]; style(ax)
    ds = acq["settings"]["uniform cost"]["datasets"]
    pol = ["random", "variance", "expcert", "greedy"]
    lbl = ["random", "variance\n(info)", "expcert\n(myopic opt)", "greedy\n(width)"]
    vals = [float(np.mean([v[p] for v in ds.values()])) for p in pol]
    colors = [MUTED, "#c9c9c2", "#a9c8ea", BLUE]
    if lrn and "_summary" in lrn:
        common = [d for d in lrn["datasets"] if d in ds]
        # The learned selector was run on 6 datasets at 3 seeds, the others on 7
        # at 5. A previous revision of this script rescaled its bar by greedy(7)/greedy(6) so the
        # bars would share an axis, and the paper then reported the rescaled
        # number as measured. Plot the measurement and label its scope instead.
        l_c = float(np.mean([lrn["datasets"][d]["learned"] for d in common]))
        lbl.insert(3, f"learned\n(dyn. feat. sel.)*"); pol.insert(3, "learned")
        vals.insert(3, l_c); colors.insert(3, ORANGE)
        # The paired contrast for that bar is greedy inside the SAME arm, not the
        # greedy bar beside it (different datasets and seeds). Mark it so the
        # reader can read the comparison off the axis instead of across scopes.
        paired_greedy = float(lrn["_summary"]["mean_greedy"])
        note = (f"* learned selector: {len(common)} datasets, "
                f"{len(lrn['_seeds'])} seeds. The white rule inside its bar is "
                f"greedy on that same scope ({paired_greedy:.2f});\nthe greedy bar "
                f"beside it is a different scope and is not the paired contrast.")
    oracle = float(np.mean([v["oracle"] for v in ds.values()]))
    note = locals().get("note", "")

    x = np.arange(len(vals))
    ax.bar(x, vals, 0.62, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
    ax.axhline(oracle, color=AQUA, lw=1.4, ls=(0, (4, 3)), zorder=4)
    ax.text(-0.42, oracle + 0.035, f"exhaustive oracle ({oracle:.2f})",
            fontsize=6.9, color=AQUA, ha="left", va="bottom")
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", fontsize=7.2, color=INK2)
    pg = locals().get("paired_greedy")
    if pg is not None:
        xi = pol.index("learned")
        ax.plot([xi - 0.31, xi + 0.31], [pg, pg], "-", color="white", lw=1.8, zorder=5)
        ax.text(xi, pg - 0.05, f"{pg:.2f}", fontsize=6.6, color="white",
                ha="center", va="top", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=7.0, color=INK2)
    ax.set_ylabel("features acquired to certify", fontsize=8, color=INK2)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title("(b) lowest mean, but no policy dominates", fontsize=8.5,
                 color=INK, loc="left", pad=7)
    # This footnote was computed and then never drawn, so the asterisk in the
    # learned selector's tick label pointed at nothing for the whole revision.
    if note:
        ax.text(0.0, -0.20, note, transform=ax.transAxes, fontsize=6.3,
                color=MUTED, ha="left", va="top", linespacing=1.35)

    out = Path("paper/figures"); out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_u1_acquisition.{ext}", dpi=220,
                    bbox_inches="tight", facecolor="white")
    print(f"saved -> {out}/fig_u1_acquisition.pdf|.png")
    print("policies:", dict(zip(pol, [round(v, 3) for v in vals])),
          f"| oracle {oracle:.3f}")


if __name__ == "__main__":
    main()
