"""Figure and table for pattern-conditional calibration.

Inputs:  results/confirmatory/u1_pattern.json, u1_pattern_seed{0..4}.json
Outputs: paper/figures/fig_pattern.{pdf,png}, paper/tables/pattern_table.tex

Figure (revised after review, which asked to lead with a true-risk measure):
(a) from the i.i.d. resampling study (u1_pattern_validity_iid.json), per dataset, the
    share of sampled patterns whose TRUE risk exceeds alpha at the selected box, averaged
    over cells and redraws: marginal calibration against pattern-conditional calibration
    (for the latter, the per-pattern violation rate averaged over patterns);
(b) the certified fraction on the evaluation halves, canonical model, whiskers: range
    over the six models.
Table: the power-dependent "demonstrably over budget" measure on the evaluation halves,
pooled, per model.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = Path("results/confirmatory")
DS = ["adult", "spambase", "heart_disease", "credit", "breast_cancer", "diabetes",
      "phoneme", "ilpd", "cylinder_bands"]
SHORT = {"heart_disease": "heart", "breast_cancer": "breast", "cylinder_bands": "cylinder"}
GREY, BLUE = "#8a8a84", "#2a78d6"
KEY = "frac_patterns_demonstrably_over"


def per_dataset(res, arm, other, key):
    out = {}
    for name in DS:
        vals = [v[arm][key] for v in res["datasets"][name].values()
                if v[arm][key] is not None and v[other][key] is not None]
        out[name] = 100 * float(np.mean(vals)) if vals else np.nan
    return out


def main() -> int:
    Path("paper/figures").mkdir(parents=True, exist_ok=True)
    runs = [json.loads((C / "u1_pattern.json").read_text())] + \
           [json.loads((C / f"u1_pattern_seed{s}.json").read_text()) for s in range(5)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0))
    plt.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.27, wspace=0.22)
    x = np.arange(len(DS)); w = 0.38
    val = json.loads((C / "u1_pattern_validity_iid.json").read_text())["datasets"]
    true_share = {
        "box_marg": np.array([100 * np.mean([c["delta_0.05"]["marg_frac_patterns_truly_over_mean"]
                                             for c in val[d].values()]) for d in DS]),
        "box_pc": np.array([100 * np.mean([c["delta_0.05"]["pc_violation_rate_mean"]
                                           for c in val[d].values()]) for d in DS])}
    for ax, key, ylabel, title in (
            (axes[0], "true", "share of sampled patterns (%)",
             "(a) patterns whose true risk exceeds $\\alpha$"),
            (axes[1], "cov", "certified fraction (%)", "(b) coverage")):
        for off, arm, other, col, lab in ((-w / 2, "box_marg", "box_pc", GREY, "marginal calibration"),
                                          (w / 2, "box_pc", "box_marg", BLUE, "pattern-conditional")):
            if key == "true":
                ax.bar(x + off, true_share[arm], w, color=col, label=lab, zorder=3)
                continue
            vals = np.array([[per_dataset(r, arm, other, key)[d] for d in DS] for r in runs])
            ax.bar(x + off, vals[0], w, color=col, label=lab, zorder=3)
            ax.errorbar(x + off, vals[0], yerr=[vals[0] - np.nanmin(vals, 0), np.nanmax(vals, 0) - vals[0]],
                        fmt="none", ecolor="#333333", elinewidth=0.8, capsize=2, zorder=4)
        ax.set_xticks(x); ax.set_xticklabels([SHORT.get(d, d) for d in DS], rotation=35, ha="right", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10.5); ax.set_title(title, fontsize=11, loc="left")
        ax.grid(True, axis="y", color="#e2e2de", lw=0.6, zorder=0); ax.tick_params(labelsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    # per-pattern calibration bounds each pattern's violation rate by delta, so its expected share is <= delta
    axes[0].axhline(5.0, color="#333333", lw=0.9, ls="--", zorder=5)
    axes[0].text(len(DS) - 0.45, 5.6, "$\\delta$", fontsize=10, ha="right", va="bottom")
    # upper centre: the bars of heart .. diabetes are low there (upper right sat on phoneme)
    axes[0].legend(fontsize=9.5, frameon=False, loc="upper center", bbox_to_anchor=(0.37, 1.0))
    for ext in ("pdf", "png"):
        fig.savefig(f"paper/figures/fig_pattern.{ext}", dpi=220, bbox_inches="tight", facecolor="white")

    # table: pooled over datasets and cells, per model
    def pooled(r, arm, other, key):
        return 100 * float(np.mean([v[arm][key] for c in r["datasets"].values() for v in c.values()
                                    if v[arm][key] is not None and v[other][key] is not None]))
    rows = []
    for arm, other, lab in (("box_marg", "box_pc", "box, marg."), ("box_pc", "box_marg", "box, pattern"),
                            ("asym_marg", "asym_pc", "margin, marg."),
                            ("asym_pc", "asym_marg", "margin, pattern")):
        o = [pooled(r, arm, other, KEY) for r in runs]
        rr = [pooled(r, arm, other, "frac_patterns_realised_over") for r in runs]
        cv = [pooled(r, arm, other, "cov") for r in runs]
        wr = [max(v[arm]["worst_pattern_risk"] for c in r["datasets"].values() for v in c.values()
                  if v[arm]["worst_pattern_risk"] is not None) for r in runs]
        rows.append(f"{lab} & {o[0]:.2f} ({min(o):.2f}--{max(o):.2f}) & {rr[0]:.1f} & "
                    f"{cv[0]:.1f} & {wr[0]:.2f} \\\\")
    tex = ["\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}l rrrr@{}}", "\\toprule",
           " & \\multicolumn{2}{c}{over budget (\\%)} & & worst \\\\",
           "\\cmidrule(lr){2-3}",
           "calibration & demonstrably & realised & cov.\\ (\\%) & risk \\\\",
           "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
    Path("paper/tables/pattern_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex)); print("saved -> paper/figures/fig_pattern.pdf|.png, paper/tables/pattern_table.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
