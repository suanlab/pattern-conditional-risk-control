"""Assemble the 'what does the work' table from its artifact.

This replaces the k-sweep as the paper's central empirical table. The k-sweep
compared a calibrated arm against an uncalibrated one; this compares four arms
that share splits, masks, loss and walk, and differ only in what the knob
indexes -- including one arm with no completion set at all.

Output: paper/tables/work_table.tex
"""
from __future__ import annotations

import json
from pathlib import Path

SRC = Path("results/confirmatory/u1_what_does_the_work.json")
LABEL = {
    "quantile":  ("Quantile box + exact bounds", "ours"),
    "conformal": ("Conformal box + exact bounds", "same walk over its own level"),
    "mc":        ("Quantile box, $K=64$ agreement", "no soundness, no verifier"),
    "margin":    ("Impute + margin threshold", "\\emph{no completion set}"),
}
ORDER = ["quantile", "conformal", "mc", "margin"]


def main():
    d = json.loads(SRC.read_text())
    s = d["_summary"]
    rows = []
    for a in ORDER:
        v = s[a]
        rho = f"{v['mean_rho']:.2f}" if "mean_rho" in v else "--"
        con = f"{v['mean_containment']:.0%}" if "mean_containment" in v else "--"
        deg = f"{v['n_degenerate']}/{v['n']}" if "n_degenerate" in v else "--"
        name, note = LABEL[a]
        rows.append((name, note, f"{v['mean_cov']:.1%}", f"{v['max_risk']:.3f}",
                     rho, con, deg))
    tex = ["\\begin{tabular}{llrrrrr}", "\\toprule",
           "Certificate & Knob & Coverage & Max risk & $\\rho$ & "
           "$\\Pr(X_M \\in U)$ & degen. \\\\", "\\midrule"]
    for r in rows:
        tex.append(" & ".join(x.replace("%", "\\%") for x in r) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    out = Path("paper/tables/work_table.tex")
    out.write_text("\n".join(tex) + "\n")

    q, m = s["quantile"]["mean_cov"], s["margin"]["mean_cov"]
    c = s["conformal"]["mean_cov"]
    print(f"saved -> {out}")
    print(f"  set vs no set          : {100*(q-m):+.1f} pp")
    print(f"  our box vs conformal   : {100*(q-c):+.1f} pp "
          f"(at rho {s['quantile']['mean_rho']:.2f} vs {s['conformal']['mean_rho']:.2f}, "
          f"risk {s['quantile']['max_risk']:.3f} vs {s['conformal']['max_risk']:.3f})")
    print(f"  exact vs MC            : {100*(q-s['mc']['mean_cov']):+.1f} pp")
    print(f"  degenerate at headline : {s['quantile']['n_degenerate']}/{s['quantile']['n']}")


if __name__ == "__main__":
    main()
