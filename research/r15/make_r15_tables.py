"""Tables for the round-15 experiments (paper/tables/r15_*.tex) from research/r15 outputs.

Usage: python3 research/r15/make_r15_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

H = Path(__file__).parent
T = H.parents[1] / "paper/tables"
P4 = ["covertype", "support2", "hmeq", "bank_nat"]
C9 = ["adult", "spambase", "heart_disease", "credit", "breast_cancer", "diabetes", "phoneme", "ilpd", "cylinder_bands"]
tt = lambda n: "\\texttt{" + n.replace("_", "\\_") + "}"  # noqa: E731


def merged(set_):
    out = {}
    for f in sorted((H / ("parts_exact" if (H / "parts_exact").exists() else "parts")).glob(f"e14_{set_}_*.json")):
        out.update(json.loads(f.read_text()))
    return out


def rules_table():
    e = {**merged("primary"), **merged("canonical")}
    lines = ["\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}lrrrrrrrrr@{}}", "\\toprule",
             " & \\multicolumn{5}{c}{certified (\\%)} & \\multicolumn{2}{c}{contains all (\\%)} & \\multicolumn{2}{c}{selective walk (\\%)} \\\\",
             "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-10}",
             "dataset & box & mean box & cond.\\ box & best cond. & viol. & box & cond.\\ box & interval & viol. \\\\", "\\midrule"]
    for n in P4 + C9:
        cs = e[n].values()
        m = lambda f: 100 * float(np.mean([f(c) for c in cs]))  # noqa: E731
        cont = lambda a: 100 * float(np.mean([c[a]["containment"] for c in cs if c[a]["containment"] is not None]))  # noqa: E731
        row = [m(lambda c: c["box"]["cert"]), m(lambda c: c["mbox"]["cert"]), m(lambda c: c["cbox"]["cert"]),
               m(lambda c: max(c[a]["cert"] for a in ("cmean", "cavg", "cond"))),
               100 * max(c["cbox"]["viol_max"] for c in cs), cont("box"), cont("cbox"),
               m(lambda c: c["cond"]["selective_walk"]["cert"]), 100 * max(c["cond"]["selective_walk"]["selective_viol_max"] for c in cs)]
        lines.append(tt(n) + ("$^\\dagger$" if n in P4 else "") + " & " + " & ".join(f"{v:.1f}" for v in row) + " \\\\")
        if n == P4[-1]:
            lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (T / "r15_rules_table.tex").write_text("\n".join(lines) + "\n")


def mar_table():
    lines = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
             "design & dataset & MCAR & CCMV rej. & $\\Gamma$ walk & full ratio & est.\\ $x_O$ & new arm \\\\", "\\midrule"]
    fmt = lambda v: f"{100 * v['violation_rate_max']:.1f} / {100 * v['coverage']:.0f}"  # noqa: E731
    for d in ("support2", "hmeq", "bank_nat", "adult", "sick"):
        r = json.loads((H / f"e2_yincl_{d}.json").read_text())["cells"]["s1.0_a0.10"]
        lines.append(f"outcome-dep., est.\\ with $Y$ & {tt(d)} & {fmt(r['naive'])} & {fmt(r['xo'])} & {fmt(r['gamma'])} & {fmt(r['full'])} & {fmt(r['est_q95'])} & {fmt(r['est_y'])} \\\\")
    lines.append("\\addlinespace[2pt]")
    for d in ("support2", "hmeq", "bank_nat", "adult", "sick"):
        r = json.loads((H / f"e3_selfmask_{d}.json").read_text())["cells"]["eta1_a0.10"]
        lines.append(f"self-masking, $\\eta = 1$ & {tt(d)} & {fmt(r['naive'])} & {fmt(r['xo'])} & {fmt(r['gamma'])} & {fmt(r['full'])} & {fmt(r['est_q95'])} & -- \\\\")
    lines.append("\\addlinespace[2pt]")
    for d in ("support2", "hmeq", "bank_nat", "adult", "sick"):
        r = json.loads((H / f"e5_aipw_{d}.json").read_text())["cells"]["s1.0_a0.10"]
        lines.append(f"CCMV, AIPW & {tt(d)} & {fmt(r['naive'])} & {fmt(r['true'])} & -- & -- & {fmt(r['est_q95'])} & {fmt(r['aipw'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (T / "r15_mar_table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    rules_table(); mar_table()
    print("wrote", T / "r15_rules_table.tex", T / "r15_mar_table.tex")
