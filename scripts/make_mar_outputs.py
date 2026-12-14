"""Tables for the missing-at-random experiment.

Inputs:  results/confirmatory/u1_mar_v4_{phoneme,spambase,adult,covertype}.json (corrected
         design, calibration drawn with replacement; see scripts/run_u1_mar_v2.py)
         results/confirmatory/u1_mar_violate*_*.json (CCMV violated), u1_mar_{seed,panel,gamma0}*
         (robustness), u1_bin_exact.json, u1_natural_adult.json
Outputs: paper/tables/mar_table.tex      (body: alpha = 0.10)
         paper/tables/mar_table_full_{a,b,c}.tex (appendix: every cell and arm), mar_robust_table,
         mar_eta_table, bin_exact_table, natural_table (.tex)

Worst violation rate: largest, over the six incomplete patterns, fraction of 1,000
redraws in which the true pattern risk at the selected box exceeds alpha.
"""
from __future__ import annotations

import json
from pathlib import Path

C = Path("results/confirmatory")
DS = ["phoneme", "spambase", "adult", "covertype"]


def load(prefix):
    out = {}
    for d in DS:
        f = C / f"{prefix}_{d}.json"
        if f.exists():
            out.update(json.loads(f.read_text())["datasets"])
    return out


def pc(x):
    return f"{100 * x:.1f}"


def main() -> int:
    v2, vio = load("u1_mar_v4"), load("u1_mar_violate")    # v4 = v3 with the binned heuristic's tie fix
    etas = {e: load(f"u1_mar_violate_eta{e}") for e in ("0.25", "0.5", "1.0")}
    etas["1.5"] = vio
    rows = []
    for d in DS:
        for g in ("0.5", "1.0", "1.5"):
            c = v2.get(d, {}).get(f"g{g}_a0.10")
            if c is None:
                continue
            t = c["true"]; bo = c["wbet_orig"]
            rows.append(f"\\texttt{{{d}}} & {g} & {pc(c['naive']['violation_rate_max'])} & "
                        f"{pc(t['violation_rate_max'])} & {pc(t['abstain_rate_mean'])} & "
                        f"{pc(bo['violation_rate_max'])} & {pc(bo['abstain_rate_mean'])} & "
                        f"{pc(c['naive']['coverage'])} & {pc(t['coverage'])} & {pc(bo['coverage'])} & "
                        f"{pc(c['marginal']['frac_patterns_truly_over_mean'])} \\\\")
    # the conditional violation rate equals the violation rate in every row at alpha = 0.10, so
    # the body table omits it (the appendix tables keep it)
    tex = ["\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{lr r rr rr rrr r}", "\\toprule",
           " & & MCAR & \\multicolumn{2}{c}{rejection, true ratio} & \\multicolumn{2}{c}{betting, all records} & "
           "\\multicolumn{3}{c}{certified (\\%)} & marg. \\\\",
           "\\cmidrule(lr){3-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}",
           "dataset & $\\gamma$ & viol. & viol. & abst. & viol. & abst. & MCAR & rej. & bet. & over \\\\",
           "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
    Path("paper/tables/mar_table.tex").write_text("\n".join(tex) + "\n")

    arms = [("naive", "MCAR"), ("true", "true"), ("est_max", "est.\\ (max)"), ("est_q99", "est.\\ (99)"),
            ("est_q95", "est.\\ (95)"), ("est_q90", "est.\\ (90)"), ("est_bin", "bin"), ("web", "wEB"), ("wbet", "bet, cap 0.5"), ("wbet_orig", "bet (Thm 8)"), ("wcrc", "wCRC")]
    def full_table(groups):
        full = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llr " + "r" * len(arms) + "}", "\\toprule",
                "dataset & cell & & " + " & ".join(a for _, a in arms) + " \\\\", "\\midrule"]
        for src, tag, dsets in groups:
            for d in dsets:
                for k in sorted(src.get(d, {})):
                    c = src[d][k]
                    cell = k.replace("g", "$\\gamma{=}").replace("_a", "$, $\\alpha{=}") + "$" + tag
                    g_ = lambda a, key, c=c: pc(c[a][key]) if a in c else "--"
                    full.append(f"\\texttt{{{d}}} & {cell} & viol. & " + " & ".join(g_(a, "violation_rate_max") for a, _ in arms) + " \\\\")
                    full.append(" & & cond. & " + " & ".join(g_(a, "conditional_violation_rate_max") for a, _ in arms) + " \\\\")
                    full.append(" & & abst. & " + " & ".join(g_(a, "abstain_rate_mean") for a, _ in arms) + " \\\\")
                    full.append(" & & cert. & " + " & ".join(g_(a, "coverage") for a, _ in arms) + " \\\\")
                    full.append(" & & TV & " + " & ".join(f"{c[a]['tv_max']:.2f}" if a in c and "tv_max" in c[a] else "--" for a, _ in arms) + " \\\\")
                    full.append("\\addlinespace")
        full += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(full) + "\n"
    # split so that no table exceeds a page
    Path("paper/tables/mar_table_full_a.tex").write_text(full_table([(v2, "", ["phoneme", "spambase"])]))
    Path("paper/tables/mar_table_full_b.tex").write_text(full_table([(v2, "", ["adult", "covertype"])]))
    Path("paper/tables/mar_table_full_c.tex").write_text(full_table([(vio, " (CCMV violated)", DS)]))

    sw = ["\\begin{tabular}{lr rrrr}", "\\toprule",
          "dataset & $\\gamma$ & \\multicolumn{4}{c}{worst violation rate, true (drivers-only) ratio (\\%), by $\\eta$} \\\\",
          " & & 0.25 & 0.5 & 1.0 & 1.5 \\\\", "\\midrule"]
    for d in DS:
        for g in ("0.5", "1.0"):
            vals = [etas[e].get(d, {}).get(f"g{g}_a0.10") for e in ("0.25", "0.5", "1.0", "1.5")]
            if all(v is None for v in vals):
                continue
            sw.append(f"\\texttt{{{d}}} & {g} & " + " & ".join("--" if v is None else pc(v["true"]["violation_rate_max"]) for v in vals) + " \\\\")
    sw += ["\\bottomrule", "\\end{tabular}"]
    Path("paper/tables/mar_eta_table.tex").write_text("\n".join(sw) + "\n")
    # robustness at gamma = 1, alpha = 0.10: five retrained models, three random panel splits
    import glob as _g
    rb = ["\\begin{tabular}{llrrrr}", "\\toprule",
          "dataset & run & MCAR viol. & true viol. & MCAR cert. & true cert. \\\\", "\\midrule"]
    for d in DS:
        for kind, lab in (("seed", "model"), ("panel", "block split")):
            for f in sorted(_g.glob(str(C / f"u1_mar_{kind}*_{d}.json"))):
                c = json.loads(Path(f).read_text())["datasets"][d]["g1.0_a0.10"]
                tag = Path(f).name.split("_")[2]
                rb.append(f"\\texttt{{{d}}} & {lab} {tag.replace(kind, '')} & {pc(c['naive']['violation_rate_max'])} & "
                          f"{pc(c['true']['violation_rate_max'])} & {pc(c['naive']['coverage'])} & {pc(c['true']['coverage'])} \\\\")
        rb.append("\\addlinespace")
    rb += ["\\bottomrule", "\\end{tabular}"]
    Path("paper/tables/mar_robust_table.tex").write_text("\n".join(rb) + "\n")
    # exact instance of Prop. ccmv(iii)
    bx = C / "u1_bin_exact.json"
    if bx.exists():
        r = json.loads(bx.read_text())
        be = ["\\begin{tabular}{lr r rrr rrr}", "\\toprule",
              " & & envelope & \\multicolumn{3}{c}{worst violation rate (\\%)} & \\multicolumn{3}{c}{certified (\\%)} \\\\",
              "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
              "dataset & $\\gamma$ & holds (\\%) & MCAR & true & bin & MCAR & true & bin \\\\", "\\midrule"]
        for d, cs in r["datasets"].items():
            for k, c in cs.items():
                be.append(f"\\texttt{{{d}}} & {k[1:4]} & {pc(c['envelope_rate'])} & " +
                          " & ".join(pc(c[a]["violation_rate_max"]) for a in ("naive", "true", "bin")) + " & " +
                          " & ".join(pc(c[a]["coverage"]) for a in ("naive", "true", "bin")) + " \\\\")
        be += ["\\bottomrule", "\\end{tabular}"]
        Path("paper/tables/bin_exact_table.tex").write_text("\n".join(be) + "\n")
    # natural-missingness transplant (adult; sick; diabetes130 if present)
    nat = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llr rrrrr rrrrr}", "\\toprule",
           " & & & \\multicolumn{5}{c}{worst violation rate (\\%)} & \\multicolumn{5}{c}{certified (\\%)} \\\\",
           "\\cmidrule(lr){4-8}\\cmidrule(lr){9-13}",
           "dataset & slope & $\\alpha$ & MCAR & true & est. & wEB & wCRC & MCAR & true & est. & wEB & wCRC \\\\", "\\midrule"]
    prereg = json.loads(Path("results/protocol_natural.json").read_text())["datasets"]
    for d in ("adult", "diabetes130", "sick", *prereg):
        f = C / f"u1_natural_{d}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if d == next(iter(prereg)):
            nat.append("\\midrule")
        mark = "$^\\dagger$" if d in prereg else ""
        for k, c in r["cells"].items():
            sl, al = k[1:4], k.split("_a")[1]
            nat.append(f"\\texttt{{{d.replace('_', '\\_')}}}{mark} & {sl} & {al} & " + " & ".join(pc(c[a]["violation_rate_max"]) for a in ("naive", "true", "est_q95", "web", "wcrc"))
                       + " & " + " & ".join(pc(c[a]["coverage"]) for a in ("naive", "true", "est_q95", "web", "wcrc")) + " \\\\")
    nat += ["\\bottomrule", "\\end{tabular}"]
    Path("paper/tables/natural_table.tex").write_text("\n".join(nat) + "\n")
    # outcome-dependent mechanism and pattern-record correctness (protocol_natural_y.json)
    py = json.loads(Path("results/protocol_natural_y.json").read_text())["datasets"]
    if all((C / f"u1_natural_y_{d}.json").exists() for d in py):
        ny = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llr rrrrr rrrr rr}", "\\toprule",
              " & & & \\multicolumn{5}{c}{worst violation rate (\\%)} & \\multicolumn{4}{c}{certified (\\%)} & & \\\\",
              "\\cmidrule(lr){4-8}\\cmidrule(lr){9-12}",
              "dataset & slope & $\\alpha$ & MCAR & $x_A$ only & $\\Gamma$ & full & est. & MCAR & $x_A$ only & $\\Gamma$ & full & $\\max\\Gamma_m$ & tip \\\\", "\\midrule"]
        for d in py:
            r = json.loads((C / f"u1_natural_y_{d}.json").read_text())
            for k, c in r["cells"].items():
                sl, al = k[1:4], k.split("_a")[1]
                tip = "--" if c["tipping_gamma"] is None else f"{c['tipping_gamma']:g}"
                ny.append(f"\\texttt{{{d.replace('_', '\\_')}}} & {sl} & {al} & "
                          + " & ".join(pc(c[a]["violation_rate_max"]) for a in ("naive", "xo", "gamma", "full", "est_q95")) + " & "
                          + " & ".join(pc(c[a]["coverage"]) for a in ("naive", "xo", "gamma", "full"))
                          + f" & {max(c['gamma_m'][1:]):.1f} & {tip} \\\\")
        ny += ["\\bottomrule", "\\end{tabular}"]
        Path("paper/tables/natural_y_table.tex").write_text("\n".join(ny) + "\n")
        nc = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{ll r rr rr rr}", "\\toprule",
              " & & & \\multicolumn{2}{c}{correctness, pattern records} & \\multicolumn{2}{c}{correctness, complete} & \\multicolumn{2}{c}{agreement, complete} \\\\",
              "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
              "dataset & pattern & $n_m$ & viol. & cert. & viol. & cert. & viol. & cert. \\\\", "\\midrule"]
        for d in py:
            r = json.loads((C / f"u1_natural_corr_{d}.json").read_text())["cells"]["a0.10"]
            for k, v in r.items():
                nc.append(f"\\texttt{{{d.replace('_', '\\_')}}} & {k.replace('_', '\\_')} & {v['n_pool']} & "
                          + " & ".join(f"{pc(v[a]['violation_rate'])} & {pc(v[a]['certified'])}" for a in ("corr_pattern", "corr_complete", "agree_complete")) + " \\\\")
        nc += ["\\bottomrule", "\\end{tabular}"]
        Path("paper/tables/natural_corr_table.tex").write_text("\n".join(nc) + "\n")
    print("\n".join(tex))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
