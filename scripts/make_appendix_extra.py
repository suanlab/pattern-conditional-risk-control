"""Appendix tables built from stored artifacts (no new runs).

Outputs (paper/tables/):
  validity_iid_table.tex   per dataset and cell, the i.i.d. validity check
                           (results/confirmatory/u1_pattern_validity_iid.json)
  covertype_cells_table.tex  the fresh-dataset replication per cell
                           (results/confirmatory/u1_pattern_covertype.json)
  adult_diag_table.tex     the adult model-s0 MAR failure, per pattern
                           (results/confirmatory/adult_seed0_knife_edge.json)
  latency_table.tex        verifier timings (results/verifier_latency.json)
  amendments_table.tex     deviations from the frozen protocol (results/protocol_v2.json)
  simul_table.tex          Bonferroni vs the union gatekeeper (results/confirmatory/u1_simultaneous*.json)
  correctness_table.tex    agreement vs correctness target (results/confirmatory/u1_correctness_target*.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

C = Path("results/confirmatory")
T = Path("paper/tables")
DS = ["adult", "spambase", "heart_disease", "credit", "breast_cancer", "diabetes",
      "phoneme", "ilpd", "cylinder_bands"]
DELTAS = ["0.05", "0.10", "0.20", "0.0025"]


def tt(name: str) -> str:
    return "\\texttt{" + name.replace("_", "\\_") + "}"


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def validity() -> list[str]:
    res = json.loads((C / "u1_pattern_validity_iid.json").read_text())
    d_of = {k: v["n_features"] for k, v in json.loads(Path("results/verifier_latency.json").read_text())["datasets"].items()}
    rows, allv = [], {dl: [] for dl in DELTAS}
    for name in DS:
        cells = res["datasets"][name]
        first = True
        # order: missing rate (k) ascending, then alpha descending
        for key in sorted(cells, key=lambda s: (int(s.split("_")[0][1:]), -float(s.split("_a")[1]))):
            c = cells[key]
            k, a = int(key.split("_")[0][1:]), float(key.split("_a")[1])
            r = [c[f"delta_{dl}"] for dl in DELTAS]
            for dl in DELTAS:
                allv[dl] += c[f"delta_{dl}"]["pc_violation_rate_per_pattern"]
            rows.append(" & ".join([
                tt(name) if first else "", f"{k}/{d_of[name]}", f"{a:.2f}", f"{c['n_cal']:,}".replace(",", "{,}"),
                *[pct(x["pc_violation_rate_max"]) for x in r],
                pct(r[0]["pc_any_pattern_violation_rate"]), pct(r[3]["pc_any_pattern_violation_rate"]),
                pct(r[0]["pc_mean_certified_fraction"]), pct(r[3]["pc_mean_certified_fraction"]),
                pct(r[0]["marg_frac_patterns_truly_over_mean"]), pct(r[0]["marg_marginal_risk_violation_rate"]),
            ]) + " \\\\")
            first = False
        rows.append("\\addlinespace[1pt]")
    rows.pop()
    summ = " & ".join(["\\multicolumn{4}{@{}l}{largest per-pattern rate (mean over patterns)}",
                       *[f"{100 * max(allv[dl]):.1f} ({100 * np.mean(allv[dl]):.2f})" for dl in DELTAS],
                       "", "", "", "", "", ""]) + " \\\\"
    return ["\\setlength{\\tabcolsep}{3.2pt}",
            "\\begin{tabular}{@{}l c c r@{\\quad}cccc@{\\quad}cc@{\\quad}cc@{\\quad}cc@{}}", "\\toprule",
            " & & & & \\multicolumn{8}{c}{pattern-conditional} & \\multicolumn{2}{c}{marginal} \\\\",
            "\\cmidrule(lr){5-12}\\cmidrule(l){13-14}",
            " & & & & \\multicolumn{4}{c}{max.\\ violation rate (\\%) at $\\delta =$} & "
            "\\multicolumn{2}{c}{any pattern (\\%)} & \\multicolumn{2}{c}{cert.\\ (\\%)} & over & $R > \\alpha$ \\\\",
            "\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}",
            "dataset & $k/d$ & $\\alpha$ & $n$ & $0.05$ & $0.10$ & $0.20$ & $0.05/20$ & $0.05$ & $0.05/20$ & "
            "$0.05$ & $0.05/20$ & (\\%) & (\\%) \\\\", "\\midrule"] + rows + ["\\midrule", summ, "\\bottomrule",
                                                                      "\\end{tabular}"]


def covertype() -> list[str]:
    res = json.loads((C / "u1_pattern_covertype.json").read_text())["datasets"]["covertype"]
    rows = []
    for key in sorted(res, key=lambda s: (int(s.split("_")[0][1:]), -float(s.split("_a")[1]))):
        c = res[key]
        k, a = int(key.split("_")[0][1:]), float(key.split("_a")[1])
        m, p = c["box_marg"], c["box_pc"]
        rows.append(f"{k} ({round(100 * k / c['d'])}\\%) & {a:.2f} & "
                    f"{pct(m['frac_patterns_demonstrably_over'])} & {pct(m['frac_patterns_realised_over'])} & "
                    f"{m['worst_pattern_risk']:.3f} & {pct(m['cov'])} & "
                    f"{pct(p['frac_patterns_demonstrably_over'])} & {pct(p['frac_patterns_realised_over'])} & "
                    f"{p['worst_pattern_risk']:.3f} & {pct(p['cov'])} \\\\")
    mean = lambda arm, f: 100 * float(np.mean([v[arm][f] for v in res.values()]))  # noqa: E731
    rows += ["\\midrule",
             f"\\multicolumn{{2}}{{@{{}}l}}{{mean over cells}} & {mean('box_marg', 'frac_patterns_demonstrably_over'):.1f} & "
             f"{mean('box_marg', 'frac_patterns_realised_over'):.1f} & & {mean('box_marg', 'cov'):.1f} & "
             f"{mean('box_pc', 'frac_patterns_demonstrably_over'):.2f} & {mean('box_pc', 'frac_patterns_realised_over'):.2f} & & "
             f"{mean('box_pc', 'cov'):.1f} \\\\"]
    return ["\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}r r rrrr rrrr@{}}", "\\toprule",
            " & & \\multicolumn{4}{c}{marginal calibration} & \\multicolumn{4}{c}{pattern-conditional} \\\\",
            "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}",
            "$k$ missing & $\\alpha$ & demonstr.\\ & realised & worst $R_m$ & cert.\\ & "
            "demonstr.\\ & realised & worst $R_m$ & cert.\\ \\\\", "\\midrule"] + rows + ["\\bottomrule",
                                                                                     "\\end{tabular}"]


def adult() -> list[str]:
    res = json.loads((C / "adult_seed0_knife_edge.json").read_text())
    blocks: dict[tuple[str, ...], str] = {}
    for p in res["patterns"]:
        if len(p["missing_features"]) == 4:
            blocks[tuple(p["missing_features"])] = "ABC"[len(blocks)]

    def label(feats: list[str]) -> str:
        return " $\\cup$ ".join(b for f4, b in blocks.items() if set(f4) <= set(feats))
    rows = []
    for p in res["patterns"]:
        over = p["true_pattern_risk"] > 0.10
        tr = f"\\textbf{{{p['true_pattern_risk']:.3f}}}" if over else f"{p['true_pattern_risk']:.3f}"
        rows.append(f"{p['pattern']} & {label(p['missing_features'])} & {pct(p['share'])} & "
                    f"{p['complete_case_risk']:.3f} & {tr} \\\\")
    legend = "; ".join(f"{b} = \\{{{', '.join(f4)}\\}}" for f4, b in blocks.items())
    return ["\\begin{tabular}{@{}r l r r r@{}}", "\\toprule",
            "pattern & hidden blocks & share (\\%) & complete-case risk & true risk \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}", "", "\\smallskip{\\footnotesize " + legend + ".}"]


def latency() -> list[str]:
    res = json.loads(Path("results/verifier_latency.json").read_text())
    rows = []
    for name in DS:
        v = res["datasets"][name]
        rows.append(f"{tt(name)} & {v['n_features']} & {v['ibp_ms_per_feature']:.2f} & {v['exact_ms_per_feature']:.2f} & "
                    f"{v['precomputed_ms_per_sample']:.3f} & {v['cold_exact_ms_per_sample']:.1f} \\\\")
    return ["\\begin{tabular}{@{}l r rr rr@{}}", "\\toprule",
            " & & \\multicolumn{2}{c}{per feature and interval} & \\multicolumn{2}{c}{per record} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}",
            "dataset & $d$ & IBP & exact & bounds cached & exact, cold \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}"]


# One line per amendment of results/protocol_v2.json, in its order; the build fails if
# the protocol gains or loses an amendment, so the table cannot fall out of date.
AMEND = [
    ("self-masking mechanism", "reference point is the training median, not the calibration median "
     "(the frozen text made the mask depend on the calibration sample)",
     "no conclusion changed (shift still $4/9$; matched MNAR still $0/9$)"),
    ("vector allocation grid", "implemented on the pre-registered $\\tau$ grid instead of a $13$-step ramp "
     "that omitted $s = 0.10$", "stress-test arm only"),
    ("shared masks", "mask pairing across methods, asserted but not enforced, is now enforced and gated",
     "no protocol conclusion changed; an unpaired effect size ($4.03\\times$) fell to $1.00\\times$ "
     "and is not claimed"),
    ("loop multiplicity", "a $\\delta/G$ union bound over the $G$ grid points of the loop walk replaced by the plain "
     "fixed-sequence walk at $\\delta$ (valid for any fixed order)", "loop calibration only"),
    ("post-freeze experiments", "added experiments labelled exploratory rather than pre-registered",
     "text only"),
    ("header comment", "free-text comment edited; no rule, grid or level", "none"),
    ("model-seed reporting", "violations also reported by distinct (dataset, split) pair", "reporting only"),
    ("script default", "a script's default dataset list corrected to the nine confirmatory datasets",
     "tooling only; artifact regenerated"),
]


def amendments() -> list[str]:
    am = json.loads(Path("results/protocol_v2.json").read_text())["_amendments"]
    assert len(am) == len(AMEND), f"protocol_v2.json has {len(am)} amendments, table has {len(AMEND)}"
    rows = [f"{a['date']} & {item} & {what} & {eff} \\\\" for a, (item, what, eff) in zip(am, AMEND)]
    return ["\\begin{tabular}{@{}l p{0.17\\linewidth} p{0.42\\linewidth} p{0.24\\linewidth}@{}}", "\\toprule",
            "date & item & change & effect on reported results \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}"]


def selective() -> list[str]:
    res = json.loads((C / "u1_selective_accuracy.json").read_text())["datasets"]
    rows = []
    for name in DS:
        first = True
        for key in sorted(res[name], key=lambda s: int(s.split("_")[0][1:])):
            c = res[name][key]; pc = c["pc"]
            if pc["cov"] is None:
                continue
            ab = "--" if pc["acc_imputed_abst"] is None or pc["cov"] >= 0.9995 else pct(pc["acc_imputed_abst"])
            rows.append(f"{tt(name) if first else ''} & {round(100 * c['rate'])} & {pct(pc['cov'])} & "
                        f"{pct(pc['acc_cert'])} & {pct(pc['acc_conf_matched'])} & {ab} & {pct(pc['acc_full_all'])} \\\\")
            first = False
    return ["\\begin{tabular}{@{}l r r rr r r@{}}", "\\toprule",
            " & & & \\multicolumn{2}{c}{accuracy on certified (\\%)} & abstained & all \\\\",
            "\\cmidrule(lr){4-5}",
            "dataset & $r$ (\\%) & cert.\\ (\\%) & certificate & confidence & imputed & full info \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}"]


def mechanisms() -> list[str]:
    rows = []
    for mech, lab in (("ccmv_mnar", "CCMV holds, MNAR"), ("mar_noccmv", "MAR, CCMV fails")):
        first_m = True
        for name in ("phoneme", "spambase", "adult"):
            f = C / f"u1_mar_mech_{mech}_{name}.json"
            if not f.exists():
                continue
            cells = json.loads(f.read_text())["datasets"][name]
            first = True
            for key in sorted(cells, key=lambda s: (float(s.split("_")[0][1:]), -float(s.split("_a")[1]))):
                c = cells[key]
                g, a = float(key.split("_")[0][1:]), float(key.split("_a")[1])
                v = lambda arm: pct(c[arm]["violation_rate_max"])  # noqa: E731
                cv = lambda arm: pct(c[arm]["coverage"])  # noqa: E731
                rows.append(f"{lab if first_m else ''} & {tt(name) if first else ''} & {g:.1f} & {a:.2f} & "
                            f"{v('naive')} & {v('true')} & {v('wbet_orig')} & {v('est_q95')} & "
                            f"{cv('naive')} & {cv('true')} \\\\")
                first = first_m = False
        rows.append("\\midrule")
    rows.pop()
    return ["\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}l l r r rrrr rr@{}}", "\\toprule",
            " & & & & \\multicolumn{4}{c}{worst violation rate (\\%)} & \\multicolumn{2}{c}{certified (\\%)} \\\\",
            "\\cmidrule(lr){5-8}\\cmidrule(l){9-10}",
            "mechanism & dataset & $\\gamma$ & $\\alpha$ & MCAR & ratio & betting & est.\\ (95) & MCAR & ratio \\\\",
            "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]


def model_agnostic() -> list[str]:
    res = json.loads((C / "u1_model_agnostic.json").read_text())["datasets"]
    rows = []
    for name in DS:
        if name not in res:
            continue
        r = res[name]
        cells = []
        for a in ("a0.10", "a0.05"):
            for arm in ("marg", "pc"):
                x = r[a][arm]
                cells += ["--", "--"] if x["cov"] is None else [pct(x["over"]), pct(x["cov"])]
        rows.append(f"{tt(name)} & {r['k']}/{r['d']} & " + " & ".join(cells) + " \\\\")
    return ["\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}l r rrrr rrrr@{}}", "\\toprule",
            " & & \\multicolumn{4}{c}{$\\alpha = 0.10$} & \\multicolumn{4}{c}{$\\alpha = 0.05$} \\\\",
            "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}",
            " & & \\multicolumn{2}{c}{marginal} & \\multicolumn{2}{c}{per pattern} & \\multicolumn{2}{c}{marginal} & \\multicolumn{2}{c}{per pattern} \\\\",
            "dataset & $k/d$ & over & cert. & over & cert. & over & cert. & over & cert. \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}"]


def strict() -> list[str]:
    """Size of the excess and a stricter marginal budget (review round 8), from the resampling study."""
    res = json.loads((C / "u1_pattern_validity_iid.json").read_text())["datasets"]
    rows = []
    f = lambda v, nd=1: "--" if v is None else f"{100 * v:.{nd}f}"  # noqa: E731
    for name in DS:
        qs = [c["delta_0.05"] for c in res[name].values()]
        def mean(key, qs=qs):
            v = [q[key] for q in qs if q.get(key) is not None]
            return float(np.mean(v)) if v else None
        def mx(key, qs=qs):
            v = [q[key] for q in qs if q.get(key) is not None]
            return float(np.max(v)) if v else None
        feas = [q for q in qs if q.get("marg_alpha_over_2_feasible", 0) >= 0.5]
        rows.append(" & ".join([tt(name), f(mean("marg_excess_mean")), f(mx("marg_excess_max")),
                                f(mean("pc_excess_mean")), f(mx("pc_excess_max")),
                                f(mean("marg_mean_certified_fraction")), f(mean("pc_mean_certified_fraction")),
                                f(mean("marg_alpha_over_2_truly_over", feas)) if feas else "--",
                                f(mean("marg_alpha_over_2_certified", feas)) if feas else "--",
                                f"{len(feas)}/{len(qs)}"]) + " \\\\")
    return ["\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}l rr rr rr rrr@{}}", "\\toprule",
            " & \\multicolumn{2}{c}{marg.\\ excess (pt)} & \\multicolumn{2}{c}{pattern excess (pt)} & "
            "\\multicolumn{2}{c}{cert.\\ (\\%)} & \\multicolumn{3}{c}{marginal at $\\alpha/2$} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-10}",
            "dataset & mean & max & mean & max & marg. & pattern & over (\\%) & cert.\\ (\\%) & cells \\\\",
            "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]


def merged(stem: str) -> dict:
    """Per-dataset cells of a run split over <stem>.json and <stem>_rest.json."""
    out = {}
    for f in (C / f"{stem}.json", C / f"{stem}_rest.json"):
        if f.exists():
            for name, cells in json.loads(f.read_text())["datasets"].items():
                out.setdefault(name, {}).update(cells)
    return out


def simul() -> list[str]:
    res = merged("u1_simultaneous")
    rows = []
    cv = lambda r, m: f"{pct(r[m]['cert'])} ({pct(r[m]['any_viol'])})"  # noqa: E731
    for name in DS:
        first = True
        for key in sorted(res.get(name, {}), key=lambda s: (int(s.split("_")[0][1:]), -float(s.split("_a")[1]))):
            r = res[name][key]
            k, a = key.split("_")[0][1:], key.split("_a")[1]
            ga = r["gateall"]
            allv = pct(ga["any_viol_all_patterns"]) if "any_viol_all_patterns" in ga else "--"
            rows.append(f"{tt(name) if first else ''} & {k} & {a} & {r['n_cal']} & {cv(r, 'pc')} & {cv(r, 'bonf')} & "
                        f"{cv(r, 'gate')} & {r['frac_gate']:g} & {pct(ga['cert'])} ({allv}) & {r['frac_gateall']:g} & "
                        f"{pct(r['bonfall']['cert'])} \\\\")
            first = False
    return ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}l r r r l l l r l r r@{}}", "\\toprule",
            " & & & & & \\multicolumn{3}{c}{listed patterns ($P \\le 20$)} & \\multicolumn{3}{c}{every pattern of size $k$} \\\\",
            "\\cmidrule(lr){6-8}\\cmidrule(l){9-11}",
            "dataset & $k$ & $\\alpha$ & $n$ & per pattern & Bonferroni & gatekeeper & $\\delta_1/\\delta$ & gatekeeper & $\\delta_1/\\delta$ & Bonf. \\\\",
            "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]


def correctness() -> list[str]:
    res = merged("u1_correctness_target")
    rows = []
    for name in DS:
        first = True
        for key in sorted(res.get(name, {}), key=lambda s: int(s.split("_")[0][1:])):
            c = res[name][key]
            if abs(c["alpha"] - 0.10) > 1e-9:
                continue
            a, t = c["agree"], c["true"]
            rows.append(f"{tt(name) if first else ''} & {c['k']} & {pct(a['cov'])} & {pct(a['risk_agree'])} & {pct(a['risk_true'])} & "
                        f"{pct(t['cov'])} & {pct(t['risk_agree'])} & {pct(t['risk_true'])} \\\\")
            first = False
    return ["\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}l r rrr rrr@{}}", "\\toprule",
            " & & \\multicolumn{3}{c}{agreement target} & \\multicolumn{3}{c}{correctness target} \\\\",
            "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
            "dataset & $k$ & cert. & $\\ne\\hat y$ & $\\ne Y$ & cert. & $\\ne\\hat y$ & $\\ne Y$ \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}"]


def t1_table() -> list[str]:
    """Conditional rules (research/breakthrough/t1): pre-registered arms plus exploratory mean-centred arms."""
    H = Path("research/breakthrough/t1")
    rows = []
    for st, mark in (("primary", "$^\\dagger$"), ("canonical", "")):
        res = json.loads((H / f"t1_{st}.json").read_text())
        ph = json.loads((H / f"t1_posthoc_{st}.json").read_text())
        if st == "canonical":
            rows.append("\\midrule")
        for name, cells in res.items():
            v = lambda f: 100 * float(np.mean([f(c, ph[name][k]) for k, c in cells.items()]))  # noqa: E731
            med = v(lambda c, q: max(c[a]["cert"] for a in ("margin_global", "margin_sd", "margin_asym")))
            rows.append(" & ".join([tt(name) + mark, f"{np.mean([c['R2'] for c in cells.values()]):.2f}",
                                    f"{v(lambda c, q: c['box']['cert']):.1f}", f"{med:.1f}",
                                    f"{v(lambda c, q: max(q['umean']['cert'], q['usd']['cert'])):.1f}",
                                    f"{v(lambda c, q: c['cmean']['cert']):.1f}", f"{v(lambda c, q: c['cavg']['cert']):.1f}",
                                    f"{v(lambda c, q: c['cond']['cert']):.1f}",
                                    f"{100 * max(c['cond']['viol_max'] for c in cells.values()):.1f}"]) + " \\\\")
    return ["\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}l r rrr rrr r@{}}", "\\toprule",
            "dataset & $R^2$ & box & median & mean-centred & cond.\\ mean & compl.\\ avg. & interval & viol. \\\\", "\\midrule"] + rows + \
        ["\\bottomrule", "\\end{tabular}"]


def main() -> int:
    T.mkdir(parents=True, exist_ok=True)
    for fn, lines in (("validity_iid_table.tex", validity()), ("covertype_cells_table.tex", covertype()),
                      ("adult_diag_table.tex", adult()), ("latency_table.tex", latency()),
                      ("amendments_table.tex", amendments()), ("selective_table.tex", selective()),
                      ("mechanisms_table.tex", mechanisms()), ("strict_table.tex", strict())) + \
            ((("model_agnostic_table.tex", model_agnostic()),) if (C / "u1_model_agnostic.json").exists() else ()) + \
            ((("simul_table.tex", simul()),) if (C / "u1_simultaneous.json").exists() else ()) + \
            ((("correctness_table.tex", correctness()),) if (C / "u1_correctness_target.json").exists() else ()) + \
            ((("t1_table.tex", t1_table()),) if Path("research/breakthrough/t1/t1_posthoc_canonical.json").exists() else ()):
        (T / fn).write_text("\n".join(lines) + "\n")
        print(f"saved -> {T / fn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
