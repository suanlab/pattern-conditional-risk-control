"""Assemble the additive-family certification table (Tab. 1) from artifacts.

The table was previously hand-typed, which left 36 cells outside the reach of
verify_v2_numbers.py and bolded the NAM column in every row -- including the six
rows where another family certifies more. Here every cell is
read from an artifact and the bold marks the row maximum, which is what a reader
assumes bold means.

Sources:
  results/kg1_exact_vs_ibp.json          NAM under IBP and under the exact oracle
  results/ebm_exact_certification.json   pure-additive EBM, same protocol
  results/spline_gam_certification.json  cubic-spline GAM, same protocol

Output: paper/tables/family_table.tex
"""
from __future__ import annotations

import json
from pathlib import Path

ORDER = ["breast_cancer", "credit", "adult", "heart_disease", "diabetes",
         "spambase", "phoneme", "ilpd", "cylinder_bands"]


def load(p):
    return json.load(open(p)) if Path(p).exists() else None


def main() -> int:
    kg1 = load("results/kg1_exact_vs_ibp.json")
    ebm = load("results/ebm_exact_certification.json")
    spl = load("results/spline_gam_certification.json")
    if not (kg1 and ebm and spl):
        raise SystemExit("missing an artifact; run the family experiments first")

    rows = []
    for name in ORDER:
        k = kg1["datasets"].get(name)
        if not k:
            continue
        vals = [100 * k["ibp_cert_mean"], 100 * k["exact_cert_mean"]]
        for blob in (ebm, spl):
            rec = blob["datasets"].get(name)
            vals.append(100 * rec["cert_mean"] if rec else None)
        rows.append((name, vals))

    # bold the row maximum among the three exact-oracle families; IBP is a
    # different bound computation and is shown for contrast, not comparison.
    tex = ["\\begin{tabular}{lrrrr}", "\\toprule",
           "Dataset & NAM (IBP) & NAM (exact) & EBM & Spline GAM \\\\", "\\midrule"]
    for name, vals in rows:
        exact = [v for v in vals[1:] if v is not None]
        best = max(exact) if exact else None
        cells = []
        for i, v in enumerate(vals):
            if v is None:
                cells.append("--")
            elif i > 0 and best is not None and abs(v - best) < 1e-9:
                cells.append(f"\\textbf{{{v:.1f}}}")
            else:
                cells.append(f"{v:.1f}")
        tex.append(f"{name.replace('_', chr(92) + '_')} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]

    out = Path("paper/tables/family_table.tex")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(tex) + "\n")

    n_nam_best = sum(1 for _, v in rows
                     if v[1] is not None and v[1] >= max(x for x in v[1:] if x is not None))
    print(f"saved -> {out}  ({len(rows)} rows; NAM(exact) is best on "
          f"{n_nam_best}/{len(rows)})")
    exact_all = [x for _, v in rows for x in v[1:2] if x is not None]
    print(f"NAM(exact) range {min(exact_all):.1f}-{max(exact_all):.1f}%")
    for lbl, idx in (("EBM", 2), ("Spline", 3)):
        vv = [v[idx] for _, v in rows if v[idx] is not None]
        print(f"{lbl} range {min(vv):.1f}-{max(vv):.1f}%")
    return 0


if __name__ == "__main__":
    main()
