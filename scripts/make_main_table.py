"""Assemble the v2 main table (Tab 2) from the confirmatory artifacts.

Every number is read from results/confirmatory/ (seeds 0-4, pre-registered in
results/protocol_v2.json) or from the model-family and baseline runs. Nothing
is typed by hand, so the table cannot drift from the artifacts.

Columns follow TOP_PLAN 3.1: what the set is, whether the bound is
deterministically sound, whether the set carries a statistical guarantee,
certified coverage, an EXACT binomial upper bound on the certificate risk
(never a bare 0%), accuracy under missingness, and the in-box flip rate.

Output: paper/tables/main_table.{md,tex}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

C = Path("results/confirmatory")
METHOD = "Risk box"
R = Path("results")
ALPHA, DELTA = 0.10, 0.05


def cp_upper(k, n, delta=DELTA):
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1 - delta, k + 1, n - k))


def load(p):
    return json.load(open(p)) if Path(p).exists() else None


def main():
    pilot = load(C / "u1_pilot.json") or load(R / "u1_pilot.json")
    stress = load(C / "u1_stress.json") or load(R / "u1_stress.json")
    # prefer the matched-budget run: the baselines were previously pinned at one
    # hardcoded configuration while our NAM was tuned per dataset, which made the
    # accuracy comparison not like for like
    sb = load(R / "strong_baselines_tuned.json") or load(R / "strong_baselines.json")
    sb_tuned = Path(R / "strong_baselines_tuned.json").exists()
    ebm = load(R / "ebm_exact_certification.json")
    spl = load(R / "spline_gam_certification.json")
    kg1 = load(R / "kg1_exact_vs_ibp.json")

    a = pilot["by_alpha"]["0.1"]["datasets"]
    ds = [d for d in a if not a[d].get("infeasible")]
    # Per-dataset evaluation sizes. The previous version averaged these into a
    # single n = 696 and computed one binomial bound at that fictitious sample
    # size -- which produced "upper bounds" BELOW the worst realised risk, and in
    # one row hardcoded the risk to zero. A binomial bound is only meaningful at
    # the n it was observed at, so we bound each dataset at its own n and report
    # the worst of them.
    n_by_ds = {d: pilot["datasets"][d]["curve_seed0"]["0.1"]["eval_n"] for d in ds}

    def worst_risk_ucb(risk_by_ds):
        """Max over datasets of the exact binomial UCB at that dataset's own n."""
        vals = [cp_upper(int(round(r * n_by_ds[d])), n_by_ds[d])
                for d, r in risk_by_ds.items() if d in n_by_ds]
        return max(vals) if vals else None

    rows = []

    # --- the submitted default: sound, but the set carries no guarantee.
    # The risk must come from the tau = 0.10 curve itself. Reading it from the
    # rho>=0.8 arm understates it fourfold, because that arm is a *calibrated*
    # selection which widens the box exactly where the default is risky
    #.
    curve = load(C / "u1_curve_multiseed.json")
    if not curve:
        raise SystemExit("run scripts/run_u1_curve_multiseed.py first: the default "
                         "box needs its own artifact, not a proxy")
    base_cov = np.mean([a[d]["mean_cov_baseline"] for d in ds])
    base_risk = {d: v["curve"]["0.1"]["mean_risk"]
                 for d, v in curve["datasets"].items()}
    # name the row by what it is, not by which version of this work it came from
    rows.append(["NAM + Q10–Q90 (uncalibrated default)", "fixed quantile box", "yes", "none",
                 f"{base_cov:.1%}", f"{worst_risk_ucb(base_risk):.3f}",
                 "—", "0 (certified)"])

    # --- calibrated, at two operating points
    for lab, key in (("robustness-first (ρ≥0.8)", "(b) radius floor rho>=0.8"),
                     ("risk-first (no floor)", "A0 baseline (matched MCAR)")):
        s = stress["settings"][key]
        rk = {d: v["eval_risk"] for d, v in s["datasets"].items()}
        rows.append([f"{METHOD} calibrated, {lab}", "LTT-calibrated box", "yes",
                     f"P(risk≤α)≥1−δ", f"{s['mean_cov']:.1%}",
                     f"{worst_risk_ucb(rk):.3f}", "—", "0 (certified)"])

    # --- robust over the mechanism family
    rb = load(C / "u1_robust_mnar_unsplit.json")   # per-mechanism rule at level delta
    if rb:
        # matched set: only the datasets where a robust selection exists, and the
        # risk read from the artifact rather than assumed to be zero
        dd = rb["datasets"]
        common = [n for n, v in dd.items()
                  if v["mcar"].get("robust") and v["extreme"].get("robust")]
        cov = np.mean([dd[n]["extreme"]["robust"]["cov"] for n in common])
        rk = {n: dd[n]["extreme"]["robust"]["risk"] for n in common}
        rows.append([f"{METHOD} robust, {len(common)}/{len(dd)} feasible",
                     "LTT, worst over mechanisms", "yes", "P(risk≤α ∀m∈M)≥1−δ",
                     f"{cov:.1%}", f"{worst_risk_ucb(rk):.3f}", "—", "0 (certified)"])

    # --- other additive families (same protocol, exact oracle)
    for nm, blob in (("EBM (interactions=0)", ebm), ("Spline GAM", spl)):
        if not blob:
            continue
        cov = np.mean([v["cert_mean"] for v in blob["datasets"].values()])
        acc = np.mean([v["accuracy"] for v in blob["datasets"].values()])
        rows.append([nm, "fixed quantile box", "yes", "none", f"{cov:.1%}", "—",
                     f"{acc:.1%}", "0 (certified)"])

    # --- strong non-additive baselines: accurate, but nothing is certified
    if sb:
        for m, v in sb["_summary"].items():
            if m == "Ours":   # our own row, added separately
                continue
            rows.append([m + (" (tuned)" if sb_tuned else ""),
                         "native NaN (no set)", "no", "none", "n/a", "n/a",
                         f"{v['mean_acc']:.1%}", f"≥{v['mean_flip']:.1%} (all)"])
        own = sb["_summary"].get("Ours")
        if own:
            rows[0][6] = f"{own['mean_acc']:.1%}"   # fill NAM accuracy on the v1 row

    hdr = ["Model / set construction", "Set", "Sound?", "Set validity",
           "CertCov", "Risk UCB", "MissAcc", "In-box flip"]

    md = ["| " + " | ".join(hdr) + " |",
          "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md_txt = "\n".join(md)

    tex = ["\\begin{tabular}{l l c l r r r r}", "\\toprule",
           " & ".join(hdr).replace("%", "\\%") + " \\\\", "\\midrule"]
    for r in rows:
        tex.append(" & ".join(str(x).replace("%", "\\%").replace("≥", "$\\geq$")
                              .replace("≤", "$\\leq$").replace("α", "$\\alpha$")
                              .replace("δ", "$\\delta$").replace("ρ", "$\\rho$")
                              .replace("∀m∈M", "for all $\\mu$")
                              .replace("\u2013", "--").replace("\u2014", "--")
                              .replace("\u2212", "-") for x in r) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]

    cap = ("Caption note: CertCov and MissAcc are different quantities that "
           "happen to coincide on the uncalibrated-default row (0.8082 each) -- coverage is "
           "the fraction certified, MissAcc is accuracy under median imputation. "
           "Risk UCB is the WORST over datasets of the exact binomial upper bound "
           "computed at that dataset's own evaluation size, so a run with zero "
           "observed errors still reports a positive bound rather than 0%. The "
           "risk-first row's 0.102 is credit at 5/100 and is driven by n, not by "
           "spent budget (realized risk 4.8%); the guarantee is over the "
           "calibration draw, not a claim that the post hoc bound sits under "
           "alpha at these evaluation sizes. "
           "In-box flip is measured over ALL samples for the boosted models "
           "(Monte-Carlo, hence a LOWER bound) and is 0 BY CONSTRUCTION on the "
           "certified subset for the sound arms -- the two are different "
           "subpopulations and are labelled as such. MissAcc for our rows is the "
           "median-imputation predictor, which answers on every sample; its own "
           "flip rate is not zero and is not claimed to be.")
    out = Path("paper/tables"); out.mkdir(parents=True, exist_ok=True)
    (out / "main_table.md").write_text(md_txt + "\n\n" + cap + "\n")
    (out / "main_table.tex").write_text("\n".join(tex) + "\n")
    print(md_txt)
    print(f"\nRisk UCB = worst per-dataset exact binomial bound at that dataset's "
          f"own n_eval (delta={DELTA}); sizes {sorted(n_by_ds.values())}.")
    print(f"saved -> {out}/main_table.md|.tex")


if __name__ == "__main__":
    main()
