"""Cross-check every v2 number claimed in the docs against its artifact.

The v1 pipeline has scripts/verify_paper_numbers.py + `make verify`. The v2
claims live in docs/u1_theorem_sketch.md, docs/v2_paper_skeleton.md and
paper/tables/main_table.md, and until now nothing stopped them drifting from
results/*.json. This script closes that gap: each claim below is stated as a
value plus the artifact expression that must produce it, and every mismatch is
reported. Numbers are checked to the precision they are quoted at.

It also re-derives the two closed-form propositions (U2 feasibility floor and
the Clopper-Pearson bound behind it) rather than trusting the prose.

Exit code is non-zero if any check fails, so this can gate a commit.

Usage:
    python3 -u scripts/verify_v2_numbers.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

R = Path("results")
C = R / "confirmatory"
FAIL, PASS = [], []


REQUIRED = [
    C / "u1_pilot.json", C / "u1_stress.json", C / "u1_robust_mnar.json",
    C / "u1_acquisition.json", C / "u1_curve_multiseed.json", C / "u1_corB.json",
    C / "kg2_conformal_validity.json", C / "u1_loop_risk_step0.json",
    C / "u1_loop_calibration.json", C / "u1_model_seeds.json",
    C / "u1_k_sweep.json", C / "u1_mc_baseline.json",
    C / "u1_bootstrap_ci.json", C / "u1_what_does_the_work.json",
    Path("results/protocol_v2.json"),
    R / "strong_baselines_tuned.json", R / "u1_multiclass_exact.json",
    Path("paper/tables/main_table.tex"), Path("paper/tables/family_table.tex"),
    # the artifacts behind the current paper's headline claims (an external audit
    # showed that deleting them still let this script pass, because their checks sat
    # behind `if blob:`); every one is now required
    C / "u1_decisive.json", *[C / f"u1_decisive_seed{s}.json" for s in range(5)],
    C / "u1_decisive_ext.json", *[C / f"u1_decisive_ext_seed{s}.json" for s in range(5)],
    C / "u1_decisive_ext_summary.json", C / "u1_decisive_ext_counts.json",
    C / "u1_pattern.json", *[C / f"u1_pattern_seed{s}.json" for s in range(5)],
    C / "u1_pattern_validity_iid.json", C / "u1_mar.json", C / "u1_natural_adult.json", C / "u1_bin_exact.json",
    C / "u1_pattern_covertype.json", C / "u1_mar_v3_covertype.json", C / "u1_mar_partA_combined.json",
    C / "partB_degeneracy.json", C / "adult_seed0_knife_edge.json",
    *[C / f"u1_mar_v4_{d}.json" for d in ("phoneme", "spambase", "adult", "covertype")],
    *[C / f"u1_mar_v2_{d}.json" for d in ("phoneme", "spambase", "adult")],
    *[C / f"u1_mar_v3_{d}.json" for d in ("phoneme", "spambase", "adult")],
    *[C / f"u1_mar_violate_{d}.json" for d in ("phoneme", "spambase", "adult")],
    *[C / f"u1_mar_violate_eta{e}_{d}.json" for e in ("0.25", "0.5", "1.0") for d in ("phoneme", "spambase", "adult")],
    Path("results/protocol_decisive.json"), Path("results/protocol_pattern.json"), Path("results/protocol_mar.json"),
    R / "soundness_audit_exact.json", R / "soundness_audit_exact_v3.json", R / "verifier_fix_replay.json", R / "verifier_latency.json",
    *[C / f"u1_pattern_covertype_r{r}.json" for r in ("0.1", "0.3", "0.5")],
    *[Path(f"paper/tables/{t}.tex") for t in ("validity_iid_table", "covertype_cells_table", "adult_diag_table",
                                             "latency_table", "amendments_table", "selective_table", "mechanisms_table", "strict_table",
                                             "model_agnostic_table")],
    *[C / f"u1_mar_mech_{m}_{d}.json" for m in ("ccmv_mnar", "mar_noccmv") for d in ("phoneme", "spambase", "adult")],
    C / "u1_selective_accuracy.json", C / "u1_model_agnostic.json", C / "u1_natural_sick.json", C / "sick_degeneracy.json", C / "u1_pattern_adult_no_natural_missing.json",
    *[Path(f"paper/tables/{t}.tex") for t in ("decisive_table", "pattern_table", "mar_table", "mar_table_full_a", "mar_table_full_b", "mar_table_full_c",
                                             "mar_eta_table", "natural_table", "bin_exact_table", "mar_robust_table")],
    # the archive flattens paper/ecml/ into paper/
    next((q for q in (Path("paper/ecml/references_verified.json"), Path("paper/references_verified.json"))
          if q.exists()), Path("paper/ecml/references_verified.json")),
]


def schema_problem(p, blob):
    """Minimal structural expectations per artifact family; None if acceptable."""
    if not blob:
        return "empty"
    name = p.name
    if isinstance(blob, dict):
        for key in ("datasets", "cells"):
            if key in blob and not blob[key]:
                return f"empty '{key}'"
    if name.startswith("u1_pattern") and name.endswith(".json") and "validity" not in name and "covertype" not in name:
        if "no_natural_missing" in name:          # adult-only sensitivity analysis
            if list(blob.get("datasets", {})) != ["adult"] or len(blob["datasets"]["adult"]) != 9 or "_primary" not in blob:
                return "expected adult with 9 cells and a _primary block"
        elif len(blob.get("datasets", {})) != 9 or "_primary" not in blob:
            return "expected 9 datasets and a _primary block"
    if name.startswith(("u1_mar_v2_", "u1_mar_v3_")):
        d = name.split("_")[-1][:-5]
        if len(blob.get("datasets", {}).get(d, {})) < 6:
            return "expected at least 6 (gamma, alpha) cells"
    if name == "u1_bin_exact.json":
        if sum(len(v) for v in blob.get("datasets", {}).values()) != 6:
            return "expected 3 datasets x 2 cells"
    if name == "u1_decisive_ext_counts.json":
        cells = blob.get("cells", {})
        if len(cells) != 9 or not all("counts_per_seed" in a for c in cells.values() for v in c.values()
                                      for a in v.values() if isinstance(a, dict) and "cov" in a):
            return "expected 9 cells with per-seed counts"
    return None


def require_artifacts():
    """A missing artifact must FAIL, not silently delete its checks.

    Every numeric check below sits behind `if blob:`. With results/ deleted the
    script printed "ALL v2 CHECKS PASSED" on 14 closed-form checks and exited 0,
    so a deleted or renamed artifact was indistinguishable from a passing one.
    """
    missing = []
    for p in REQUIRED:
        p = Path(p)
        if not p.exists() or p.stat().st_size == 0:
            missing.append(str(p)); continue
        if p.suffix == ".json":
            try:
                blob = json.loads(p.read_text())
            except ValueError:
                missing.append(f"{p} (not valid JSON)"); continue
            # valid but empty or structurally wrong artifacts must fail too (an audit
            # found that `{}` passed, because every check sits behind `if blob:`)
            why = schema_problem(p, blob)
            if why:
                missing.append(f"{p} ({why})")
    if missing:
        print(f"{'='*72}\nv2 NUMBER VERIFICATION\n{'='*72}")
        for m in missing:
            print(f"  [FAIL] required artifact absent: {m}")
        print(f"{'-'*72}\n{len(missing)} artifacts missing. Run "
              f"scripts/run_confirmatory_v2.sh before verifying.")
        sys.exit(1)


def load(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def tex_has(*needles):
    """Assert a literal string appears in the paper source.

    The harness compares constants hard-coded in ITSELF against artifacts, which
    is a weaker relation than paper-against-artifacts: any drift between
    main_v2.tex and these constants was invisible. These checks close that gap
    for the numbers the paper leads with.
    """
    if not Path("paper/v2/main_v2.tex").exists():   # not shipped in the supplementary
        return
    src = Path("paper/v2/main_v2.tex").read_text()
    for s in needles:
        chk_bool(f"paper states {s!r}", s in src)


# the submitted build: paper/ecml/ (ECML PKDD 2027 journal track) in the repo; the
# supplementary flattens it into paper/
SUBMISSION_TEX = next((p for p in (Path("paper/ecml/main.tex"), Path("paper/main.tex")) if p.exists()),
                      Path("paper/ecml/main.tex"))



def commit_order_check(label, earlier, later):
    """A protocol-before-run claim is checkable only where the development history is present.

    Outside it (the supplementary archive, the public clean export) the check is reported as
    skipped, not counted as passed.
    """
    import subprocess as _s
    have = Path(".git").exists() and all(
        _s.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], capture_output=True).returncode == 0
        for c in (earlier, later))
    if not have:
        print(f"NOTE: commit-order check skipped (history not present): {label}")
        return
    chk_bool(label, _s.run(["git", "merge-base", "--is-ancestor", earlier, later],
                           capture_output=True).returncode == 0)

def sub_has(*needles):
    """Assert the SUBMITTED build states these, not just the neutral master.

    paper/v2 is the venue-neutral draft and paper/ecml is what readers read;
    the two can drift and only the second one is submitted.
    """
    if not SUBMISSION_TEX.exists():
        return
    import re as _re_ws
    src = " ".join(SUBMISSION_TEX.read_text().split())     # line breaks are layout, not content
    for s in needles:
        chk_bool(f"submission states {s!r}", " ".join(s.split()) in src)


def sub_lacks(*needles):
    """Anonymity and retraction guard on the submitted build."""
    if not SUBMISSION_TEX.exists():
        return
    src = SUBMISSION_TEX.read_text()
    for s in needles:
        chk_bool(f"submission omits {s!r}", s not in src)


def tex_lacks(*needles):
    """Assert a retracted or superseded string is GONE from the paper source."""
    if not Path("paper/v2/main_v2.tex").exists():   # not shipped in the supplementary
        return
    src = Path("paper/v2/main_v2.tex").read_text()
    for s in needles:
        chk_bool(f"paper no longer states {s!r}", s not in src)


def chk(name, got, want, tol, unit=""):
    ok = got is not None and abs(got - want) <= tol
    (PASS if ok else FAIL).append(
        f"{name}: claimed {want}{unit}, artifact {got if got is None else round(got, 4)}{unit}")
    return ok


def chk_bool(name, got, want=True):
    ok = (got == want)
    (PASS if ok else FAIL).append(f"{name}: claimed {want}, artifact {got}")
    return ok


def main() -> int:
    require_artifacts()
    # ---------- Prop. U2: re-derive the floor, do not trust the prose ----------
    # tol=0: the printed integer must be exactly the derived one. A tolerance of 1
    # here previously let the paper's 298 pass against the correct 299.
    delta = 0.05
    for alpha, claimed in ((0.1, 29), (0.05, 59), (0.02, 149), (0.01, 299)):
        n_req = np.log(1 / delta) / np.log(1 / (1 - alpha))
        chk(f"Prop U2 floor at alpha={alpha}", float(np.ceil(n_req)), claimed, 0.0)
        # and the printed integer itself must be the smallest n that actually works
        chk_bool(f"Prop U2 floor at alpha={alpha} is tight: CP(0,n)<=a<CP(0,n-1)",
                 bool(1 - delta ** (1 / claimed) <= alpha
                      and 1 - delta ** (1 / (claimed - 1)) > alpha))
    # the floor must equal the n at which a zero-error Clopper-Pearson bound hits alpha
    for alpha in (0.1, 0.05, 0.02, 0.01):
        n = int(np.ceil(np.log(1 / delta) / np.log(1 / (1 - alpha))))
        ucb0 = float(beta_dist.ppf(1 - delta, 1, n))     # k = 0 successes
        chk_bool(f"Prop U2 self-consistency alpha={alpha} (CP(0,n) <= alpha)",
                 bool(ucb0 <= alpha + 1e-9))
    # the corrected levels quoted in the paper for the two multiplicity penalties
    for label, dd, claimed in (("delta/P (P=2, robust arm)", 0.05 / 2, 36),
                               ("delta/|Lambda| (|Lambda|=13, loop)", 0.05 / 13, 53)):
        chk(f"Prop U2 floor under {label}",
            float(np.ceil(np.log(1 / dd) / np.log(1 / (1 - 0.10)))), claimed, 0.0)

    # ---------- P1 / radius frontier (confirmatory) ----------
    pilot = load(C / "u1_pilot.json")
    if pilot:
        a = pilot["by_alpha"]["0.1"]["datasets"]
        ds = [d for d in a if not a[d].get("infeasible")]
        npass = sum(1 for d in ds if a[d]["P1_pass"])
        chk("P1 datasets passing (confirmatory)", float(npass), 9.0, 0.0)
        gains = [a[d]["mean_cov_gain_pp"] for d in ds]
        chk("P1 min gain pp", float(min(gains)), 2.6, 0.15, "pp")
        chk("P1 max gain pp", float(max(gains)), 20.7, 0.15, "pp")
        chk_bool("P2 monotone on all datasets",
                 all(v["P2_monotone"] for v in pilot["datasets"].values()))
        chk("uncalibrated default mean coverage", float(np.mean(
            [a[d]["mean_cov_baseline"] for d in ds])), 0.809, 0.003)

    stress = load(C / "u1_stress.json")
    if stress:
        s = stress["settings"]
        for lab, claimed in (("(b) radius floor rho>=0.8", 0.803),
                             ("(b) radius floor rho>=0.5", 0.879),
                             ("A0 baseline (matched MCAR)", 0.941)):
            chk(f"radius frontier coverage [{lab}]", s[lab]["mean_cov"], claimed, 0.003)
            chk_bool(f"zero violations [{lab}]", s[lab]["n_violations"] == 0)
        sh = s["(a) P3 shift: calibrate MCAR -> test MNAR"]
        chk("P3 shift violations", float(sh["n_violations"]), 4.0, 0.0)

    # ---------- Prop. U3 robust ----------
    rb = load(C / "u1_robust_mnar.json")
    if rb:
        r = rb["_summary"]
        chk("naive MNAR violations", float(r["naive"]["extreme"]["violations"]), 4.0, 0.0)
        chk("robust MNAR violations", float(r["robust"]["extreme"]["violations"]), 0.0, 0.0)
        chk("robust MCAR violations", float(r["robust"]["mcar"]["violations"]), 0.0, 0.0)
        # values moved slightly when the MNAR reference median was taken from
        # training rather than the calibration split
        chk("robust MNAR coverage", r["robust"]["extreme"]["mean_cov"], 0.830, 0.004)
        chk("oracle MNAR coverage", r["oracle"]["extreme"]["mean_cov"], 0.846, 0.006)

    # ---------- acquisition ----------
    acq = load(C / "u1_acquisition.json")
    if acq:
        u = acq["settings"]["uniform cost"]["datasets"]
        m = {p: float(np.mean([v[p] for v in u.values()]))
             for p in ("greedy", "variance", "expcert", "random", "oracle")}
        chk("acq greedy (uniform)", m["greedy"], 1.42, 0.02)
        chk("acq random (uniform)", m["random"], 2.27, 0.02)
        chk("acq oracle (uniform)", m["oracle"], 1.21, 0.02)
        chk("greedy vs random saving", (1 - m["greedy"] / m["random"]) * 100, 37.4, 1.0, "%")
        chk("greedy over oracle", (m["greedy"] / m["oracle"] - 1) * 100, 17.2, 1.5, "%")
        chk("greedy=oracle fraction",
            acq["settings"]["uniform cost"]["mean_greedy_optimal_frac"], 0.822, 0.01)
        # the claim "no policy is clearly better" must stay true
        spread = (max(m[p] for p in ("greedy", "variance", "expcert"))
                  / min(m[p] for p in ("greedy", "variance", "expcert")) - 1) * 100
        chk_bool("policy spread under 10% (so 'no superiority' claim holds)",
                 bool(spread < 10.0))

    # ---------- strong baselines ----------
    # the tuned run is what the paper now cites; both are kept so the
    # "tuning changed nothing" claim can itself be checked
    sb = load(R / "strong_baselines_tuned.json")
    sb_pinned = load(R / "strong_baselines.json")
    if sb:
        s = sb["_summary"]
        chk("XGBoost acc (tuned)", s["XGBoost"]["mean_acc"], 0.771, 0.003)
        chk("LightGBM acc (tuned)", s["LightGBM"]["mean_acc"], 0.814, 0.003)
        chk("CatBoost acc (tuned)", s["CatBoost"]["mean_acc"], 0.805, 0.003)
        chk("Ours acc", s["Ours"]["mean_acc"], 0.808, 0.003)
        chk("XGBoost flip (tuned)", s["XGBoost"]["mean_flip"], 0.231, 0.004)
        chk("LightGBM flip", s["LightGBM"]["mean_flip"], 0.211, 0.004)
        chk("CatBoost flip (tuned)", s["CatBoost"]["mean_flip"], 0.214, 0.004)
        chk_bool("Ours in-box flip is exactly 0",
                 s["Ours"]["mean_flip"] == 0.0)
        # the point of the parity re-run: a matched search budget moved nothing
        if sb_pinned:
            sp = sb_pinned["_summary"]
            worst = max(abs(s[m]["mean_acc"] - sp[m]["mean_acc"])
                        for m in ("XGBoost", "LightGBM", "CatBoost"))
            chk("largest accuracy move from tuning the baselines",
                float(100 * worst), 0.1, 0.06, "pp")
            order_t = sorted(("XGBoost", "LightGBM", "CatBoost"),
                             key=lambda m: -s[m]["mean_acc"])
            order_p = sorted(("XGBoost", "LightGBM", "CatBoost"),
                             key=lambda m: -sp[m]["mean_acc"])
            chk_bool("tuning left the baseline ordering unchanged", order_t == order_p)
        gap = s["LightGBM"]["mean_acc"] - s["Ours"]["mean_acc"]
        chk("accuracy gap to best baseline", gap * 100, 0.5, 0.15, "pp")

    # ---------- model families ----------
    for f, nm, lo_c, hi_c in ((R / "ebm_exact_certification.json", "EBM", 59.2, 92.2),
                              (R / "spline_gam_certification.json", "spline", 54.9, 89.7)):
        blob = load(f)
        if blob:
            c = [v["cert_mean"] * 100 for v in blob["datasets"].values()]
            chk(f"{nm} min cert", float(min(c)), lo_c, 0.15, "%")
            chk(f"{nm} max cert", float(max(c)), hi_c, 0.15, "%")

    kg1 = load(R / "kg1_exact_vs_ibp.json")
    if kg1:
        ex = [v["exact_cert_mean"] * 100 for v in kg1["datasets"].values()]
        chk_bool("exact verifier >= 50% on all 9", bool(min(ex) >= 50.0))
        chk("exact min cert", float(min(ex)), 67.1, 0.15, "%")
        chk("exact max cert", float(max(ex)), 93.6, 0.15, "%")

    aud = load(R / "soundness_audit_exact.json")
    if aud:
        chk("soundness audit cases", float(aud["n_cases"]), 10008.0, 0.0)
        chk_bool("zero soundness violations",
                 all(v == 0 for v in aud["soundness_violations"].values()))
    # the audit the paper cites: current verifier, oracle with the pruning fix
    # (the v2 run reported a 1.2e-3 completeness gap that was an oracle enclosure with Lmin > Umin)
    a3 = load(R / "soundness_audit_exact_v3.json")
    if a3:
        chk("audit v3: cases (paper: 10,008)", float(a3["n_cases"]), 10008.0, 0.0)
        chk_bool("audit v3: zero soundness violations at every tolerance", all(v == 0 for v in a3["soundness_violations"].values()))
        chk_bool("audit v3: largest soundness excess at most 1.1e-11 (appendix)", 1e11 * a3["max_soundness_deviation"] <= 1.1)
        chk_bool("audit v3: worst soundness case has values below 7.3e3 (appendix: up to 7e3)",
                 max(abs(x) for x in a3["worst_soundness_case"]["exact"]) < 7.3e3)
        chk("audit v3: completeness deviation (paper: inside the enclosure)", a3["max_completeness_deviation"], 0.0, 0.0)
        chk_bool("audit v3: enclosure width at most 1e-8 and every enclosure converged",
                 a3["max_oracle_enclosure_width"] <= 1e-8 and a3["unconverged_enclosures"] == 0)
        chk_bool("audit v3: no fallback to the Lipschitz grid", a3.get("n_fallback") == 0)
        sub_has("by at most $1.1 \\times 10^{-11}$", "never looser than the oracle's enclosure", "whose width is at most $10^{-8}$")
        sub_lacks("$1.2 \\times 10^{-3}$", "$9.1 \\times 10^{-12}$")

    # ---------- learned AFA (protocol P-a) ----------
    la = load(R / "u1_learned_afa.json")
    if la and "_summary" in la:
        chk("learned selector acquisitions", la["_summary"]["mean_learned"], 2.00, 0.02)
        chk("greedy acquisitions (same subset)", la["_summary"]["mean_greedy"], 1.59, 0.02)
        # the figure used to rescale the learned bar and the prose reported the
        # rescaled number as measured; both builds must now say so
        # the related-work clusters two review rounds asked for, and the method
        # name Table 1 has always used but no sentence defined
        sub_has("jeary2024vrcp", "patel2024cpo", "zaffalon2002credal", "corani2008ncc2",
                "choi2012sdp", "bertsimas2021probabilistic")
        # the official 2027 pack is published (2026-09-15); no year override
        sub_has("\\documentclass[pdflatex,sn-mathphys-ay]{sn-jnl}",
                "geifman2017sgr", "karlas2020certain",
                "globerson2006nightmare", "angelopoulos2024crc")
        sub_lacks("Calibox", "\\renewcommand{\\@conferenceyear}")
        sub_has("needs $2.00$ against $1.59$",            # measured, paired contrast
                "($4.8$ errors in\n$100$ records, rounded to $5$)")            # why Risk UCB > alpha
        chk_bool("learned policy is WORSE than greedy (objective mismatch)",
                 not la["_summary"]["learned_better"])
        chk_bool("learned loses on every dataset",
                 all(v["diff"] > 0 for v in la["datasets"].values()))

    # ---------- P-b system comparison ----------
    sc = load(R / "system_comparison.json")
    if sc and "_summary" in sc:
        s0, s4 = sc["_summary"]["0"], sc["_summary"]["4"]
        chk("P-b ours acc at budget 0", s0["ours"], 0.735, 0.004)
        chk("P-b masked-MLP acc at budget 2", sc["_summary"]["2"]["masked_mlp"], 0.762, 0.004)
        chk("P-b cert coverage at budget 4", s4["ours_cert_cov"], 1.0, 0.001)
        # the honest claim is a tie, so guard against silently drifting to a win
        gaps = [abs(sc["_summary"][b]["ours"] - sc["_summary"][b]["masked_mlp"])
                for b in sc["_summary"]]
        chk_bool("P-b accuracy is a tie (max gap < 2pp, so no advantage claimed)",
                 bool(max(gaps) < 0.02))
        chk_bool("NeuMiss is never the best system",
                 all(sc["_summary"][b]["neumiss"] <= max(sc["_summary"][b]["ours"],
                     sc["_summary"][b]["masked_mlp"]) for b in sc["_summary"]))

    # ---------- multiclass (if present) ----------
    mc = load(R / "u1_multiclass.json")
    if mc and "_summary" in mc:
        chk_bool("multiclass risk within alpha", mc["_summary"]["risk_within_alpha"])
        chk_bool("multiclass monotone", mc["_summary"]["all_monotone"])
        chk_bool("multiclass is genuinely multiclass (K>2)", mc["K"] > 2)

    # ---------- the abstract's headline: the DEFAULT [Q10,Q90] box ----------
    # This is the claim the paper leads with, and until the internal audit log (B2) nothing
    # checked it -- the quoted figures came from the rho>=0.8 *calibrated* arm,
    # which selects a wider box than the default wherever the default is risky.
    cm = load(C / "u1_curve_multiseed.json")
    if cm:
        s = cm["_summary_default_box"]
        chk("default box mean risk", s["mean_risk"], 0.0015, 0.0002)
        chk("default box max risk", s["max_risk"], 0.0052, 0.0002)
        chk("default box coverage", s["mean_cov"], 0.809, 0.002)
        chk("default box worst-case budget fraction (paper: at most 5.2%)",
            s["max_budget_fraction"], 0.052, 0.002)
        chk_bool("default box never exceeds alpha (so we must NOT call it unsafe)",
                 s["n_datasets_over_budget"] == 0)
        # and the matched-radius comparison the paper now leads with
        st = load(C / "u1_stress.json")
        if st:
            r08 = st["settings"]["(b) radius floor rho>=0.8"]["datasets"]
            chk("rho>=0.8 calibrated max risk", max(v["eval_risk"] for v in r08.values()),
                0.0052, 0.0002)
            chk("heart_disease at rho>=0.8 goes to zero",
                r08["heart_disease"]["eval_risk"], 0.0, 1e-9)
            # With rho = 0.80 on the chain and masks paired, the rho>=0.8 arm
            # SELECTS the default box on most datasets, so the worst-case risk is
            # identical. The paper previously claimed a fourfold reduction here;
            # it came from comparing arms drawn on different mask streams.
            cal_max = max(v["eval_risk"] for v in r08.values())
            chk("matched-radius worst-case ratio (paper: no improvement)",
                s["max_risk"] / cal_max if cal_max else float("inf"), 1.0, 0.02)
            n_same = sum(1 for d, v in r08.items() if abs(v["rho"] - 0.80) < 1e-9)
            chk("datasets where the rho>=0.8 arm selects the default box exactly",
                float(n_same), 7.0, 0.0)

    # ---------- Prop. loop: the acquisition loop is NOT covered by Thm U1 ----------
    lr = load(C / "u1_loop_risk_step0.json")
    if lr:
        ds = lr["datasets"]
        worse = sum(1 for v in ds.values() if v["R_loop"] > v["R_step0"] + 1e-12)
        chk("datasets where loop risk exceeds calibrated step-0 risk", float(worse), 5.0, 0.0)
        chk("worst loop risk (phoneme)", ds["phoneme"]["R_loop"], 0.174, 0.002)
        chk_bool("worst loop risk exceeds alpha (this is the defect, not a typo)",
                 bool(ds["phoneme"]["R_loop"] > 0.10))
    lc = load(C / "u1_loop_calibration.json")
    if lc:
        ds = lc["datasets"]
        nseed = len(lc["_seeds"])
        for lab, claimed in (("step0", 8), ("loop", 0), ("loop_bf", 0)):
            v = sum(d[lab]["violations"] or 0 for d in ds.values())
            chk(f"loop budget violations, {lab} rule (out of {len(ds)*nseed} cells)",
                float(v), float(claimed), 0.0)
        mono = np.mean([d["mono_loop_frac"] for d in ds.values()])
        chk("fraction of cells where loop risk is monotone in tau", float(mono), 0.76, 0.01)
        chk_bool("loop risk is NOT always monotone, so fixed-sequence cannot be used",
                 bool(mono < 1.0))
        # matched set only: the tightened level drops one dataset, and averaging
        # 9 against 8 is exactly the defect H1 flagged in the robust arm
        matched = [n for n, v in ds.items()
                   if all(v[l]["mean_acq"] is not None
                          for l in ("step0", "loop", "loop_bf"))]
        chk("datasets feasible under every loop rule", float(len(matched)), 8.0, 0.0)
        for lab, claimed in (("step0", 0.43), ("loop", 0.71)):
            acq = np.mean([ds[n][lab]["mean_acq"] for n in matched])
            chk(f"mean acquisitions under {lab}, matched set", float(acq), claimed, 0.01)
        chk_bool("heart_disease is infeasible under delta/|Lambda|",
                 ds["heart_disease"]["loop_bf"]["tau_hat"] is None)

    # ---------- robust arm: means must be over a MATCHED dataset set ----------
    rb = load(C / "u1_robust_mnar.json")
    if rb:
        ds = rb["datasets"]
        common = [n for n, v in ds.items()
                  if v["mcar"].get("robust") and v["extreme"].get("robust")]
        chk("datasets with a robust selection (heart_disease has none)",
            float(len(common)), 8.0, 0.0)
        chk_bool("heart_disease is the one without a robust selection",
                 "heart_disease" not in common)
        prem = np.mean([ds[n]["mcar"]["naive"]["cov"] - ds[n]["mcar"]["robust"]["cov"]
                        for n in common]) * 100
        gap = np.mean([ds[n]["extreme"]["oracle"]["cov"] - ds[n]["extreme"]["robust"]["cov"]
                       for n in common]) * 100
        chk("robust MCAR coverage premium, matched set", float(prem), 9.2, 0.15, "pp")
        chk("robust gap to oracle, matched set", float(gap), 1.05, 0.15, "pp")

    # ---------- ablation rows: now all from the confirmatory run ----------
    kg2 = load(C / "kg2_conformal_validity.json")
    if kg2:
        costs = [100 * (c["conformal"]["cert_coverage"] - c["marginal"]["cert_coverage"])
                 for v in kg2["datasets"].values() for a, c in v.items()
                 if a == "alpha_0.1"]
        chk("conformal coverage cost at alpha=0.10, best cell",
            float(max(costs)), -0.3, 0.1, "pp")
        chk("conformal coverage cost at alpha=0.10, worst cell",
            float(min(costs)), -24.1, 0.1, "pp")
        chk_bool("conformal artifact records its seed set", "_seeds" in kg2)
        chk("datasets behind the conformal ablation row (confirmatory: 9)",
            float(len(kg2["datasets"])), 9.0, 0.0)
        chk_bool("conformal calibration costs coverage on balance",
                 bool(np.mean(costs) < 0))
    cb = load(C / "u1_corB.json")
    if cb:
        q1 = cb["settings"]["Q1 matched MCAR (does grouping fix per-group risk?)"]
        chk("grouping ablation: datasets, not groups", float(q1["n"]), 6.0, 0.0)
        chk("datasets infeasible at delta/B (must be shown, not dropped)",
            float(q1.get("n_infeasible", -1)), 3.0, 0.0)
        chk("marginal datasets with a group over budget",
            float(q1["marginal_group_violations"]), 2.0, 0.0)
        chk("grouped datasets with a group over budget",
            float(q1["grouped_group_violations"]), 0.0, 0.0)
        chk("grouping coverage cost", 100 * (q1["marginal_mean_cov"] - q1["grouped_mean_cov"]),
            3.2, 0.1, "pp")
        q2 = cb["settings"]["Q2 MCAR->MNAR shift (grouping should NOT fix it)"]
        chk_bool("grouping does NOT repair the mechanism shift",
                 bool(q2["grouped_group_violations"] > 0))

    # ---------- M1: does the conclusion survive retraining the model? ----------
    ms = load(C / "u1_model_seeds.json")
    if ms and "_summary" in ms:
        s = ms["_summary"]
        chk("model-seed cells over alpha", float(s["n_cells_over_alpha"]), 4.0, 0.0)
        chk("model-seed cells total", float(s["n_retrained_cells"]), 225.0, 0.0)
        chk("model-seed violation rate", s["cell_violation_rate"], 0.018, 0.002)
        chk_bool("violation rate stays within delta under retraining",
                 s["violation_rate_within_delta"])
        chk_bool("calibration still raises coverage under every retraining",
                 s["coverage_gain_positive_everywhere"])
        chk("smallest coverage gain over all retrainings",
            s["min_coverage_gain_pp"], 1.3, 0.1, "pp")
        # the full-scale study is the only place the guarantee is ESTABLISHED
        # rather than merely not contradicted: the exact binomial bound on the
        # observed violation rate has to sit below delta
        ub = float(beta_dist.ppf(0.95, s["n_cells_over_alpha"] + 1,
                                 s["n_retrained_cells"] - s["n_cells_over_alpha"]))
        chk("exact binomial UB on the model-seed violation rate", ub, 0.040, 0.002)
        chk_bool("pooled bound is below delta", bool(ub <= 0.05))
        # ... and the cluster-aware one is not, which is the honest reading
        chk("cluster bootstrap upper bound", s["cluster_bootstrap_upper_95"], 0.053, 0.003)
        chk_bool("cluster-aware bound does NOT establish control",
                 not s["cluster_bound_within_delta"])
        chk("datasets carrying any violation", float(s["n_datasets_with_any_violation"]),
            1.0, 0.0)
        # tighter than per-dataset: all of them are ONE calibration split
        chk("distinct (dataset, cal split) pairs behind the violations",
            float(s["n_distinct_violating_splits"]), 1.0, 0.0)
        # This correction lived in the v2 master for a whole round while the
        # SUBMITTED build still claimed establishment, and nothing checked it.
        tex_has("has no power to establish it")
        sub_has("cannot establish the")
        for tex in (tex_lacks, sub_lacks):
            tex("the only place we can claim the guarantee is")
        chk("datasets in the model-seed study", float(s["n_datasets"]), 9.0, 0.0)
        chk("coverage sd across retrainings", s["max_coverage_sd_pp"], 2.89, 0.1, "pp")
        chk("worst retrained default-box risk", s["max_default_box_risk"], 0.0129, 0.0005)
        chk_bool("default box still spends a small share of the budget when retrained",
                 bool(s["max_default_box_risk"] <= 0.10))

    # ---------- Tab. 1 must be generated, and bold must mean row maximum ----------
    ft = Path("paper/tables/family_table.tex")
    if ft.exists():
        body = [l for l in ft.read_text().splitlines() if l.strip().endswith("\\\\")
                and "Dataset" not in l]
        bad = []
        for line in body:
            cells = [c.strip() for c in line.split("&")]
            vals = []
            for c in cells[1:]:
                t = c.replace("\\textbf{", "").replace("}", "").replace("\\\\", "").strip()
                vals.append(float(t) if t not in ("--", "") else None)
            exact = [v for v in vals[1:] if v is not None]
            bolded = [v for c, v in zip(cells[1:], vals) if "textbf" in c]
            if exact and bolded and abs(bolded[0] - max(exact)) > 1e-9:
                bad.append(cells[0])
        chk("Tab.1 bolds the row maximum in every row", float(len(bad)), 0.0, 0.0)

    # ---------- the dominance claim must stay false-if-false ----------
    # reload: `acq` is rebound to a float in the loop-calibration block above
    acq_blob = load(C / "u1_acquisition.json")
    if acq_blob:
        for lab, claimed in (("uniform cost", 3), ("heterogeneous cost", 4)):
            dd = acq_blob["settings"][lab]["datasets"]
            beaten = sum(1 for r in dd.values()
                         if float(r["greedy"]) > min(float(r["variance"]),
                                                     float(r["expcert"]),
                                                     float(r["random"])) + 1e-9)
            chk(f"datasets where greedy is beaten ({lab})",
                float(beaten), float(claimed), 0.0)
        chk("acquisition datasets (only those with uncertified samples)",
            float(len(acq_blob["settings"]["uniform cost"]["datasets"])), 7.0, 0.0)

    # ---------- k sweep: does the alpha/k contrast actually bite? ----------
    ks = load(C / "u1_k_sweep.json")
    if ks:
        b = ks["by_k"]
        for k, cov, gap, nds in (("1", 0.962, 12.7, 9), ("2", 0.875, 24.1, 9),
                                 ("4", 0.714, 35.8, 9), ("8", 0.607, 43.0, 7)):
            chk(f"k={k} our coverage", b[k]["mean_ours_cov"], cov, 0.003)
            chk(f"k={k} gap over conformal", b[k]["gap_pp"], gap, 0.15, "pp")
            chk(f"k={k} datasets (d>k)", float(b[k]["n_datasets"]), float(nds), 0.0)
            chk_bool(f"k={k} our risk within alpha", bool(b[k]["max_ours_risk"] <= 0.10))
        chk_bool("the alpha/k contrast grows with k", ks["_summary"]["gap_grows_with_k"])

    # ---------- is the exact bound load-bearing in calibrated mode? ----------
    mc = load(C / "u1_mc_baseline.json")
    if mc and "_summary" in mc:
        s = mc["_summary"]
        gap = (s["exact_nam"]["mean_cov"] - s["mc_nam"]["mean_cov"]) * 100
        chk("exact vs MC coverage gap on the same model", float(gap), 0.0, 1.0, "pp")
        chk_bool("both certificates respect the budget",
                 bool(s["exact_nam"]["violations"] == 0
                      and s["mc_nam"]["violations"] == 0))

    # ---------- multiclass: is the degeneracy the bound, or the argmax rule? ----------
    mcl = load(R / "u1_multiclass.json")
    mcx = load(R / "u1_multiclass_exact.json")
    if mcl and mcx:
        a, b = mcl["_summary"], mcx["_summary"]
        chk("multiclass gain, exact pairwise bound", b["mean_cov_gain_pp"], 23.1, 0.15, "pp")
        chk("default box lifted by exactness",
            100 * (b["mean_cov_baseline"] - a["mean_cov_baseline"]), 3.6, 0.15, "pp")
        # the point: exactness helps the default box and does NOT undo degeneracy
        chk_bool("degenerate under BOTH the loose and the exact rule",
                 a["mean_cov_selected"] == 1.0 and b["mean_cov_selected"] == 1.0)
        chk_bool("exact multiclass risk still within alpha", b["risk_within_alpha"])

    # ---------- baselines must get the same tuning budget we gave ourselves ----------
    sbt = load(R / "strong_baselines_tuned.json")
    if sbt:
        one = next(iter(sbt["datasets"].values()))
        for m in ("XGBoost", "LightGBM", "CatBoost"):
            hp = one[m].get("hyperparameters", {})
            chk_bool(f"{m} was tuned, not pinned", bool(hp.get("tuned")))
            chk(f"{m} search budget matches the NAM's",
                float(hp.get("n_configs", 0)), 15.0, 0.0)
        own = one.get("Ours", {})
        chk_bool("our flip rate is flagged as not measured",
                 own.get("flip_rate_is_measured") is False)

    # ---------- bootstrap intervals: which claims survive ----------
    bs = load(C / "u1_bootstrap_ci.json")
    if bs:
        cl = bs["claims"]
        for key, mean, tol in (
                ("no floor vs rho>=0.8 (pp coverage)", 13.8, 0.15),
                ("robust MCAR premium (pp)", 9.2, 0.15),
                ("robust vs oracle under MNAR (pp)", 1.05, 0.15),
                ("grouping coverage cost (pp)", 3.2, 0.15),
                ("exact vs MC certificate (pp coverage)", 0.11, 0.05),
                ("ours vs conformal at k=8 (pp coverage)", 43.0, 0.2)):
            chk(f"CI mean [{key}]", cl[key]["mean"], mean, tol)
        # the claims the paper must NOT assert
        for key in ("greedy vs myopic-optimal (acquisitions)",
                    "greedy vs information-driven (acquisitions)",
                    "exact vs MC certificate (pp coverage)",
                    "calibration cost at matched radius (pp coverage)"):
            chk_bool(f"CI includes zero, so the paper must not claim [{key}]",
                     not cl[key]["excludes_zero"])
        for key in ("greedy vs random (acquisitions)",
                    "ours vs conformal at k=1 (pp coverage)",
                    "ours vs conformal at k=8 (pp coverage)"):
            chk_bool(f"CI excludes zero [{key}]", cl[key]["excludes_zero"])
        s = bs["_summary"]
        chk("comparisons excluding zero (bootstrap)",
            float(s["n_excludes_zero"]), 12.0, 0.0)
        chk("comparisons reaching p<.05 (exact sign test)",
            float(s["n_sign_significant"]), 10.0, 0.0)
        chk("comparisons surviving Benjamini-Hochberg",
            float(s["n_bh_significant"]), 8.0, 0.0)
        chk("comparisons underpowered by design",
            float(len(s["underpowered_by_design"])), 6.0, 0.0)
        # the two central claims of the rebuilt paper must survive the correction
        for key in ("completion set vs no set (pp coverage)",
                    "our box vs conformal, same walk (pp)"):
            chk_bool(f"survives BH [{key}]", cl[key]["bh_significant"])
        chk_bool("exact vs MC is NOT claimed",
                 not cl["exact bound vs MC agreement (pp)"]["bh_significant"])

    # ---------- what actually does the work ----------
    wdw = load(C / "u1_what_does_the_work.json")
    if wdw:
        s = wdw["_summary"]
        chk("set vs no set (pp coverage)",
            100 * (s["quantile"]["mean_cov"] - s["margin"]["mean_cov"]), 6.7, 0.15, "pp")
        chk("our box vs conformal given the same walk (pp)",
            100 * (s["quantile"]["mean_cov"] - s["conformal"]["mean_cov"]), 3.8, 0.15, "pp")
        chk("exact vs MC (pp)",
            100 * (s["quantile"]["mean_cov"] - s["mc"]["mean_cov"]), 0.1, 0.15, "pp")
        chk("degenerate datasets at the unconstrained point",
            float(s["quantile"]["n_degenerate"]), 3.0, 0.0)
        chk("containment of the true completion", s["quantile"]["mean_containment"],
            0.324, 0.01)
        chk_bool("conformal pays more radius for its coverage",
                 s["conformal"]["mean_rho"] > s["quantile"]["mean_rho"])
        chk_bool("set-free threshold is beaten by more than the retraining floor",
                 100 * (s["quantile"]["mean_cov"] - s["margin"]["mean_cov"]) > 2.9)

    # ---------- the paper source itself ----------
    # Until now the harness never opened main_v2.tex: it compared constants held
    # in ITSELF against artifacts, so drift between the paper and those constants
    # was invisible. That is how a retracted theorem survived in a figure caption
    # through 111 passing checks.
    # The abstract was rebuilt around the four-arm comparison, so this claim now
    # lives only in the model-seed paragraph. Point the guard at where it is
    # actually made rather than at wording the rebuild retired.
    tex_has("$5.2\\%$ on the canonical one",
            "at most $0.0052$ across our datasets",
            "$8/45$ dataset--seed cells",
            "$94.1\\%$")
    # the submitted build must carry the same numbers and no identifying strings
    # the registration abstract must stay the compiled one, verbatim
    ab = next((q for q in (Path("paper/ecml/abstract.txt"), Path("paper/abstract.txt")) if q.exists()), Path("paper/ecml/abstract.txt"))
    if ab.exists():
        import re as _re
        src = SUBMISSION_TEX.read_text()
        if r"\begin{abstract}" in src:
            tex_abs = src.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
        else:                                   # Springer sn-jnl: \abstract{...} before \keywords
            tex_abs = src.split("\\abstract{", 1)[1].split("\\keywords{")[0].rstrip().rstrip("}")
        def norm(x):
            x = _re.sub(r"\\emph\{([^}]*)\}", r"\1", x)
            x = _re.sub(r"[^a-z0-9 ]+", " ", x.lower())
            return " ".join(x.split())
        a1, a2 = norm(tex_abs), norm(ab.read_text())
        # compare on words that survive de-TeXing, so notation differences do not trip it
        w1 = [w for w in a1.split() if w.isalpha() and len(w) > 3]
        w2 = [w for w in a2.split() if w.isalpha() and len(w) > 3]
        chk_bool("registered abstract.txt matches the paper's abstract", w1 == w2)
    # the rebuilt paper must NOT carry the headlines the decisive experiment retired
    sub_lacks("$+6.7$pp", "deployable point", "the operating point we would deploy")
    sub_has("Zero-width selections.",                 # the degeneracy disclosure (body)
            "\\section*{Declarations}", "$225$", "largest per-dataset standard deviation\nof coverage across retrainings")
    sub_lacks("$\\le 4.5$pp",   # superseded when the model-seed study reached 9x5
              "six datasets with three\nretrainings")
    # The deny-list lives in a file that is NOT shipped, because writing the
    # forbidden strings here would put them in the supplementary archive -- the
    # anonymity check would become the leak.
    deny = Path("scripts/anonymity_denylist.txt")
    # the ECML PKDD journal track is single-blind: author names belong in the paper
    if deny.exists() and "ecml" not in str(SUBMISSION_TEX):
        sub_lacks(*[l.strip() for l in deny.read_text().splitlines()
                    if l.strip() and not l.startswith("#")])
    # rendered-PDF defects: the harness reads the source, so these are checked
    # against the compiled artifact by scripts/check_pdf.py, wired into the build
    # \citet was banned because a LABEL-LESS manual bibliography rendered it as
    # "(author?)". The venue style uses author-year natbib,
    # which needs those labels anyway -- so check for the labels instead of
    # banning the command, and let check_pdf.py catch "author?" in the render.
    if SUBMISSION_TEX.exists():
        src_sub = SUBMISSION_TEX.read_text()
        # the Springer style loads natbib itself (author-year)
        chk_bool("submission uses author-year natbib (venue style)", "sn-mathphys-ay]{sn-jnl}" in src_sub)
        import re as _re2
        unlabelled = _re2.findall(r"\\bibitem\{", src_sub)
        chk("bibitems missing a natbib author-year label", float(len(unlabelled)), 0.0, 0.0)
    sub_lacks("Prop. U3",              # renamed to Prop.~\ref{prop:u3}
              "calibrating cuts the worst-case risk fourfold",
              "safety-driven rule is not beaten")
    tex_lacks("safety-driven rule is not beaten",   # false: beaten on 3/7
              "no policy beats the safety-driven one",
              "calibrating cuts the worst-case risk fourfold",   # retracted claim
              "cuts the worst case\nabout fourfold",
              "covered end to end by Theorem",
              "$\\delta/|\\Lambda|$ (loop)")
    # the retraction itself must remain in the text
    tex_has("An earlier version of this analysis reported a fourfold",
            "The degeneracy is the\nsimultaneous comparisons, not the bound.")
    proto = load(Path("results/protocol_v2.json"))
    chk_bool("protocol records its post-freeze amendments",
             bool(proto and proto.get("_amendments")))
    # A hard-coded total broke on every bookkeeping entry and told us nothing.
    # What the paper claims is the number that TOUCHED AN ARTIFACT; the rest
    # (paper text, anonymity, reporting granularity, tooling) are logged because
    # the protocol requires every edit to be, not because a result moved.
    NON_ARTIFACT = ("paper text", "anonymity", "reporting only", "tooling")
    subst = [a for a in proto["_amendments"]
             if not any(k in " ".join(a["affects"]) for k in NON_ARTIFACT)]
    chk("amendments that changed an artifact", float(len(subst)), 4.0, 0.0)
    chk("amendments logged in total", float(len(proto["_amendments"])), 8.0, 0.0)
    # amendment counts are checked against the log above; the rebuilt paper
    # reports the protocol neutrally in App. C rather than counting deviations

    # ---------- decisive experiment: every number the abstract now leads with ----------
    dec = load(C / "u1_decisive.json")
    reps = [load(C / f"u1_decisive_seed{s}.json") for s in range(5)]
    if dec and all(reps):
        bind = dec["_primary"]["binding_cells"]
        def gap(r, A, Bs):
            per = {}
            for c in bind:
                for n_, v in r["cells"][c].items():
                    a = v[A]["cov"]; bs = [v[b]["cov"] for b in Bs if v[b]["cov"] is not None]
                    if a is not None and bs:
                        per.setdefault(n_, []).append(100 * (a - max(bs)))
            return {k_: float(np.mean(x)) for k_, x in per.items()}
        allr = [dec] + reps
        cg = [np.mean(list(gap(r, "quantile_free", ["contain_walk"]).values())) for r in allr]
        chk("containment gap, min over six models (abstract: about 52)", float(min(cg)), 52.0, 0.2)
        sub_has("the mean over datasets of each dataset's gap over the binding cells where both\nselect")   # how gap() aggregates
        chk("containment gap, max over six models (abstract: about 52)", float(max(cg)), 52.5, 0.35)
        chk_bool("risk calibration beats containment on all 9 datasets, every model",
                 all(all(v > 0 for v in gap(r, "quantile_free", ["contain_walk"]).values()) for r in allr))
        SF = ["margin_global", "margin_adaptive"]
        sf = [gap(r, "quantile_free", SF) for r in reps]
        chk("set-free gain, mean over five retrained models (abstract: +2.8)",
            float(np.mean([np.mean(list(g.values())) for g in sf])), 2.8, 0.05)
        chk("set-free gain on the canonical model (body: +3.4)",
            float(np.mean(list(gap(dec, "quantile_free", SF).values()))), 3.4, 0.05)
        sub_has("$+3.4$ points on the canonical model and $+2.8$ over the\nretrained ones")
        chk_bool("set-free gain positive on every retrained model",
                 all(np.mean(list(g.values())) > 0 for g in sf))
        per_ds = {k_: np.mean([g[k_] for g in sf]) for k_ in sf[0]}
        chk("datasets with a positive set-free gain (abstract: eight of nine)",
            float(sum(v > 0 for v in per_ds.values())), 8.0, 0.0)
        fl = [np.mean(list(gap(r, "quantile_floor", SF).values())) for r in allr]
        chk("floor cost, smallest (abstract: 12)", float(-max(fl)), 12.2, 0.1)
        chk("floor cost, largest (abstract: 15)", float(-min(fl)), 14.7, 0.1)
        chk_bool("the pre-registered primary did NOT pass (the paper must not claim it did)",
                 not dec["_primary"]["set_earns_its_place"])
        # the abstract no longer leads with these (the same-family gap is 49, and the
        # box's set-free edge vanishes against the asymmetric rule); the body still
        # reports the pre-registered decisive result
        sub_has("$+2.8$")

    # ---------- pattern-conditional calibration: the numbers the abstract leads with ----------
    pats = [load(C / "u1_pattern.json")] + [load(C / f"u1_pattern_seed{s}.json") for s in range(5)]
    ext = load(C / "u1_decisive_ext_summary.json")
    if all(pats) and ext:
        def pooled(r, arm, other):
            k = "frac_patterns_demonstrably_over"
            return 100 * float(np.mean([v[arm][k] for c in r["datasets"].values() for v in c.values()
                                        if v[arm][k] is not None and v[other][k] is not None]))
        mg = [pooled(r, "box_marg", "box_pc") for r in pats]
        pc = [pooled(r, "box_pc", "box_marg") for r in pats]
        chk_bool("marginal: 7-8% of patterns demonstrably over, every model", all(7.0 <= x < 8.0 for x in mg))
        chk_bool("pattern-conditional: 0.1-0.3% of patterns demonstrably over, every model", all(0.1 <= x <= 0.3 for x in pc))
        chk("worst marginal pattern risk, canonical (abstract: 0.48 at alpha=0.10)",
            max(v["box_marg"]["worst_pattern_risk"] for c in pats[0]["datasets"].values() for v in c.values()
                if v["box_marg"]["worst_pattern_risk"] is not None), 0.48, 0.005)
        def covgap(r):
            g = [np.mean([v["box_pc"]["cov"] - v["box_marg"]["cov"] for v in c.values()
                          if v["box_pc"]["cov"] is not None and v["box_marg"]["cov"] is not None]) for c in r["datasets"].values()]
            return 100 * float(np.mean([x for x in g if not np.isnan(x)]))
        cg = [covgap(r) for r in pats]
        chk_bool("pattern calibration costs under one point of coverage on average", abs(float(np.mean(cg))) < 1.0)
        chk_bool("the pre-registered pattern primary passed on the canonical model",
                 pats[0]["_primary"]["pattern_calibration_earns_its_place"])
        cq = [v["mean"] for v in ext["risk box - containment (same quantile family) | binding, k-cells"].values()]
        chk_bool("containment gap on the same box family is about 49 on every model", all(48.0 <= x <= 49.5 for x in cq))
        sf = [v["mean"] for k_, v in ext["risk box - best of all set-free (+ asymmetric) | binding, k-cells"].items() if k_ != "canonical"]
        chk_bool("the box has no coverage advantage over the best set-free rule (|mean| < 0.5)", abs(float(np.mean(sf))) < 0.5)
        sub_has("about $53$ points more than the pre-registered containment box", "(exploratory, on cells defined by $k$) $49.0$", "share is $0.15\\%$ ($0.12$--$0.25\\%$ across models)",
                "at $0.8$ points of coverage ($78.4$ against $77.6\\%$)")
        # the body's pattern-conditional paragraph
        chk("pattern primary, canonical sign test p (body: p = 0.008)", pats[0]["_primary"]["sign_p"], 0.0078, 0.0005)
        chk("pattern primary, canonical wins (body: eight, none higher)",
            float(pats[0]["_primary"]["wins_pc"] - 8 + pats[0]["_primary"]["losses_pc"]), 0.0, 0.0)
        chk_bool("pattern primary passes on exactly three of five retrained models",
                 sum(r["_primary"]["pattern_calibration_earns_its_place"] for r in pats[1:]) == 3)
        chk("coverage change per dataset, canonical (body: -0.3)", cg[0], -0.3, 0.05)
        chk("coverage change per dataset, retrained mean (body: -0.7)", float(np.mean(cg[1:])), -0.7, 0.05)
        wb = max((v["box_marg"]["worst_pattern_risk"] or 0, n, c) for n, cs in pats[0]["datasets"].items() for c, v in cs.items())
        chk_bool("worst marginal pattern is cylinder_bands, k = 18, alpha = 0.10 (26/54)",
                 wb[1:] == ("cylinder_bands", "k18_a0.10") and abs(wb[0] - 26 / 54) < 1e-9)
        wp = max((v["box_pc"]["worst_pattern_risk"] or 0, n, c) for n, cs in pats[0]["datasets"].items() for c, v in cs.items())
        chk_bool("worst pattern-conditional pattern is ilpd (10/59)", wp[1] == "ilpd" and abs(wp[0] - 10 / 59) < 1e-9)
        pa = [pooled(r, "asym_marg", "asym_pc") for r in pats][:1] + [pooled(r, "asym_pc", "asym_marg") for r in pats][:1]
        chk("margin rule, marginal demonstrably over (body: 6.0%)", pa[0], 6.0, 0.05)
        chk("margin rule, pattern demonstrably over (body: 0.12%)", pa[1], 0.12, 0.005)
        # the body's containment / set-free numbers (exploratory k-cell analysis)
        cqc = ext["risk box - containment (same quantile family) | binding, k-cells"]
        chk("same-family containment gap, canonical (body: 49.0)", cqc["canonical"]["mean"], 49.0, 0.05)
        chk("same-family containment gap, min model (body: 48.3)", min(cq), 48.3, 0.05)
        chk("same-family containment gap, max model (body: 49.3)", max(cq), 49.3, 0.05)
        sym = [v["mean"] for v in ext["risk box - containment (symmetric, as in paper) | binding, k-cells"].values()]
        chk_bool("symmetric containment gap is about 53 on every model", all(52.5 <= x <= 54.0 for x in sym))
        sfa = ext["risk box - best of all set-free (+ asymmetric) | binding, k-cells"]
        chk("box vs all set-free, canonical (body: +0.4)", sfa["canonical"]["mean"], 0.4, 0.05)
        chk_bool("box vs all set-free, canonical six to three, p = 0.51",
                 (sfa["canonical"]["wins"], sfa["canonical"]["losses"]) == (6, 3) and abs(sfa["canonical"]["sign_p"] - 0.508) < 0.001)
        chk("box vs all set-free, retrained mean (body: 0.0)", float(np.mean(sf)), 0.0, 0.05)
        fla = [v["mean"] for v in ext["floored box - best of all set-free | binding, k-cells"].values()]
        chk_bool("floor costs 15-18 points against the best set-free rule, every model",
                 all(-18.0 <= x <= -15.0 for x in fla))
        asy = ext["risk box - asymmetric margin alone | binding, k-cells"]
        chk("box vs asymmetric alone, canonical (body: +2.1)", asy["canonical"]["mean"], 2.1, 0.06)
        chk_bool("box vs asymmetric alone: seven to two, p = 0.18",
                 (asy["canonical"]["wins"], asy["canonical"]["losses"]) == (7, 2) and abs(asy["canonical"]["sign_p"] - 0.18) < 0.005)
        chk("box vs asymmetric alone, retrained mean (body: +1.6)",
            float(np.mean([v["mean"] for k_, v in asy.items() if k_ != "canonical"])), 1.6, 0.06)
        sub_has("the box is $+2.1$ points ahead of the asymmetric margin rule ($p = 0.18$)")
        sub_has("$49.0$", "$48.3$--$49.3$", "about $53$", "$+0.4$ ahead of the best of the three rules per cell ($p = 0.51$)",
                "$7.6\\%$", "$0.15\\%$", "$p = 0.008$", "$-0.3$", "$-0.7$",
                "$1.9\\%$", "$0.22\\%$", "$6.0\\%$ of\npatterns demonstrably over budget under marginal calibration and $0.12\\%$ per pattern")
        # concentration disclosure (review): without adult and phoneme
        ex = ("adult", "phoneme")
        def pooled_ex(r, arm, other):
            k = "frac_patterns_demonstrably_over"
            return 100 * float(np.mean([v[arm][k] for n_, c in r["datasets"].items() if n_ not in ex
                                        for v in c.values() if v[arm][k] is not None and v[other][k] is not None]))
        chk("marginal demonstrably over without adult/phoneme (body: 1.9%)", pooled_ex(pats[0], "box_marg", "box_pc"), 1.9, 0.05)
        chk("pattern demonstrably over without adult/phoneme (body: 0.22%)", pooled_ex(pats[0], "box_pc", "box_marg"), 0.22, 0.005)
        chk("spambase per-dataset difference (body: 4.2)", 100 * pats[0]["_primary"]["per_dataset_marg_minus_pc"]["spambase"], 4.2, 0.05)
        others = [v for n_, v in pats[0]["_primary"]["per_dataset_marg_minus_pc"].items() if n_ not in ex + ("spambase",)]
        chk_bool("per-dataset difference at most 1.5 points elsewhere", 100 * max(others) <= 1.5)
        old_sf = [v["mean"] for k_, v in ext["risk box - best of old set-free (global, adaptive) | binding, k-cells"].items() if k_ != "canonical"]
        chk("set-free gain with k-cells, retrained mean (body: +2.7)", float(np.mean(old_sf)), 2.7, 0.05)
        val = load(C / "u1_pattern_validity_iid.json")
        if val:
            from scipy.stats import binomtest as _bt
            vc = [v for d_ in val["datasets"].values() for v in d_.values()]
            chk("validity (iid): cells (body: 28)", float(len(vc)), 28.0, 0.0)
            chk("validity (iid): patterns (body: 510)", float(sum(v["n_patterns"] for v in vc)), 510.0, 0.0)
            rates = [x for v in vc for x in v["delta_0.05"]["pc_violation_rate_per_pattern"]]
            chk("validity (iid): worst rate at delta 0.05 (body: 5.6%)", 100 * max(rates), 5.6, 0.05)
            chk("validity (iid): mean rate at delta 0.05 (body: 1.0%)", 100 * float(np.mean(rates)), 1.0, 0.05)
            chk_bool("validity (iid): no pattern significantly above delta (p < 0.01)",
                     all(_bt(int(round(1000 * x)), 1000, 0.05, alternative="greater").pvalue >= 0.01 for x in rates))
            for dl, want in (("0.10", 11.2), ("0.20", 20.7)):
                chk(f"validity (iid): positive control delta {dl} worst rate", 100 * max(x for v in vc for x in v[f"delta_{dl}"]["pc_violation_rate_per_pattern"]), want, 0.05)
            chk("validity (iid): marginal, patterns truly over (body: 12.9%)",
                100 * float(np.mean([v["delta_0.05"]["marg_frac_patterns_truly_over_mean"] for v in vc])), 12.9, 0.05)
            chk("validity (iid): marginal risk violation, worst (body: 3.9%)", 100 * max(v["delta_0.05"]["marg_marginal_risk_violation_rate"] for v in vc), 3.9, 0.05)
            sub_has("(largest $5.6\\%$", "reach $11.2$ and $20.7\\%$", "$12.9\\%$ of patterns are over budget")
            bo = [v["delta_0.0025"] for v in vc]; a5 = [v["delta_0.05"] for v in vc]
            chk("simultaneity: any-pattern violation without correction, worst (body: 31%)", 100 * max(x["pc_any_pattern_violation_rate"] for x in a5), 31.0, 0.5)
            chk("simultaneity: Bonferroni any-pattern violation, worst (body: 2.6%)", 100 * max(x["pc_any_pattern_violation_rate"] for x in bo), 2.6, 0.05)
            chk("simultaneity: median coverage cost (body: 5.3)", float(np.median([100 * (x["pc_mean_certified_fraction"] - y["pc_mean_certified_fraction"]) for x, y in zip(a5, bo)])), 5.3, 0.05)
            sub_has("in up to $31\\%$ of redraws", "the median,\n$5.3$, is unchanged")
        # ---------- MAR / CCMV: pre-registered verdict + corrected design (exploratory) ----------
        mar = load(C / "u1_mar.json")
        if mar:
            chk_bool("MAR pre-registered verdict as reported: P1 pass, P2 FAIL, P3 pass, feasible = adult only",
                     mar["_primary"]["P1_oracle_valid"] and not mar["_primary"]["P2_naive_fails"]
                     and mar["_primary"]["P3_estimated_valid"] and mar["_primary"]["feasible"] == ["adult"])
        v2, vio = {}, {}
        for d_ in ("phoneme", "spambase", "adult"):
            for tgt, pre in ((v2, "u1_mar_v2"), (vio, "u1_mar_violate")):
                f_ = load(C / f"{pre}_{d_}.json")
                if f_:
                    tgt.update(f_["datasets"])
        if len(v2) == 3 and len(vio) == 3:
            cells = [(n_, k_, v) for n_, c in v2.items() for k_, v in c.items()]
            a10 = [(n_, k_, v) for n_, k_, v in cells if k_.endswith("a0.10")]
            chk("MARv2: worst true-ratio violation, all cells (body: 4.2%)", 100 * max(v["true"]["violation_rate_max"] for _, _, v in cells), 4.2, 0.05)
            nv = lambda n_, g_: 100 * v2[n_][f"g{g_}_a0.10"]["naive"]["violation_rate_max"]
            chk_bool("MARv2: MCAR procedure on phoneme 16.5-35.4% at every tilt",
                     abs(min(nv("phoneme", g_) for g_ in ("0.5", "1.0", "1.5")) - 16.5) < 0.05 and abs(max(nv("phoneme", g_) for g_ in ("0.5", "1.0", "1.5")) - 35.4) < 0.05)
            chk_bool("MARv2: MCAR procedure on spambase 8.5 and 9.6% at gamma >= 1, within delta at 0.5",
                     abs(nv("spambase", "1.0") - 8.5) < 0.05 and abs(nv("spambase", "1.5") - 9.6) < 0.05 and nv("spambase", "0.5") <= 5.0)
            chk_bool("MARv2: MCAR procedure never above delta on adult", all(nv("adult", g_) <= 5.0 for g_ in ("0.5", "1.0", "1.5")))
            gain = [100 * (v2["adult"][f"g{g_}_a0.10"]["true"]["coverage"] - v2["adult"][f"g{g_}_a0.10"]["naive"]["coverage"]) for g_ in ("0.5", "1.0", "1.5")]
            chk_bool("MARv2: adult, true ratio certifies 1.5-1.9 points more", abs(min(gain) - 1.5) < 0.05 and abs(max(gain) - 1.9) < 0.05)
            cost = lambda n_, g_: 100 * (v2[n_][f"g{g_}_a0.10"]["naive"]["coverage"] - v2[n_][f"g{g_}_a0.10"]["true"]["coverage"])
            chk_bool("MARv2: spambase cost 1.2-3.4 at gamma <= 1", abs(cost("spambase", "0.5") - 1.2) < 0.05 and abs(cost("spambase", "1.0") - 3.4) < 0.05)
            chk_bool("MARv2: phoneme cost 2.1 and 8.9 at gamma <= 1", abs(cost("phoneme", "0.5") - 2.1) < 0.05 and abs(cost("phoneme", "1.0") - 8.9) < 0.05)
            chk("MARv2: clipped estimate, worst violation (body: 6.3%)", 100 * max(v["est_q95"]["violation_rate_max"] for _, _, v in cells), 6.3, 0.05)
            chk("MARv2: clipped estimate, largest TV (body: 0.24)", max(v["est_q95"]["tv_max"] for _, _, v in cells), 0.24, 0.005)
            chk("MARv2: bound at largest training ratio, worst violation (body: 3.9%)", 100 * max(v["est_max"]["violation_rate_max"] for _, _, v in cells), 3.9, 0.05)
            wc = [100 * v["wcrc"]["violation_rate_max"] for n_, k_, v in a10 if not (n_ == "adult" and not k_.startswith("g0.5"))]
            chk_bool("MARv2: wCRC 23-38% at alpha 0.10 except adult gamma >= 1", 22.5 <= min(wc) and max(wc) < 38.5)
            mo = [100 * v["marginal"]["frac_patterns_truly_over_mean"] for _, _, v in a10]
            chk_bool("MARv2: marginal 9-24% of patterns truly over at alpha 0.10", 8.5 <= min(mo) < 9.5 and 23.5 <= max(mo) < 24.5)
            vv = lambda n_: [100 * c["true"]["violation_rate_max"] for c in vio[n_].values()]
            chk_bool("CCMV violated: fails on phoneme and adult (50-100%), not on spambase",
                     min(vv("phoneme") + vv("adult")) >= 50 and max(vv("spambase")) <= 5)
            chk_bool("abstract: MCAR procedure fails (> delta) on phoneme and spambase in the main runs, not on adult",
                     any(v["naive"]["violation_rate_max"] > 0.05 for n_, _, v in cells if n_ == "phoneme")
                     and any(v["naive"]["violation_rate_max"] > 0.05 for n_, _, v in cells if n_ == "spambase")
                     and not any(v["naive"]["violation_rate_max"] > 0.05 for n_, _, v in cells if n_ == "adult"))
            chk_bool("MARv2: rejection (true ratio) certifies more than weighted empirical Bernstein in every cell",
                     all(v["true"]["coverage"] > v["web"]["coverage"] for _, _, v in cells))
            chk_bool("MARv2: computable binned variant never violates", all(v["est_bin"]["violation_rate_max"] <= 0.05 for _, _, v in cells))
            ab = [100 * c["est_bin"]["coverage"] for c in v2["adult"].values()]; at = [100 * c["true"]["coverage"] for c in v2["adult"].values()]
            chk_bool("MARv2: adult, binned 77-84% vs true 85-93%", 76.5 <= min(ab) and max(ab) < 84.5 and 84.5 <= min(at) and max(at) < 93.5)
            sub_has("certifies $83$ to $89\\%$ against $85$ to $93\\%$ with the")
            chk_bool("MARv2: weighted empirical Bernstein never violates", all(v["web"]["violation_rate_max"] <= 0.05 for _, _, v in cells))
            eta = {e: {} for e in ("0.25", "0.5", "1.0")}
            for e in eta:
                for d_ in ("phoneme", "spambase", "adult"):
                    f_ = load(C / f"u1_mar_violate_eta{e}_{d_}.json")
                    if f_:
                        eta[e].update(f_["datasets"])
            ev = lambda e, n_: [100 * c["true"]["violation_rate_max"] for c in eta[e][n_].values()]
            chk_bool("CCMV sweep: phoneme 4.7-9.9% at eta 0.25; adult 7-31% at eta 0.25; spambase within delta at every eta",
                     abs(min(ev("0.25", "phoneme")) - 4.7) < 0.05 and abs(max(ev("0.25", "phoneme")) - 9.9) < 0.05
                     and 6.5 <= min(ev("0.25", "adult")) < 7.5 and 30.5 <= max(ev("0.25", "adult")) < 31.5
                     and all(max(ev(e, "spambase")) <= 5.0 for e in eta))
            K_ = "frac_patterns_demonstrably_over"
            pp = load(C / "u1_pattern.json")
            tot = sum(v["box_marg"][K_] for c in pp["datasets"].values() for v in c.values() if v["box_marg"][K_] is not None and v["box_pc"][K_] is not None)
            prt = sum(v["box_marg"][K_] for n_, c in pp["datasets"].items() if n_ in ("adult", "phoneme") for v in c.values() if v["box_marg"][K_] is not None and v["box_pc"][K_] is not None)
            chk_bool("abstract: most demonstrable violations on the two largest evaluation sets (adult, phoneme)", prt / tot > 0.5)
            sub_has( "$16.5$ to $35.4\\%$ on \\texttt{phoneme}", "$8.5$ and $9.6\\%$", "(on \\texttt{adult} it gains\n$1.5$ to $1.9$)",
                    "$8.1\\%$ at worst, total variation up to\n$0.26$", "$8$ of $12$ (shift, percentile) settings")

    # ---------- corrected selective risk (per-seed counts), betting baseline, robustness ----------
    cnt = load(C / "u1_decisive_ext_counts.json")
    if cnt:
        ARMS_ = ["quantile_floor", "quantile_free", "margin_global", "margin_adaptive", "margin_asym",
                 "contain_walk", "contain_quantile"]
        worst = 0.0
        for key, blk in cnt["cells"].items():
            vals = []
            for n_, v in blk.items():
                if all(v[a]["cov"] is not None for a in ARMS_):
                    cs = v["quantile_free"]["counts_per_seed"]; e_ = sum(c[2] for c in cs); a_ = sum(c[1] for c in cs)
                    if a_ > 0:
                        vals.append(e_ / a_)
            worst = max(worst, float(np.mean(vals)))
            chk_bool(f"dataset-averaged selective risk below alpha in row {key}", float(np.mean(vals)) < float(key.split("_a")[1]))
        chk("dataset-averaged selective risk, worst row (body: 0.070)", worst, 0.070, 0.0005)
        exceed = []
        for key, blk in cnt["cells"].items():
            for n_, v in blk.items():
                if all(v[a]["cov"] is not None for a in ARMS_):
                    cs = v["quantile_free"]["counts_per_seed"]; e_ = sum(c[2] for c in cs); a_ = sum(c[1] for c in cs)
                    if a_ and e_ / a_ > float(key.split("_a")[1]):
                        exceed.append((key, n_, round(e_ / a_, 3)))
        chk_bool("selective risk exceeds alpha in exactly four dataset cells, all at 50% missing, phoneme 0.111 at 0.10",
                 len(exceed) == 4 and all(k_.startswith("r0.50") for k_, _, _ in exceed) and ("r0.50_a0.10", "phoneme", 0.111) in exceed)
        sub_has("in four\ncells at $50\\%$ missing")
    v2b = {}
    for d_ in ("phoneme", "spambase", "adult"):
        f_ = load(C / f"u1_mar_v2_{d_}.json")
        if f_:
            v2b.update(f_["datasets"])
    if len(v2b) == 3:
        chk_bool("betting arm valid in every MAR cell", all(c["wbet"]["violation_rate_max"] <= 0.05 for cs in v2b.values() for c in cs.values()))
        v3 = {}
        for d_ in ("phoneme", "spambase", "adult"):
            f_ = load(C / f"u1_mar_v3_{d_}.json")
            if f_:
                v3.update(f_["datasets"])
        sh = [(n_, k_, c) for n_, cc in v3.items() for k_, c in cc.items() if not k_.startswith("g0.0")]
        dif = [100 * (c["wbet_orig"]["coverage"] - c["true"]["coverage"]) for _, _, c in sh]
        chk_bool("v3 reproduces v2 for the shared arms",
                 all(abs(v3[n_][k_][a_]["coverage"] - v2b[n_][k_][a_]["coverage"]) < 1e-12
                     for n_ in v2b for k_ in v2b[n_] for a_ in ("naive", "true", "wbet", "web")))
        f4 = load(C / "u1_mar_v3_covertype.json")
        if f4:
            v3.update(f4["datasets"])
        sh = [(n_, k_, c) for n_, cc in v3.items() for k_, c in cc.items() if not k_.startswith("g0.0")]
        dif = [100 * (c["wbet_orig"]["coverage"] - c["true"]["coverage"]) for _, _, c in sh]
        chk_bool("Thm-8 betting, four datasets: 24 shifted cells, within 2 points in 21, higher in 18, worst -7.1, max violation 5.5% (55/1000 < 63)",
                 len(dif) == 24 and sum(abs(x) <= 2 for x in dif) == 21 and sum(x > 0 for x in dif) == 18
                 and abs(min(dif) + 7.1) < 0.05 and abs(100 * max(c["wbet_orig"]["violation_rate_max"] for _, _, c in sh) - 5.5) < 0.05)
        allc = [(n_, k_, c) for n_, cc in v3.items() for k_, c in cc.items()]
        chk("four datasets: worst true-ratio violation (body: 4.4%)", 100 * max(c["true"]["violation_rate_max"] for _, _, c in allc), 4.4, 0.05)
        a10 = [c for _, k_, c in sh if k_.endswith("a0.10")]
        mo4 = [100 * c["marginal"]["frac_patterns_truly_over_mean"] for c in a10]
        chk_bool("four datasets: marginal walk 9-33% of patterns truly over at alpha 0.10", round(min(mo4)) == 9 and round(max(mo4)) == 33)
        wc4 = sorted(100 * c["wcrc"]["violation_rate_max"] for c in a10)
        chk_bool("four datasets: wCRC 23-45% except adult gamma >= 1", round(wc4[2]) == 23 and round(wc4[-1]) == 45 and wc4[1] < 1)
        cv = v3["covertype"]
        nv = [100 * c["naive"]["violation_rate_max"] for k_, c in cv.items() if not k_.startswith("g0.0")]
        cost = [100 * (c["naive"]["coverage"] - c["true"]["coverage"]) for c in cv.values()]
        chk_bool("covertype: MCAR procedure 9-99% of redraws when shifted; rejection costs at most 3.6 points",
                 round(min(nv)) == 9 and round(max(nv)) == 99 and abs(max(cost) - 3.6) < 0.05)
        sub_has("valid throughout ($5.5\\%$ at worst", "within two points of rejection in $21$ of the $24$", "($4.4\\%$ at\nworst",
                "$23$ to $45\\%$ of redraws", "leaves $9$ to $33\\%$", "$9$ to $99\\%$ on \\texttt{covertype}")
        sub_has("($7.1$ points at worst)")
        import glob as _g
        tot_ok, fails = True, {}
        for d_ in ("phoneme", "spambase", "adult"):
            fs = sorted(_g.glob(str(C / f"u1_mar_seed*_{d_}.json"))) + sorted(_g.glob(str(C / f"u1_mar_panel*_{d_}.json")))
            cs = [json.loads(Path(f_).read_text())["datasets"][d_]["g1.0_a0.10"] for f_ in fs]
            tot_ok &= len(cs) == 8 and all(c["true"]["violation_rate_max"] <= 0.042 + 1e-9 for c in cs)
            fails[d_] = sum(round(1000 * c["naive"]["violation_rate_max"]) >= 63 for c in cs)   # binomial 5%
        chk_bool("robustness: true ratio within delta in all 24 runs (<= 4.2%)", tot_ok)
        chk_bool("robustness: MCAR procedure significantly above delta in 8/8, 2/8, 1/8 runs", fails == {"phoneme": 8, "spambase": 2, "adult": 1})
        sub_has("in $8$, $2$ and $1$ of the $8$ runs")

    bx = load(C / "u1_bin_exact.json")
    if bx:
        cs = [(d_, k_, c) for d_, cc in bx["datasets"].items() for k_, c in cc.items()]
        chk("exact bin instance: worst envelope-coverage rate (body: >= 99.8%)", 100 * min(c["envelope_rate"] for _, _, c in cs), 99.8, 0.05)
        chk_bool("exact bin instance: computable walk never violates", all(c["bin"]["violation_rate_max"] == 0.0 for _, _, c in cs))
        ab_ = [100 * c["bin"]["coverage"] for d_, _, c in cs if d_ == "adult"]; at_ = [100 * c["true"]["coverage"] for d_, _, c in cs if d_ == "adult"]
        chk_bool("exact bin instance: adult 58-77% vs true 79-87%; smaller datasets abstain entirely",
                 round(min(ab_)) == 58 and round(max(ab_)) == 77 and round(min(at_)) == 79 and round(max(at_)) == 87
                 and all(c["bin"]["coverage"] == 0.0 for d_, _, c in cs if d_ != "adult"))
        sub_has("certifies $58$ to $77\\%$ on", "but nothing on the two\nsmaller datasets")

    # ---------- pre-registered fresh-dataset replication (protocol_mar.json part B) and part A with covertype ----------
    dg = load(C / "partB_degeneracy.json")
    pb = load(C / "u1_pattern_covertype.json")
    pa = load(C / "u1_mar_partA_combined.json")
    if dg and pb and pa:
        chk_bool("degeneracy rule: covertype in (50.5%), diabetes130 out (0.3%)",
                 dg["covertype"]["non_degenerate"] and not dg["diabetes130"]["non_degenerate"]
                 and round(100 * dg["diabetes130"]["frac_decision_1"], 1) == 0.3)
        cells_ = list(pb["datasets"]["covertype"].values()); K_ = "frac_patterns_demonstrably_over"
        mg = [100 * c["box_marg"][K_] for c in cells_]; pc_ = [100 * c["box_pc"][K_] for c in cells_]
        cst = [100 * (c["box_marg"]["cov"] - c["box_pc"]["cov"]) for c in cells_]
        chk("covertype: marginal demonstrably over, mean (body: 26.6)", float(np.mean(mg)), 26.6, 0.05)
        chk_bool("covertype: marginal 10.8-41.2% across cells", abs(min(mg) - 10.8) < 0.05 and abs(max(mg) - 41.2) < 0.05)
        chk("covertype: pattern-conditional demonstrably over (body: 0.22)", float(np.mean(pc_)), 0.22, 0.005)
        chk("covertype: coverage cost (body: 3.5)", float(np.mean(cst)), 3.5, 0.05)
        chk_bool("part B prediction met: pc lower and pooled pc <= 5%", np.mean(pc_) < np.mean(mg) and np.mean(pc_) <= 5.0)
        chk_bool("part A with covertype: P1, P2, P3 all pass",
                 pa["_primary"]["P1_oracle_valid"] and pa["_primary"]["P2_naive_fails"] and pa["_primary"]["P3_estimated_valid"])
        sub_has("leaves $26.6\\%$ of\nsampled patterns", "ranges over $10.8$ to $41.2\\%$ across cells", "$0.22\\%$, at\n$3.5$ points of coverage",
                "predicts class $1$ for $0.3\\%$ of records", "a pre-registered replication on a fresh dataset agrees")

    v4 = {}
    for d_ in ("phoneme", "spambase", "adult", "covertype"):
        f_ = load(C / f"u1_mar_v4_{d_}.json")
        if f_:
            v4.update(f_["datasets"])
    if len(v4) == 4:
        c4 = [(n_, k_, c) for n_, cc in v4.items() for k_, c in cc.items()]
        chk("v4 binned heuristic: worst violation (appendix: 0.1%)", 100 * max(c["est_bin"]["violation_rate_max"] for _, _, c in c4), 0.1, 0.05)
        ab4 = [100 * c["est_bin"]["coverage"] for n_, _, c in c4 if n_ == "adult"]
        at4 = [100 * c["true"]["coverage"] for n_, _, c in c4 if n_ == "adult"]
        chk_bool("v4 binned heuristic: adult 83-89% vs true 85-93%", round(min(ab4)) == 83 and round(max(ab4)) == 89 and round(min(at4)) == 85 and round(max(at4)) == 93)
        chk("v4 clipped estimate (95th): worst violation (appendix: 7.9%)", 100 * max(c["est_q95"]["violation_rate_max"] for _, _, c in c4), 7.9, 0.05)
        chk("v4 clipped estimate: largest TV (appendix: 0.24)", max(c["est_q95"]["tv_max"] for _, _, c in c4), 0.24, 0.005)
        chk("v4 true ratio: worst conditional violation (appendix: 6.9%)", 100 * max(c["true"]["conditional_violation_rate_max"] for _, _, c in c4), 6.9, 0.05)
        a10 = [(n_, k_, c) for n_, k_, c in c4 if k_.endswith("a0.10") and not k_.startswith("g0.0")]
        cost = sorted(100 * (c["naive"]["coverage"] - c["true"]["coverage"]) for n_, k_, c in a10 if not k_.startswith("g1.5") and n_ != "adult")
        chk_bool("v4: weighting costs 0.3-8.9 points at gamma <= 1, alpha 0.10 (excluding adult)", round(cost[0], 1) == 0.3 and round(cost[-1], 1) == 8.9)
        cvc = [100 * (c["naive"]["coverage"] - c["true"]["coverage"]) for n_, _, c in c4 if n_ == "covertype"]
        chk_bool("v4: covertype cost under four points", max(cvc) < 4.0)
    ke = load(C / "adult_seed0_knife_edge.json")
    if ke:
        pp_ = {r["pattern"]: r for r in ke["patterns"]}
        chk_bool("adult model 0: two patterns understated (true 0.101, 0.174; complete-case 0.059, 0.097)",
                 pp_[2]["true_pattern_risk"] == 0.101 and pp_[6]["true_pattern_risk"] == 0.1743
                 and pp_[2]["complete_case_risk"] == 0.0593 and pp_[6]["complete_case_risk"] == 0.0969)
        sub_has("(true $0.101$ and $0.174$, complete-case $0.059$ and $0.097$)")

    nat = load(C / "u1_natural_adult.json")
    if nat:
        fq = nat["train_pattern_freq"]; tot = sum(fq)
        chk("natural adult: workclass/occupation missing, incl. the triple (body: 5.7%)", 100 * (fq[2] + fq[3]) / tot, 5.7, 0.05)
        chk("natural adult: native-country share incl. triple (body: 1.7%)", 100 * (fq[1] + fq[3]) / tot, 1.7, 0.05)
        chk("natural adult: naturally complete held-out records (body: 9,024)", float(nat["n_pool_complete"]), 9024.0, 0.0)
        cl = nat["cells"]
        chk_bool("natural adult: every arm within delta in every cell",
                 all(c[a]["violation_rate_max"] <= 0.05 for c in cl.values() for a in ("naive", "true", "est_q95", "web", "wcrc")))
        chk_bool("natural adult: learned strength, every arm certifies >= 94%",
                 all(c[a]["coverage"] >= 0.94 for k_, c in cl.items() if k_.startswith("s1.0") for a in ("naive", "true", "est_q95", "web", "wcrc")))
        chk("natural adult: doubled slopes, true ratio certifies (body: 22%)", 100 * cl["s2.0_a0.10"]["true"]["coverage"], 22.0, 0.5)
        sub_has("(together, $5.7\\%$ of training records)", "certifies at least $94\\%$", "certifies $22\\%$ at $\\alpha = 0.10$")

    # ---------- clipped estimated ratio over all three percentiles (review round 7) ----------
    cv4 = load(C / "u1_mar_v4_covertype.json")
    if cv4:
        cc_ = cv4["datasets"]["covertype"]
        clips = [(k_, a_, cc_[k_][a_]) for k_ in cc_ for a_ in ("est_q99", "est_q95", "est_q90")]
        sig = [1 for k_, a_, r_ in clips if k_.endswith("a0.05") and round(1000 * r_["violation_rate_max"]) >= 63]
        chk("clipped ratio: covertype alpha 0.05 settings significantly above delta (body: 8 of 12)", float(len(sig)), 8.0, 0.0)
        chk_bool("clipped ratio: all three percentiles significant at gamma 0 on covertype",
                 all(round(1000 * cc_["g0.0_a0.05"][a_]["violation_rate_max"]) >= 63 for a_ in ("est_q99", "est_q95", "est_q90")))
        worst = max(r_["violation_rate_max"] for d_ in ("phoneme", "spambase", "adult", "covertype")
                    for c_ in load(C / f"u1_mar_v4_{d_}.json")["datasets"][d_].values()
                    for a_, r_ in c_.items() if a_ in ("est_q99", "est_q95", "est_q90"))
        chk("clipped ratio: worst violation over datasets and percentiles (8.1%)", 100 * worst, 8.1, 0.05)
        tvw = max(max(r_["tv"]) if isinstance(r_.get("tv"), list) else r_.get("tv_max", 0.0) for d_ in ("phoneme", "spambase", "adult", "covertype")
                  for c_ in load(C / f"u1_mar_v4_{d_}.json")["datasets"][d_].values()
                  for a_, r_ in c_.items() if a_ in ("est_q99", "est_q95", "est_q90"))
        chk("clipped ratio: largest total variation over the three percentiles (0.26)", tvw, 0.26, 0.005)
    val7 = load(C / "u1_pattern_validity_iid.json")
    if val7:
        mg_ = {d_: np.mean([c_["delta_0.05"]["marg_frac_patterns_truly_over_mean"] for c_ in v_.values()]) for d_, v_ in val7["datasets"].items()}
        pc_ = {d_: np.mean([c_["delta_0.05"]["pc_violation_rate_mean"] for c_ in v_.values()]) for d_, v_ in val7["datasets"].items()}
        allpc = [c_["delta_0.05"]["pc_violation_rate_mean"] for v_ in val7["datasets"].values() for c_ in v_.values()]
        chk("true risk: per-pattern share over budget, pooled (body: 1.1%, abstract 1%)", 100 * float(np.mean(allpc)), 1.1, 0.05)
        chk("true risk: marginal share over budget, smallest dataset mean (body: at least 4.6%)", 100 * min(mg_.values()), 4.6, 0.05)
        chk_bool("true risk: per-pattern lower than marginal on all nine datasets", all(pc_[d_] < mg_[d_] for d_ in mg_) and len(mg_) == 9)
        sub_has("pooled calibration leaves $7$ to $13\\%$ of patterns over budget; per-pattern calibration,\n$1\\%$",
                "at least $4.6\\%$ on every\ndataset", "$1.1\\%$, lower on all nine datasets")

    nn_ = load(C / "u1_pattern_adult_no_natural_missing.json")
    pp_ = load(C / "u1_pattern.json")
    if nn_ and pp_:
        K7 = "frac_patterns_demonstrably_over"
        def _m(res, arm):
            other = "box_pc" if arm == "box_marg" else "box_marg"
            return 100 * float(np.mean([v[arm][K7] for v in res["datasets"]["adult"].values()
                                        if v[arm][K7] is not None and v[other][K7] is not None]))
        chk("adult without natural-missing records: excluded count (745)", float(nn_["_excluded"]["adult"]), 745.0, 0.0)
        chk("adult without natural-missing records: marginal demonstrably over (22.1)", _m(nn_, "box_marg"), 22.1, 0.05)
        chk("adult with them: marginal demonstrably over (21.2)", _m(pp_, "box_marg"), 21.2, 0.05)
        chk("adult without natural-missing records: per pattern (0.0)", _m(nn_, "box_pc"), 0.0, 0.0)
        sub_has("Dropping the $745$", "$22.1\\%$ of patterns demonstrably over budget")

    sa_ = load(C / "u1_selective_accuracy.json")
    if sa_:
        rows_ = [c_["pc"] for v_ in sa_["datasets"].values() for c_ in v_.values() if c_["pc"]["cov"] is not None]
        chk("selective accuracy: cells (26)", float(len(rows_)), 26.0, 0.0)
        chk("selective accuracy: certified accuracy (83.5)", 100 * float(np.mean([r_["acc_cert"] for r_ in rows_])), 83.5, 0.05)
        chk("selective accuracy: confidence at matched coverage (83.3)", 100 * float(np.mean([r_["acc_conf_matched"] for r_ in rows_])), 83.3, 0.05)
        chk("selective accuracy: certificate ahead in 13 cells", float(sum(r_["acc_cert"] > r_["acc_conf_matched"] for r_ in rows_)), 13.0, 0.0)
        chk("selective accuracy: confidence ahead in 10 cells", float(sum(r_["acc_cert"] < r_["acc_conf_matched"] for r_ in rows_)), 10.0, 0.0)
        chk("selective accuracy: imputed accuracy on abstained (50.7)",
            100 * float(np.mean([r_["acc_imputed_abst"] for r_ in rows_ if r_["acc_imputed_abst"] is not None and r_["cov"] < 0.9995])), 50.7, 0.05)
        sub_has("labelled correctly $83.5\\%$", "in accuracy in\n$13$ cells, trail it in $10$ and tie in $3$", "only\n$50.7\\%$ of the abstained")
    ma_ = load(C / "u1_model_agnostic.json")
    if ma_:
        mo_ = [r_["a0.10"]["marg"]["over"] for r_ in ma_["datasets"].values() if r_["a0.10"]["marg"]["cov"] is not None]
        po_ = [r_["a0.10"]["pc"]["over"] for r_ in ma_["datasets"].values() if r_["a0.10"]["pc"]["cov"] is not None]
        chk("another model: marginal share over budget at alpha 0.10 (9.4)", 100 * float(np.mean(mo_)), 9.4, 0.05)
        chk("another model: adult marginal (37.5)", 100 * ma_["datasets"]["adult"]["a0.10"]["marg"]["over"], 37.5, 0.05)
        chk("another model: per pattern, none over budget", 100 * max(po_), 0.0, 0.0)
        sub_has("$9.4\\%$ of patterns are over budget\nmarginally at", "leaves $37.5\\%$ of patterns over budget on\n\\texttt{adult}")

    mech_ = {m_: {d_: load(C / f"u1_mar_mech_{m_}_{d_}.json") for d_ in ("phoneme", "spambase", "adult")}
             for m_ in ("ccmv_mnar", "mar_noccmv")}
    if all(v_ for m_ in mech_.values() for v_ in m_.values()):
        def mx(m_, arm, ds=("phoneme", "spambase", "adult")):
            return 100 * max(c_[arm]["violation_rate_max"] for d_ in ds for c_ in mech_[m_][d_]["datasets"][d_].values())
        chk("CCMV-holding MNAR: MCAR procedure on phoneme (31.4)", mx("ccmv_mnar", "naive", ("phoneme",)), 31.4, 0.05)
        chk("CCMV-holding MNAR: MCAR procedure on adult (100)", mx("ccmv_mnar", "naive", ("adult",)), 100.0, 0.05)
        chk("CCMV-holding MNAR: true ratio worst (4.6)", mx("ccmv_mnar", "true"), 4.6, 0.05)
        chk("CCMV-holding MNAR: betting worst (5.5)", mx("ccmv_mnar", "wbet_orig"), 5.5, 0.05)
        chk_bool("CCMV-holding MNAR: true ratio and betting never significantly above delta (< 63/1000)",
                 max(mx("ccmv_mnar", "true"), mx("ccmv_mnar", "wbet_orig")) < 6.3)
        chk("MAR without CCMV: estimated ratio worst (25.6)", mx("mar_noccmv", "est_q95"), 25.6, 0.05)
        chk("MAR without CCMV: full-record ratio worst (4.5)", mx("mar_noccmv", "true"), 4.5, 0.05)
        chk_bool("MAR without CCMV: MCAR procedure fails on phoneme and adult (>= 63/1000)",
                 mx("mar_noccmv", "naive", ("phoneme",)) >= 6.3 and mx("mar_noccmv", "naive", ("adult",)) >= 6.3)
        sub_has("(up to $31.4$ and\n$100\\%$)", "from $x_O$ (up to $25.6\\%$)", "stays valid ($4.5\\%$;")

    # records per pattern a correctness target would need (review round 8): expected number of
    # calibration records showing a given pattern under the pattern experiment's uniform masks
    val8 = load(C / "u1_pattern_validity_iid.json")
    if val8:
        from math import comb as _comb
        sys.path.insert(0, ".")
        from src.protocol_sampling import n_missing as _nm
        D8 = {"adult": 14, "spambase": 57, "heart_disease": 13, "credit": 20, "breast_cancer": 30, "diabetes": 8,
              "phoneme": 5, "ilpd": 10, "cylinder_bands": 37}
        ncal8 = {n_: next(iter(v_.values()))["n_cal"] for n_, v_ in val8["datasets"].items()}
        per = [ncal8[n_] / _comb(dd, _nm(dd, r_)) for n_, dd in D8.items() for r_ in (0.1, 0.3, 0.5)]
        chk("correctness target: settings with >= 29 records per pattern (4 of 27)", float(sum(x >= 29 for x in per)), 4.0, 0.0)
        chk("correctness target: settings with fewer than one (16)", float(sum(x < 1 for x in per)), 16.0, 0.0)
        sub_has("reached in $4$ of $27$\n(dataset, rate) settings, with fewer than one such record per pattern in $16$")

    v9 = load(C / "u1_pattern_validity_iid.json")
    if v9 and "marg_excess_mean" in next(iter(next(iter(v9["datasets"].values())).values()))["delta_0.05"]:
        qs = [c_["delta_0.05"] for v_ in v9["datasets"].values() for c_ in v_.values()]
        chk("excess: marginal mean of cell means (3.4 points)", 100 * float(np.mean([q["marg_excess_mean"] for q in qs if q["marg_excess_mean"] is not None])), 3.4, 0.05)
        chk("excess: marginal max (32 points)", 100 * max(q["marg_excess_max"] or 0 for q in qs), 32.1, 0.05)
        chk("excess: per-pattern mean (1.1 points)", 100 * float(np.mean([q["pc_excess_mean"] for q in qs if q["pc_excess_mean"] is not None])), 1.1, 0.05)
        chk("excess: per-pattern max (13 points)", 100 * max(q["pc_excess_max"] or 0 for q in qs), 13.0, 0.05)
        fe = [q for q in qs if q.get("marg_alpha_over_2_feasible", 0) >= 0.5 and q["marg_alpha_over_2_truly_over"] is not None]
        chk("alpha/2 marginal: cells where it selects (16 of 28)", float(len(fe)), 16.0, 0.0)
        chk("alpha/2 marginal: share over budget (3.1%)", 100 * float(np.mean([q["marg_alpha_over_2_truly_over"] for q in fe])), 3.1, 0.05)
        chk("alpha/2 marginal: certified (68.5%)", 100 * float(np.mean([q["marg_alpha_over_2_certified"] for q in fe])), 68.5, 0.05)
        chk("per pattern on those cells: certified (81.5%)", 100 * float(np.mean([q["pc_mean_certified_fraction"] for q in fe])), 81.5, 0.05)
        chk_bool("per pattern certifies more in every one of those cells", all(q["pc_mean_certified_fraction"] > q["marg_alpha_over_2_certified"] for q in fe))
        sub_has("by $3.4$ points on average and by up to\n$32$", "certifies $68.5\\%$ against $81.5\\%$ per pattern, less in every cell")

    sk = load(C / "u1_natural_sick.json")
    if sk:
        c1 = sk["cells"]["s1.0_a0.10"]
        chk("sick: MCAR procedure at the learned strength, alpha 0.10 (8.1%)", 100 * c1["naive"]["violation_rate_max"], 8.1, 0.05)
        chk_bool("sick: that failure is significant (>= 63/1000)", round(1000 * c1["naive"]["violation_rate_max"]) >= 63)
        chk("sick: true ratio (1.7%)", 100 * c1["true"]["violation_rate_max"], 1.7, 0.05)
        chk("sick: true-ratio coverage (14.0)", 100 * c1["true"]["coverage"], 14.0, 0.05)
        chk("sick: MCAR coverage (42.6)", 100 * c1["naive"]["coverage"], 42.6, 0.05)
        chk("sick: clipped estimated ratio coverage (44.0) and violation (2.2)", 100 * c1["est_q95"]["coverage"] + 1000 * c1["est_q95"]["violation_rate_max"], 44.0 + 22.0, 0.1)
        chk("sick: weighted CRC (28.3%)", 100 * c1["wcrc"]["violation_rate_max"], 28.3, 0.05)
        chk("sick: marginal share truly over (10.1%)", 100 * c1["marginal"]["frac_patterns_truly_over_mean"], 10.1, 0.05)
        chk_bool("sick: the other three cells valid for every method (< 63/1000)",
                 all(round(1000 * c_[a_]["violation_rate_max"]) < 63 for k_, c_ in sk["cells"].items() if k_ != "s1.0_a0.10"
                     for a_ in ("naive", "true", "est_q95", "web", "wcrc")))
        chk("sick: naturally complete held-out pool (540)", float(sk["n_pool_complete"]), 540.0, 0.0)
        chk("sick: modelled incomplete patterns (12)", float(len(sk["patterns"]) - 1), 12.0, 0.0)
        chk("sick: true-ratio walk keeps 28 records on average", c1["true"]["records_used_mean"], 28.2, 0.05)
        chk("sick: true-ratio walk abstains on 75% of patterns", 100 * c1["true"]["abstain_rate_mean"], 74.7, 0.05)
        sub_has("keeps $28$ records on\naverage", "($75\\%$ of patterns)")
        tl = json.load(open("models/extra/training_log_sick.json")) if Path("models/extra/training_log_sick.json").exists() else None
        if tl:
            chk("sick: test accuracy (98.0%)", 100 * tl["test_accuracy"], 98.0, 0.05)
        dg = load(C / "sick_degeneracy.json")
        if dg:
            chk("sick: decision 1 on held-out records (6.8%)", 100 * dg["sick"]["frac_decision_1"], 6.8, 0.05)
            chk_bool("sick: non-degenerate", dg["sick"]["non_degenerate"])
        sub_has("\\texttt{sick} fails ($8.1\\%$;\ntrue ratio $1.7\\%$), \\texttt{adult} does not.",
                "Of\nfive mechanisms learned from real missingness and applied to complete records, two make the MCAR\nprocedure fail")

    # ---------- simultaneity over patterns (App. simul) and the correctness target ----------
    def _merged(stem):
        out = {}
        for f in (C / f"{stem}.json", C / f"{stem}_rest.json"):
            if f.exists():
                for n_, cs_ in json.loads(f.read_text())["datasets"].items():
                    out.setdefault(n_, {}).update(cs_)
        return out
    sm = _merged("u1_simultaneous")
    if sm:
        cl = [r_ for v_ in sm.values() for r_ in v_.values()]
        chk("simul: 28 cells", float(len(cl)), 28.0, 0.0)
        cg = lambda r_, m_: 100 * r_[m_]["cert"]  # noqa: E731
        chk("simul: largest any-pattern violation of a simultaneous procedure (2.6%)",
            100 * max(r_[m_]["any_viol"] for r_ in cl for m_ in ("bonf", "gate", "gateall", "bonfall")), 2.6, 0.05)
        chk("simul: uncorrected up to 31.1%", 100 * max(r_["pc"]["any_viol"] for r_ in cl), 31.1, 0.05)
        en = [r_["gateall"]["any_viol_all_patterns"] for r_ in cl if "any_viol_all_patterns" in r_["gateall"]]
        chk("simul: all-pattern check enumerated in 16 cells, at most 1.6%", len(en) + 100 * max(en) / 100, 16 + 0.016, 0.0006)
        chk_bool("simul: gatekeeper never below Bonferroni in all 28 cells", len(cl) == 28 and all(cg(r_, "gate") >= cg(r_, "bonf") - 1e-9 for r_ in cl))
        chk("simul: n >= 200 gains under 0.1 point", max(cg(r_, "gate") - cg(r_, "bonf") for r_ in cl if r_["n_cal"] >= 200), 0.03, 0.07)
        chk("simul: n < 200 mean gain 14.2", float(np.mean([cg(r_, "gate") - cg(r_, "bonf") for r_ in cl if r_["n_cal"] < 200])), 14.2, 0.05)
        z_ = sorted(cg(r_, "gate") for r_ in cl if r_["bonf"]["cert"] == 0)
        chk("simul: 8 cells where Bonferroni certifies nothing", float(len(z_)), 8.0, 0.0)
        chk("simul: there the gatekeeper certifies 14.3-48.7", z_[0] + z_[-1], 14.3 + 48.7, 0.1)
        chk_bool("simul: those are exactly the cells below Bonferroni's minimum size",
                 all((r_["bonf"]["cert"] == 0) == (r_["n_cal"] < np.log(r_["P"] / 0.05) / np.log(1 / (1 - float(k_.split("_a")[1]))))
                     for v_ in sm.values() for k_, r_ in v_.items()))
        cost = lambda m_: [cg(r_, "pc") - cg(r_, m_) for r_ in cl]  # noqa: E731
        chk("simul: mean cost 18.2 -> 10.1", float(np.mean(cost("bonf"))) + 100 * float(np.mean(cost("gate"))), 18.2 + 1010, 6)
        chk("simul: largest cost 71.1 -> 34.4", max(cost("bonf")) + 100 * max(cost("gate")), 71.1 + 3440, 6)
        chk("simul: median cost 5.3 (both)", float(np.median(cost("bonf"))) + float(np.median(cost("gate"))), 10.6, 0.1)
        chk("simul: all-pattern gatekeeper at most 0.8 behind Bonferroni over all patterns",
            max(cg(r_, "bonfall") - cg(r_, "gateall") for r_ in cl), 0.8, 0.05)
        za = [cg(r_, "gateall") for r_ in cl if r_["bonfall"]["cert"] == 0 and r_["gateall"]["cert"] > 0]
        chk("simul: 17 cells, 0.6-93.9", len(za) + min(za) / 1000 + max(za), 17 + 0.0006 + 93.9, 0.06)
        sp = [cg(r_, "gateall") for r_ in sm["spambase"].values()]
        sp0 = [cg(r_, "gateall") for r_ in sm["spambase"].values() if r_["bonfall"]["cert"] == 0]
        chk("simul: spambase all-pattern where Bonferroni-all is 0: 84.0-93.9", min(sp0) + max(sp0), 84.0 + 93.9, 0.1)
        chk("simul: worst listed-vs-all price 22.5", max(cg(r_, "bonf") - cg(r_, "gateall") for r_ in cl), 22.5, 0.05)
        lm = load(C / "u1_simultaneous_lemma.json")
        chk_bool("simul: Lemma checked by enumeration, 0 mismatches over 16 (dataset, k)",
                 bool(lm) and len(lm["lemma_check"]) == 16 and sum(v_["mismatches"] for v_ in lm["lemma_check"].values()) == 0)
        sub_has("gives a closed form for the loss of\nthe worst pattern of a size and a gatekeeper built on it",
                "at most\n$2.6\\%$ (uncorrected: up to $31.1\\%$)", "($16$ cells), at most\n$1.6\\%$",
                "it gains $14.2$ points on average", "certifies $14.3$ to\n$48.7\\%$", "falls from $18.2$ to $10.1$ points and the largest from $71.1$ to $34.4$",
                "never more than $0.8$ points behind", "certifies $0.6$ to $93.9\\%$ in the $17$ cells", "$84.0$ to $93.9\\%$ on \\texttt{spambase}",
                "up to $22.5$ points")
    cr = _merged("u1_correctness_target")
    if cr:
        c10 = [c_ for v_ in cr.values() for c_ in v_.values() if abs(c_["alpha"] - 0.10) < 1e-9]
        chk("correctness: 26 cells at alpha 0.10", float(len(c10)), 26.0, 0.0)
        chk("correctness: agreement target certifies 78.9%", 100 * float(np.mean([c_["agree"]["cov"] for c_ in c10])), 78.9, 0.05)
        chk("correctness: correctness target certifies 39.0%", 100 * float(np.mean([c_["true"]["cov"] for c_ in c10])), 39.0, 0.05)
        chk("correctness: below 10% in 6 cells", float(sum(c_["true"]["cov"] < 0.10 for c_ in c10)), 6.0, 0.0)
        chk("correctness: label errors under agreement 12.6% mean", 100 * float(np.mean([c_["agree"]["risk_true"] for c_ in c10])), 12.6, 0.05)
        chk("correctness: at most 25.4%", 100 * max(c_["agree"]["risk_true"] for c_ in c10), 25.4, 0.05)
        chk("correctness: label errors as a share of certified 16.5%", 100 * float(np.mean([1 - c_["agree"]["acc_cert"] for c_ in c10])), 16.5, 0.05)
        chk("correctness: disagreement with y-hat at most 7.3%", 100 * max(c_["agree"]["risk_agree"] for c_ in c10), 7.3, 0.05)
        chk("correctness: correctness target keeps them at most 7.7%", 100 * max(c_["true"]["risk_true"] for c_ in c10), 7.7, 0.05)
        near = sorted({n_ for n_, v_ in cr.items() for c_ in v_.values() if abs(c_["alpha"] - 0.10) < 1e-9 and c_["agree"]["cov"] - c_["true"]["cov"] < 0.05})
        chk_bool("correctness: within 5 points only on spambase and breast_cancer", near == ["breast_cancer", "spambase"])
        sub_has("a correctness target certifies $39.0\\%$ against $78.9\\%$ at $\\alpha = 0.10$",
                "which happens for $16.5\\%$ of the\ninstances the agreement certificate covers", "(below $10\\%$ in $6$ of\n$26$ cells)",
                "(at most $25.4\\%$)", "keeps them at most $7.7\\%$ of instances")

    pt = Path("paper/tables/pattern_table.tex").read_text() if Path("paper/tables/pattern_table.tex").exists() else ""
    if pt:
        chk_bool("pattern table: margin rule 5.96 -> 0.12, coverage 76.8 vs box 77.4",
                 "margin, marg. & 5.96" in pt and "margin, pattern & 0.12" in pt and "& 76.8 &" in pt and "box, pattern & 0.15 (0.12--0.25) & 2.3 & 77.4" in pt)
        sub_has("drops from $5.96$ to $0.12\\%$ of patterns", "certifies $76.8\\%$ against $77.4\\%$ for the box")
    # ---------- conditional rules (research/breakthrough/t1, protocol 97f6564) ----------
    T1D = Path("research/breakthrough/t1")
    if (T1D / "t1_decisions.json").exists():
        commit_order_check("t1: protocol committed before the script (97f6564 before 4c4bf90)", "97f6564", "4c4bf90")
        td = json.loads((T1D / "t1_decisions.json").read_text())
        chk_bool("t1: H1 held, H2 failed, V held, kill fired", td["H1"] and not td["H2"] and td["V"] and td["kill"])
        pr, ca = td["primary"], td["canonical"]
        chk("t1: interval vs best median rule +7.5 (4/4)", pr["mean_vs_setfree"] + 100 * pr["pos_vs_setfree"], 7.5 + 400, 0.05)
        chk("t1: interval vs best conditional rule -0.6", pr["mean_vs_condrule"], -0.57, 0.01)
        chk("t1: worst violation of the interval 5.6%", 100 * pr["cond_viol_max"], 5.6, 0.05)
        chk("t1: every arm at most 5.6% (primary)", 100 * max(max(v_["all_arms_viol_max"].values()) for v_ in pr["per_dataset"].values()), 5.6, 0.05)
        chk("t1 canonical: +7.1 (8/9), -0.4", ca["mean_vs_setfree"] + 100 * ca["pos_vs_setfree"] + 1000 * ca["mean_vs_condrule"], 7.08 + 800 - 420, 1.0)
        from scipy.stats import spearmanr as _sp
        rr = [(v_["R2"], v_["vs_setfree"]) for s_ in ("primary", "canonical") for v_ in td[s_]["per_dataset"].values()]
        chk("t1: Spearman R2 vs gain -0.05 over 13 datasets", float(_sp([a_ for a_, _ in rr], [b_ for _, b_ in rr]).statistic) + len(rr) / 1000, -0.055 + 0.013, 0.006)
        def _dec(st):
            r_ = json.loads((T1D / f"t1_posthoc_{st}.json").read_text())
            um_env, um_box, cond_um = [], [], []
            for n_, cs_ in r_.items():
                um = lambda c_: max(c_["umean"]["cert"], c_["usd"]["cert"])  # noqa: E731
                env = lambda c_: max(c_[a_]["cert"] for a_ in ("margin_global", "margin_sd", "margin_asym"))  # noqa: E731
                um_env.append(100 * np.mean([um(c_) - env(c_) for c_ in cs_.values()]))
                um_box.append(100 * np.mean([um(c_) - c_["box"]["cert"] for c_ in cs_.values()]))
                cond_um.append(100 * np.mean([c_["cond"]["cert"] - um(c_) for c_ in cs_.values()]))
            return float(np.mean(um_env)), float(np.mean(um_box)), float(np.mean(cond_um))
        _r1 = json.loads((T1D / "t1_primary.json").read_text())
        _cm = [np.mean([100 * (c_["cond"]["cert"] - c_["cmean"]["cert"]) for c_ in cs_.values()]) for cs_ in _r1.values()]
        chk("t1: interval vs conditional-mean margin +0.3 (primary)", float(np.mean(_cm)), 0.27, 0.05)
        _hy = json.loads((C / "u1_natural_y_hmeq.json").read_text())["cells"]
        chk("natural_y hmeq: Gamma 1.5 conditional violation 8.9% (alpha 0.10)", 100 * _hy["s1.0_a0.10"]["xo_G1.5"]["conditional_violation_rate_max"], 8.86, 0.05)
        chk("natural_y hmeq: tipping Gamma 3 at alpha 0.05", _hy["s1.0_a0.05"]["tipping_gamma"], 3.0, 0.0)
        a1, b1, c1 = _dec("primary"); a2, b2, c2 = _dec("canonical")
        chk("t1 post-hoc: mean-centred vs median rules 5.0 / 3.8", a1 + 100 * a2, 5.04 + 378, 1.0)
        chk("t1 post-hoc: mean-centred vs box 5.7 / 3.5", b1 + 100 * b2, 5.69 + 346, 1.0)
        chk("t1 post-hoc: conditioning adds 2.5 / 3.3", c1 + 100 * c2, 2.47 + 330, 1.0)
        _r2, _gc = [], []
        for st_ in ("primary", "canonical"):
            _r = json.loads((T1D / f"t1_{st_}.json").read_text()); _p = json.loads((T1D / f"t1_posthoc_{st_}.json").read_text())
            for n_, cs_ in _r.items():
                _r2.append(np.mean([c_["R2"] for c_ in cs_.values()]))
                _gc.append(np.mean([100 * (c_["cond"]["cert"] - max(_p[n_][k_]["umean"]["cert"], _p[n_][k_]["usd"]["cert"])) for k_, c_ in cs_.items()]))
        _rho = _sp(_r2, _gc)
        chk("t1: Spearman R2 vs conditioning part +0.35, p = 0.25", float(_rho.statistic) + 10 * float(_rho.pvalue), 0.346 + 2.466, 0.02)
        sub_has("$+0.35$ for its conditioning part, $p = 0.25$", "kill: if H2's mean is below $1$ point")
        sub_has("certifies $7.5$ points more than the best of the three median rules in each cell",
                "(ahead on $4$ of $4$; worst pattern violation rate $5.6\\%$, within Monte-Carlo error of\n$\\delta$)", "by $2$ points failed ($-0.6$,\nbehind on $4$ of $4$)", "the analogue of \\citet{baghi2026routecert}",
                "the same comparisons give $+7.1$ (ahead on $8$) and $-0.4$", "(Spearman $-0.05$ over the $13$ datasets",
                "Nine protocols were committed before their runs", "held ($+7.5$, $4$ of $4$)", "failed ($-0.6$)", "held ($5.6\\%$)")

    # ---------- round 16 (research/r16) and the exact conditional box ----------
    _d16 = load(Path("research/r16/r16_decisions.json"))
    if _d16:
        _p = _d16["primary"]
        chk_bool("r16: L1, L2 and V held; T1 arms reproduce", _p["L1"] and _p["L2"] and _p["V"] and _p["reproduction"])
        chk("r16: learned gain over best conditional 1.5", _p["gain_mean"], 1.55, 0.05)
        chk("r16: covertype +3.5", _p["gain_per_dataset"]["covertype"], 3.49, 0.05)
        chk("r16: support2 +1.5", _p["gain_per_dataset"]["support2"], 1.49, 0.05)
        chk("r16: hmeq -0.2", _p["gain_per_dataset"]["hmeq"], -0.19, 0.05)
        chk("r16: bank_nat +1.4", _p["gain_per_dataset"]["bank_nat"], 1.39, 0.05)
        chk("r16: worst violation 5.4%", max(r_["learned_viol_max"] for r_ in _p["rows"].values()), 5.4, 0.05)
        chk("r16: table mean 87.0", float(np.mean([r_["learned"] for r_ in _p["rows"].values()])), 87.04, 0.05)
        _c = _d16["canonical"]
        chk("r16 nine: mean -7.3", _c["gain_mean"], -7.28, 0.05)
        chk_bool("r16 nine: ahead exactly on adult, phoneme, spambase", sorted(n for n, g in _c["gain_per_dataset"].items() if g > 0) == ["adult", "phoneme", "spambase"])
        chk("r16 nine: heart_disease -24.6", _c["gain_per_dataset"]["heart_disease"], -24.61, 0.05)
        chk("r16 nine: phoneme +4.7", _c["gain_per_dataset"]["phoneme"], 4.72, 0.05)
        chk_bool("r16 nine: valid everywhere, reproduces", _c["learned_valid_all"] and _c["reproduction"])
    sub_has("certifies $1.5$ points more than the best\nGaussian conditional rule", "($+3.5$, $+1.5$, $-0.2$, $+1.4$)",
            "behind on the six with at most $800$ ($-1.4$ to $-24.6$; mean\nover the nine $-7.3$)",
            "learned plug-in & 87.0 & 5.4", "Nine protocols were committed",
            "\\begin{proposition}[The coverage-optimal rule and its plug-in]\\label{prop:opt}")

    # ---------- round 15 experiments (research/r15) ----------
    _R15 = Path("research/r15")
    _d15 = load(_R15 / "r15_decisions.json")
    if _d15:
        _e1 = _d15["E1"]
        chk_bool("r15 E1: C1 held, C2 failed, V held; T1 arms reproduce", _e1["C1"] and not _e1["C2"] and _e1["V"] and _e1["reproduction_primary"])
        chk("r15 E1: cond. box minus quantile box 3.9", _e1["C1_mean"], 3.86, 0.05)
        chk("r15 E1: cond. box minus best conditional -4.9", _e1["C2_mean"], -4.86, 0.05)
        chk_bool("r15 E1: cond. box ahead of the quantile box on 3 of 4", sum(x > 0 for x in _e1["C1_per_dataset"].values()) == 3)
        chk("r15 E1: bank_nat C2 gap -13.1", _e1["C2_per_dataset"]["bank_nat"], -13.05, 0.05)
        chk("r15 E1: worst cond.-box violation 4.6%", max(r_["cbox_viol_max"] for r_ in _e1["rows_primary"].values()), 4.6, 0.05)
        _rp = _e1["rows_primary"]
        chk("r15 table: quantile box 76.8", float(np.mean([r_["box"] for r_ in _rp.values()])), 76.8, 0.05)
        chk("r15 table: mean box 70.7", float(np.mean([r_["mbox"] for r_ in _rp.values()])), 70.7, 0.05)
        chk("r15 table: cond. box 80.6", float(np.mean([r_["cbox"] for r_ in _rp.values()])), 80.6, 0.05)
        chk("r15 table: cond. mean 84.6", float(np.mean([r_["cmean"] for r_ in _rp.values()])), 84.6, 0.05)
        chk("r15 table: interval 84.9", float(np.mean([r_["cond"] for r_ in _rp.values()])), 84.9, 0.05)
        chk("r15 table: averaged 85.5", float(np.mean([r_["cavg"] for r_ in _rp.values()])), 85.5, 0.05)
        chk("r15 E1: containment of cond. box, min 0.7", min(r_["contain_cbox"] for r_ in _rp.values()), 0.72, 0.05)
        chk("r15 E1: containment of cond. box, max 6.2", max(r_["contain_cbox"] for r_ in _rp.values()), 6.25, 0.05)
        _s1 = _d15["E1_secondary"]
        chk("r15 E1 nine: cond. box minus box 1.4", _s1["cbox_minus_box_mean"], 1.44, 0.05)
        chk("r15 E1 nine: minus best conditional -5.7", _s1["cbox_minus_best_conditional_mean"], -5.74, 0.05)
        chk("r15 E1 nine: spambase -15.5", _s1["per_dataset_best"]["spambase"], -15.46, 0.05)
        _e4 = _d15["E4"]
        chk_bool("r15 E4: SR1 held", _e4["SR1"])
        chk("r15 E4: worst selective violation 5.2%", 100 * max(_e4[a]["selective_viol_max"] for a in ("box", "cond", "cavg")), 5.2, 0.05)
        chk("r15 E4: interval selective cert 74.6", _e4["cond"]["cert_selective_mean"], 74.55, 0.05)
        chk("r15 E4: box selective cert 63.8", _e4["box"]["cert_selective_mean"], 63.79, 0.05)
        chk("r15 E4: averaged selective cert 74.5", _e4["cavg"]["cert_selective_mean"], 74.50, 0.05)
        _e2 = _d15["E2"]
        chk_bool("r15 E2: EY1 held, EY2 failed, stored arms reproduce", _e2["EY1"] and not _e2["EY2"] and _e2["reproduction"])
        chk("r15 E2: est_y worst hmeq 6.6%", 100 * _e2["primary_cell"]["hmeq"]["est_y"]["viol_max"], 6.6, 0.05)
        chk("r15 E2: est_ay worst hmeq 31.9%", 100 * _e2["primary_cell"]["hmeq"]["est_ay"]["viol_max"], 31.9, 0.05)
        chk("r15 E2: est_y abstains 41%", 100 * _e2["primary_cell"]["hmeq"]["est_y"]["abstain"], 40.6, 0.5)
        chk("r15 E2: est_y certifies 46.6%", 100 * _e2["primary_cell"]["hmeq"]["est_y"]["coverage"], 46.6, 0.05)
        _e3 = _d15["E3"]
        chk_bool("r15 E3: S1 and S2 held", _e3["S1"] and _e3["S2"])
        _h = _e3["table"]["hmeq"]
        chk("r15 E3: hmeq xo at eta 1: 25.6%", 100 * _h["eta1_a0.10"]["xo"]["viol_max"], 25.6, 0.05)
        chk("r15 E3: hmeq xo at eta <= 0.5 at most 2.4%", 100 * max(_h[k]["xo"]["viol_max"] for k in ("eta0.25_a0.10", "eta0.5_a0.10")), 2.4, 0.05)
        chk("r15 E3: hmeq est at eta 1: 76.6%", 100 * _h["eta1_a0.10"]["est_q95"]["viol_max"], 76.6, 0.05)
        chk_bool("r15 E3: S2 only on hmeq", all(v_["xo"]["viol_max"] <= 0.10 for d_ in ("support2", "bank_nat") for k_, v_ in _e3["table"][d_].items() if k_.endswith("a0.10")))
        chk("r15 E3: gamma cert hmeq eta 0.25: 28.5", 100 * _h["eta0.25_a0.10"]["gamma"]["coverage"], 28.5, 0.05)
        chk("r15 E3: gamma cert hmeq eta 0.5: 14.2", 100 * _h["eta0.5_a0.10"]["gamma"]["coverage"], 14.2, 0.05)
        chk("r15 E3: gamma cert support2 eta 0.25: 23.7", 100 * _e3["table"]["support2"]["eta0.25_a0.10"]["gamma"]["coverage"], 23.7, 0.05)
        chk("r15 E3: gamma cert bank_nat eta 1: 17.5", 100 * _e3["table"]["bank_nat"]["eta1_a0.10"]["gamma"]["coverage"], 17.5, 0.05)
        _e5 = _d15["E5"]
        chk_bool("r15 E5: A1 failed, stored arms reproduce", (not _e5["A1"]) and _e5["reproduction"])
        _a = _e5["A2_hmeq"]
        chk("r15 E5: hmeq aipw viol 33.1", 100 * _a["aipw"]["viol_max"], 33.1, 0.05)
        chk("r15 E5: hmeq reg viol 64.3", 100 * _a["reg"]["viol_max"], 64.3, 0.05)
        chk("r15 E5: hmeq aipw cert 74.1", 100 * _a["aipw"]["coverage"], 74.1, 0.05)
        chk("r15 E5: hmeq reg cert 77.5", 100 * _a["reg"]["coverage"], 77.5, 0.05)
        chk("r15 E5: hmeq rejection cert 50.0", 100 * _a["true"]["coverage"], 50.0, 0.05)
    _dg = load(_R15 / "e5b_diag_hmeq.json")
    if _dg:
        chk("r15 E5 diag: aipw true odds 48.2%", 100 * _dg["cells"]["s1.0_a0.10"]["aipw_true"]["violation_rate_max"], 48.2, 0.05)
        chk("r15 E5 diag: outcome model underestimates up to 9.2", -100 * min(_dg["outcome_model_bias"]["min_per_pattern"]), 9.2, 0.05)
    _e6 = load(_R15 / "e6_marginal.json")
    if _e6:
        def _m6(a, key):
            return 100 * float(np.mean([c[a][key] for n in _e6 for c in _e6[n].values() if c[a][key] is not None]))
        chk("r15 E6: marginal over, interval 6.7", _m6("cond", "marg_frac_over_mean"), 6.71, 0.05)
        chk("r15 E6: marginal over, box 13.1", _m6("box", "marg_frac_over_mean"), 13.11, 0.05)
        chk("r15 E6: marginal over, averaged 9.5", _m6("cavg", "marg_frac_over_mean"), 9.47, 0.05)
        chk("r15 E6: per-pattern, interval 1.0", _m6("cond", "pp_viol_mean"), 0.96, 0.05)
        chk("r15 E6: marginal cert interval 78.4", _m6("cond", "marg_cert"), 78.4, 0.05)
        chk("r15 E6: per-pattern cert interval 77.6", _m6("cond", "pp_cert"), 77.6, 0.05)
        _pd = {n: 100 * float(np.mean([c["cond"]["marg_frac_over_mean"] for c in _e6[n].values()])) for n in _e6}
        chk("r15 E6: interval min per dataset 2.3", min(_pd.values()), 2.29, 0.05)
        chk_bool("r15 E6: per-pattern lower on all nine for each rule",
                 len(_e6) == 9 and all(np.mean([c[a]["pp_viol_mean"] for c in _e6[n].values()]) < np.mean([c[a]["marg_frac_over_mean"] for c in _e6[n].values()]) for n in _e6 for a in ("box", "cond", "cavg")))
    sub_has("certifies $3.9$ points more than the quantile box", "$4.9$ points less than the best conditional rule",
            "($-1.2$ to $-3.2$ on three datasets, $-13.1$ on", "worst $6.6\\%$", "($31.9\\%$)", "violates in $25.6\\%$ of redraws",
            "($77.5$ and $74.1\\%$, against $50.0\\%$ for", "violate in $64.3$ and $33.1\\%$ of redraws",
            "violates in $48.2\\%$", "leaves $6.7\\%$ of\npatterns over budget", "Nine protocols were committed")

    # ---------- round 15 (remaining wording items) ----------
    _vi = load(C / "u1_pattern_validity_iid.json")
    if _vi:
        _np = set()
        def _walk(o):
            if isinstance(o, dict):
                if "n_pool" in o and "n_cal" in o:
                    _np.add((o["n_pool"], o["n_cal"])); return
                for x_ in o.values(): _walk(x_)
        _walk(_vi)
        chk("resampling pools: smallest 61 records", min(a_ for a_, _ in _np), 61, 0)
        chk("resampling pools: largest 9,769 records", max(a_ for a_, _ in _np), 9769, 0)
        _small = sorted(x_ for x_ in _np if x_[0] < 200 and x_[1] <= 58)
        chk_bool("resampling: smallest pools 61-117 with halves 30-58",
                 min(a_ for a_, _ in _small) == 61 and max(a_ for a_, _ in _small) == 117
                 and min(b_ for _, b_ in _small) == 30 and max(b_ for _, b_ in _small) == 58)
        chk("resampling: three pools of 900 or more", sum(a_ >= 900 for a_, _ in _np), 3, 0)
    _nc = {d_: load(C / f"u1_natural_corr_{d_}.json") for d_ in ("adult", "bank_nat", "hmeq", "sick", "support2")}
    if all(_nc.values()):
        _pc = [(c_["n_pool"], c_["corr_pattern"]["violation_rate"]) for r_ in _nc.values() for c_ in r_["cells"]["a0.10"].values()]
        chk("natural corr: 13 patterns", len(_pc), 13, 0)
        chk("natural corr: smallest pool 64", min(a_ for a_, _ in _pc), 64, 0)
        chk("natural corr: largest pool 2,476", max(a_ for a_, _ in _pc), 2476, 0)
        chk("natural corr: 8 of 13 pools below 200", sum(a_ < 200 for a_, _ in _pc), 8, 0)
        _w = max(_pc, key=lambda x_: x_[1])
        chk("natural corr: worst 4.4% at alpha 0.10", 100 * _w[1], 4.4, 0.05)
        chk("natural corr: worst on a pool of 97", _w[0], 97, 0)
        chk("natural corr: smallest calibration half 32", min(a_ for a_, _ in _pc) // 2, 32, 0)
    _nm = {d_: load(C / f"u1_natural_{d_}.json") for d_ in ("support2", "hmeq", "bank_nat")}
    if all(_nm.values()):
        _mo = {d_: r_["cells"]["s1.0_a0.10"]["marginal"]["frac_patterns_truly_over_mean"] for d_, r_ in _nm.items()}
        chk_bool("natural: marginal calibration leaves patterns over budget only on hmeq",
                 _mo["hmeq"] > 0 and _mo["support2"] == 0 and _mo["bank_nat"] == 0)
        chk_bool("natural: betting test of Prop. 2(iv) not among the arms",
                 "bet" not in _nm["hmeq"]["cells"]["s1.0_a0.10"] and "web" in _nm["hmeq"]["cells"]["s1.0_a0.10"])
    sub_has("held-out pool ($61$ to $9{,}769$ records)", "$20.4\\%$ on average over the three pools of $900$ or more",
            "uniform MCAR masks", "the MCAR procedure fails on one of\nthree pre-registered datasets; reweighting with the true ratio stays valid, often by abstaining", "the certificate is untested on naturally incomplete records",
            "every method is valid and marginal calibration leaves none over budget",
            "cell and marginal calibration leaves no pattern over budget",
            "($64$ to $2{,}476$ records, $8$ of the $13$ below $200$), so a calibration half can have\n$32$ records",
            "predates the betting test of Prop.~\\ref{prop:ccmv}(iv) (the test was available before the\nfreeze)",
            "kept independently with a\nprobability $a(x)$ fixed in advance", "so does (i) run at level $\\alpha/\\Gamma$ if",
            "$p(x \\mid m) \\le \\Gamma_m\\,q(x)$, and the walk at $\\alpha/\\Gamma_m$ is valid by\nProp.~\\ref{prop:ccmv}(v)",
            "\\emph{A known mechanism.}", "Of three pre-registered learned mechanisms, one breaks the MCAR procedure.",
            "Without CCMV, an observed-part ratio fails too.", "Which rule to calibrate")

    # ---------- round 14 ----------
    _p14 = json.loads((T1D / "t1_primary.json").read_text()); _c14 = json.loads((T1D / "t1_canonical.json").read_text())
    _hp14 = json.loads((T1D / "t1_posthoc_primary.json").read_text()); _hc14 = json.loads((T1D / "t1_posthoc_canonical.json").read_text())
    def _dm(r, arm, base, ph=None):
        out = {}
        for n_, cs_ in r.items():
            g = lambda k_, a_: (ph[n_][k_][a_]["cert"] if a_ in ("umean", "usd") else cs_[k_][a_]["cert"])
            out[n_] = 100 * float(np.mean([g(k_, arm) - g(k_, base) for k_ in cs_]))
        return out
    for nm_, r_, ph_ in (("primary", _p14, _hp14), ("canonical", _c14, _hc14)):
        for arm_ in ("cmean", "cavg", "cond"):
            chk_bool(f"t1 {nm_}: {arm_} certifies more than the box on every dataset", all(v > 0 for v in _dm(r_, arm_, "box").values()))
    chk("t1: compl.-avg. minus box, primary 8.7", float(np.mean(list(_dm(_p14, "cavg", "box").values()))), 8.73, 0.05)
    chk("t1: compl.-avg. minus box, canonical 7.2", float(np.mean(list(_dm(_c14, "cavg", "box").values()))), 7.18, 0.05)
    _h2 = [100 * np.mean([c_["cond"]["cert"] - max(c_["cmean"]["cert"], c_["cavg"]["cert"]) for c_ in cs_.values()]) for cs_ in _p14.values()]
    chk_bool("t1: interval behind the better conditional rule on 4 of 4", sum(x < 0 for x in _h2) == 4)
    _cen = _dm(_p14, "umean", "margin_global", _hp14); _cnd = _dm(_p14, "cmean", "umean", _hp14); _tot = _dm(_p14, "cmean", "margin_global", _hp14)
    chk("t1 shared grid, primary: centring 6.1", float(np.mean(list(_cen.values()))), 6.12, 0.05)
    chk("t1 shared grid, primary: centring median 1.6", float(np.median(list(_cen.values()))), 1.61, 0.05)
    chk("t1 shared grid, primary: conditioning 2.4", float(np.mean(list(_cnd.values()))), 2.40, 0.05)
    chk("t1 shared grid, primary: conditioning median 1.5", float(np.median(list(_cnd.values()))), 1.46, 0.05)
    chk_bool("t1 shared grid, primary: conditioning positive on 3 of 4", sum(v > 0 for v in _cnd.values()) == 3)
    chk("t1 shared grid, primary: total 8.5", float(np.mean(list(_tot.values()))), 8.51, 0.05)
    chk_bool("t1 shared grid, primary: total ahead on 4 of 4", all(v > 0 for v in _tot.values()))
    chk("t1 shared grid, hmeq: centring 21.2", _cen["hmeq"], 21.17, 0.05)
    chk("t1 shared grid, hmeq: conditioning 0.0", abs(_cnd["hmeq"]), 0.0, 0.05)
    _o = [n_ for n_ in _cen if n_ != "hmeq"]
    chk_bool("t1 shared grid: without hmeq conditioning exceeds centring", np.mean([_cnd[n_] for n_ in _o]) > np.mean([_cen[n_] for n_ in _o]))
    _cenc = _dm(_c14, "umean", "margin_global", _hc14); _cndc = _dm(_c14, "cmean", "umean", _hc14); _totc = _dm(_c14, "cmean", "margin_global", _hc14)
    chk("t1 shared grid, canonical: centring 3.9", float(np.mean(list(_cenc.values()))), 3.92, 0.05)
    chk("t1 shared grid, canonical: conditioning 3.2", float(np.mean(list(_cndc.values()))), 3.18, 0.05)
    chk("t1 shared grid, canonical: total 7.1", float(np.mean(list(_totc.values()))), 7.10, 0.05)
    chk_bool("t1 shared grid, canonical: total ahead on 8 of 9", sum(v > 0 for v in _totc.values()) == 8)
    chk("t1: global vs sd-scaled median rule, largest cell gap 11.8 (spambase)",
        max(100 * (c_["margin_global"]["cert"] - c_["margin_sd"]["cert"]) for c_ in _c14["spambase"].values()), 11.85, 0.05)
    _hy = json.loads((C / "u1_natural_y_hmeq.json").read_text())["cells"]
    chk("natural_y hmeq: Gamma 1.5 violates 51.8% at alpha 0.05", 100 * _hy["s1.0_a0.05"]["xo_G1.5"]["violation_rate_max"], 51.8, 0.05)
    _cencn = _dm(_c14, "umean", "margin_global", _hc14)
    chk("t1 shared grid: covertype 0.7 / 6.7", _cen["covertype"] + 100 * _cnd["covertype"], 0.71 + 667, 6)
    chk("t1 shared grid: breast_cancer 11.2 / 2.0", _cencn["breast_cancer"] + 100 * _cndc["breast_cancer"], 11.22 + 202, 6)
    sub_has("e.g.\\ $0.7$ against $6.7$\n(\\texttt{covertype}) and $11.2$ against $2.0$ (\\texttt{breast\\_cancer})",
            "The tuned gatekeeper over the listed patterns is never below Bonferroni in any of the $28$ cells",
            "marginally at $\\alpha = 0.10$ and none per pattern", "reweighting by observed features fails too on \\texttt{hmeq}")
    chk("natural_y hmeq: Gamma 1.5 abstention 84% (alpha 0.10)", 100 * _hy["s1.0_a0.10"]["xo_G1.5"]["abstain_rate_mean"], 83.7, 0.5)
    sub_has("Each certifies more than the box on all $13$ datasets (the\ncompletion-averaged rule by $8.7$ points on the four, $7.2$ on the nine main datasets)",
            "$+6.1$ points on average (median over datasets $1.6$), then conditioning $+2.4$ ($1.5$,\npositive on $3$ of $4$); total $+8.5$, ahead on $4$ of $4$",
            "$+3.9$ and\n$+3.2$, total $+7.1$, ahead on $8$", "($21.2$ against $0.0$)", "differ by up to $11.8$ points in one\ncell",
            "on average and on each of the four", "recommend observed features with per-pattern calibration",
            "$68$ of $9{,}105$ in \\texttt{support2} (death rate $17.6\\%$ against $26.0\\%$ kept) and $649$ of $5{,}960$ in \\texttt{hmeq} (default rate $32.2\\%$ against $18.5\\%$)",
            "more than the quantile box on\nall $13$ datasets", "A fully measured cohort.")
    try:
        from sklearn.datasets import fetch_openml
        for did_, ycol_, cols_, exp_ in ((46860, "hospdead", ["scoma", "meanbp", "hrt", "resp", "temp", "sod", "crea"], (9105, 68, 17.6, 26.0)),
                                       (46483, "bad", ["value", "clage", "clno", "job", "reason"], (5960, 649, 32.2, 18.5))):
            df_ = fetch_openml(data_id=did_, as_frame=True, parser="auto", target_column=None).frame
            dr_ = df_[cols_].isna().any(axis=1).values; yy_ = df_[ycol_].astype(int).values
            chk(f"openml {did_}: records, dropped, outcome rate dropped/kept",
                len(df_) + dr_.sum() + 100 * yy_[dr_].mean() + 100 * yy_[~dr_].mean(), sum(exp_), 0.1)
    except Exception as e_:  # offline: the raw files cannot be fetched; say so visibly, do not count as pass or fail
        print(f"  [SKIP] OpenML drop counts (68/9,105 and 649/5,960) need the raw files from openml.org: {e_.__class__.__name__}")

    # ---------- round 12 ----------
    hn = load(C / "u1_natural_hmeq.json"); hyy = load(C / "u1_natural_y_hmeq.json")
    if hn and hyy:
        v1 = sorted(hn["cells"]["s1.0_a0.10"]["naive"]["violation_rate_per_pattern"])
        chk("hmeq MCAR: fourth-worst pattern 8.0%", 100 * v1[-4], 8.0, 0.05)
        v2 = sorted(hyy["cells"]["s1.0_a0.10"]["xo"]["violation_rate_per_pattern"])
        chk("hmeq Y-ignoring: fourth-worst pattern 8.8%", 100 * v2[-4], 8.8, 0.05)
        sub_has("(a fourth in $8.0\\%$)", "a fourth at $8.8\\%$")
    up = load(C / "u1_pattern.json")
    if up:
        dif = {}
        for n_, cs_ in up["datasets"].items():
            pr = [(c_["asym_marg"]["frac_patterns_demonstrably_over"], c_["asym_pc"]["frac_patterns_demonstrably_over"]) for c_ in cs_.values()
                  if c_["asym_marg"]["frac_patterns_demonstrably_over"] is not None and c_["asym_pc"]["frac_patterns_demonstrably_over"] is not None]
            if pr:
                dif[n_] = float(np.mean([a_ for a_, _ in pr]) - np.mean([b_ for _, b_ in pr]))
        w_, l_ = sum(v_ > 0 for v_ in dif.values()), sum(v_ < 0 for v_ in dif.values())
        from scipy.stats import binomtest as _bt
        chk("margin rule per pattern: 5 wins, 0 losses, p = 0.0625", w_ + 10 * l_ + _bt(w_, w_ + l_).pvalue, 5 + 0 + 0.0625, 1e-4)
        sub_has("lower on five datasets and higher on none, $p = 0.0625$")

    # ---------- round 11 factual fixes ----------
    mn = load(C / "u1_mar_mech_mar_noccmv_spambase.json")
    if mn:
        chk("CCMV-fails design: MCAR procedure on spambase, worst 6.4% (>= 63/1000)",
            100 * max(c_["naive"]["violation_rate_max"] for c_ in mn["datasets"]["spambase"].values()), 6.4, 0.05)
        sub_has("and marginally on \\texttt{spambase} ($6.4\\%$)")
    sa = load(C / "u1_selective_accuracy.json")
    if sa:
        nab = sum(1 for v_ in sa["datasets"].values() for c_ in v_.values()
                  if c_["pc"]["cov"] is not None and c_["pc"]["acc_imputed_abst"] is not None and c_["pc"]["cov"] < 0.9995)
        chk("selective: abstained accuracy averaged over 24 cells", float(nab), 24.0, 0.0)
        sub_has("($24$ cells with abstentions)")
    sub_has("(on \\texttt{adult} it gains\n$1.5$ to $1.9$), much more", "else, under CCMV, reweight by $w_m(x_O)$",
            "P2: calibration risk and coverage non-decreasing", "U3: the robust rule has no violation",
            "at $\\alpha \\le 0.05$, not pre-registered: $4/9$, $3/9$, $2/9$")

    # ---------- outcome-dependent mechanisms and pattern-record correctness (protocol_natural_y.json) ----------
    ny = load(C / "natural_y_decisions.json")
    if ny:
        commit_order_check("natural_y: protocol frozen before the scripts (commit order)", "0901829", "84cc09a")
        chk_bool("natural_y: Y1, Y2 and C1 hold", ny["Y1"] and ny["Y2"] and ny["C1"])
        e1 = ny["exp1"]; h_ = e1["hmeq"]
        chk_bool("natural_y: decisions match the stored runs", all(
            e1[n_]["xo"]["viol_max"] == json.loads((C / f"u1_natural_y_{n_}.json").read_text())["cells"]["s1.0_a0.10"]["xo"]["violation_rate_max"] for n_ in e1))
        chk("natural_y, hmeq: Y-ignoring arm 20.5%", 100 * h_["xo"]["viol_max"], 20.5, 0.05)
        chk("natural_y, hmeq: full-record ratio 0.3%, certifies 22.6%", 100 * h_["full"]["viol_max"] + 100 * h_["full"]["coverage"], 0.3 + 22.6, 0.06)
        chk("natural_y, hmeq: full-record arm abstains on 87%", 100 * h_["full"]["abstain"], 86.7, 0.05)
        chk("natural_y, hmeq: Gamma walk 0%, certifies 1.1%, Gamma up to 15.8", 100 * h_["gamma"]["viol_max"] + 100 * h_["gamma"]["coverage"] + h_["gamma_max"], 0 + 1.1 + 15.8, 0.07)
        chk("natural_y, hmeq: estimated ratio 38.2%", 100 * h_["est_q95"]["viol_max"], 38.2, 0.05)
        hy = json.loads((C / "u1_natural_y_hmeq.json").read_text())["cells"]["s1.0_a0.10"]
        chk("natural_y, hmeq: MCAR 7 of 26 patterns above 10%, Y-ignoring 3",
            float(sum(v_ > 0.10 for v_ in hy["naive"]["violation_rate_per_pattern"])) + sum(v_ > 0.10 for v_ in hy["xo"]["violation_rate_per_pattern"]) / 10 + len(hy["xo"]["violation_rate_per_pattern"]) / 1000, 7.326, 0.0001)
        chk("natural_y, hmeq: tipping Gamma 1.5 (2.5%, certifies 31.9%)", h_["tipping_gamma"] + hy["xo_G1.5"]["violation_rate_max"] * 100 + hy["xo_G1.5"]["coverage"] * 1000, 1.5 + 2.5 + 319.4, 0.6)
        chk_bool("natural_y: no arm violates on the other four datasets in any cell", ny["exp1_any_arm_violates_except_hmeq"] == []
                 and all(c_[a_]["violation_rate_max"] <= 0.0707 for n_ in e1 if n_ != "hmeq"
                         for c_ in json.loads((C / f"u1_natural_y_{n_}.json").read_text())["cells"].values() for a_ in ("naive", "xo", "gamma", "full", "est_q95")))
        chk("natural_y, bank_nat: Gamma cost 95.3 -> 13.8", 100 * e1["bank_nat"]["xo"]["coverage"] + 1000 * e1["bank_nat"]["gamma"]["coverage"], 95.3 + 138.0, 0.6)
        x2 = ny["exp2"]["a0.10"]
        chk("natural_y, correctness: 13 patterns, worst 4.4%", x2["n_patterns"] + 100 * x2["corr_pattern_viol_max"] / 100, 13.044, 0.0006)
        chk("natural_y, correctness: certifies 30.4 vs 90.7", 100 * x2["corr_pattern_cert_mean"] + 1000 * x2["agree_complete_cert_mean"], 30.4 + 907.0, 0.6)
        chk("natural_y, correctness: agreement's correctness risk over alpha on 8 of 13", float(x2["agree_complete_corr_risk_over_alpha"]), 8.0, 0.0)
        chk("natural_y, correctness: >= 40% on 4 patterns", float(len(x2["corr_pattern_cert_ge_40"])), 4.0, 0.0)
        chk_bool("natural_y, correctness: complete-record correctness fails only on hmeq debtinc", x2["corr_complete_viol_over_lim"] == ["hmeq:debtinc"]
                 and x2["per_pattern"]["hmeq:debtinc"]["corr_complete"]["violation_rate"] == 1.0)
        sub_has("violates in $20.5\\%$ of\nredraws, while the full-record ratio ($0.3\\%$)", "$\\Gamma = 1.5$ already keeps the violation rate at $2.5\\%$",
                "valid under any mechanism (worst $4.4\\%$ over $13$ patterns) and\ncertifies $30.4\\%$ against $90.7\\%$",
                "(on\n\\texttt{hmeq} the default rate is $8.9\\%$ among complete and $35.0\\%$ among incomplete",
                "violates on $7$ of\n$26$ patterns (worst $100\\%$), the arm that ignores $Y$ on $3$ above $10\\%$ and a fourth at $8.8\\%$ (worst $20.5\\%$)", "estimated ratio at $38.2\\%$",
                "stays at $0.3\\%$ but certifies $22.6\\%$,\nwith a mean abstention rate of $87\\%$", "with $\\Gamma_m$ up to $15.8$,\ncertifies $1.1\\%$",
                "$\\Gamma = 1.5$ already keeps the violation rate at $2.5\\%$\n(certifying $31.9\\%$), mostly because patterns abstain ($84\\%$ of pattern--redraw pairs): given a selection the worst rate is\n$8.9\\%$; at $\\alpha = 0.05$ its worst pattern violates in $51.8\\%$ of redraws, and $\\Gamma = 3$ is needed", "(\\texttt{bank\\_nat}: $95.3$ to $13.8\\%$)",
                "holds (worst $4.4\\%$, on a pool of $97$ records;", "It certifies $30.4\\%$ on average, $40\\%$ or more on $4$", "against $90.7\\%$ for the",
                "exceeds $\\alpha$ on $8$\nof the $13$ patterns", "debt-to-income missing: $100\\%$)")

    # ---------- pre-registered natural-missingness replication (protocol_natural.json) ----------
    nd = load(C / "natural_prereg_decisions.json")
    if nd:
        pn = json.loads(Path("results/protocol_natural.json").read_text())
        commit_order_check("natural: protocol frozen before the models (commit order)", "b5b98d8", "HEAD")
        chk_bool("natural: decisions recomputed from the stored runs match", all(
            nd["datasets"][n_]["true_max"] == json.loads((C / f"u1_natural_{n_}.json").read_text())["cells"]["s1.0_a0.10"]["true"]["violation_rate_max"]
            for n_ in pn["datasets"]))
        chk_bool("natural: P1 holds, P2 and P3 fail", nd["P1"] and not nd["P2"] and not nd["P3"])
        dd = nd["datasets"]
        chk_bool("natural: all three included (non-degenerate)", all(v_["included"] for v_ in dd.values()))
        chk("natural: decision-1 range 14-17%", 100 * min(v_["frac_decision_1"] for v_ in dd.values()) + 100 * max(v_["frac_decision_1"] for v_ in dd.values()), 14.4 + 17.0, 0.1)
        chk("natural: worst true-ratio violation 3.2% (hmeq)", 100 * max(v_["true_max"] for v_ in dd.values()), 3.2, 0.05)
        chk("natural: support2 / bank_nat true 0", 100 * (dd["support2"]["true_max"] + dd["bank_nat"]["true_max"]), 0.0, 0.0)
        h_ = json.loads((C / "u1_natural_hmeq.json").read_text())
        hv = np.array(h_["cells"]["s1.0_a0.10"]["naive"]["violation_rate_per_pattern"])
        chk("natural, hmeq: patterns over 10% under MCAR (3 of 26)", float((hv > 0.10).sum()) + float(len(hv)) / 100, 3.26, 0.0)
        chk("natural, hmeq: those rates 100/84/26%", float(np.sort(np.round(100 * hv))[-3:].sum()), 100 + 84 + 26, 0.0)
        hp = [",".join(p_) for p_ in h_["patterns"]]
        chk("natural, hmeq: {debtinc} violation rate 26%", 100 * hv[hp.index("debtinc") - 1], 26.0, 0.5)
        chk("natural, hmeq: {debtinc} share of records 17%", 100 * h_["cells"]["s1.0_a0.10"]["pattern_probs"][hp.index("debtinc")], 17.0, 0.5)
        chk("natural, hmeq: marginal share over 14.6%", 100 * dd["hmeq"]["marg_over"], 14.6, 0.05)
        chk("natural, hmeq: true-ratio mean violation 0.25%", 100 * dd["hmeq"]["true_mean"], 0.25, 0.005)
        chk("natural, hmeq: coverage true 50.0 vs MCAR 80.6", 100 * dd["hmeq"]["cov_true"] + 1000 * dd["hmeq"]["cov_naive"], 50.0 + 806.0, 0.6)
        chk("natural: pools 749/670/6162", float(dd["support2"]["n_pool"] + dd["hmeq"]["n_pool"] + dd["bank_nat"]["n_pool"]), 749 + 670 + 6162, 0.0)
        chk("natural: modelled patterns 13/26/7", float(100 * dd["support2"]["n_patterns"] + 10 * dd["hmeq"]["n_patterns"] + dd["bank_nat"]["n_patterns"]), 1300 + 260 + 7, 0.0)
        chk_bool("natural: no violation in any cell or arm on support2 and bank_nat", all(
            c_[a_]["violation_rate_max"] == 0 and c_["marginal"]["frac_patterns_truly_over_mean"] == 0
            for n_ in ("support2", "bank_nat") for c_ in json.loads((C / f"u1_natural_{n_}.json").read_text())["cells"].values()
            for a_ in ("naive", "true", "est_max", "est_q95", "web", "wcrc")))
        for n_, rec_, ab_ in (("support2", 18, 77), ("hmeq", 20, 73)):
            t_ = json.loads((C / f"u1_natural_{n_}.json").read_text())["cells"]["s1.0_a0.10"]["true"]
            chk(f"natural, {n_}: true-ratio walk keeps {rec_} records, abstains on {ab_}%", round(t_["records_used_mean"]) + round(100 * t_["abstain_rate_mean"]) / 1000, rec_ + ab_ / 1000, 0.0)
        sub_has("keeps $18$ and $20$ records on average", "abstains on $77$ and $73\\%$ of patterns")
        chk_bool("natural: protocol records the key-sorting amendment", len(pn.get("amendments", [])) == 1)
        sub_has("rejection with the true ratio stays within $\\delta$ (worst $3.2\\%$)", "$3$ of $26$ patterns violate",
                "commonest (debt-to-income missing, $17\\%$ of records) in $26\\%$", "leaves $14.6\\%$ of patterns over budget",
                "($14$--$17\\%$ of decisions are $1$). P1 holds ($0$, $3.2$ and\n$0\\%$)", "(in $100$, $84$ and $26\\%$ of redraws)",
                "against $0.25\\%$ for the true ratio, whose coverage is $50.0\\%$\nagainst $80.6\\%$",
                "$749$ complete held-out records, $13$ modelled\npatterns", "$670$, $26$", "$6{,}162$, $7$")

    vb = load(C / "u1_pattern_validity_iid.json")
    if vb:
        big = [n_ for n_, v_ in vb["datasets"].items() if next(iter(v_.values()))["n_pool"] >= 900]
        chk("resampling: datasets with pools of 900 or more (3)", float(len(big)), 3.0, 0.0)
        chk("resampling, large pools: marginal share over budget (20.4%)",
            100 * float(np.mean([c_["delta_0.05"]["marg_frac_patterns_truly_over_mean"] for n_ in big for c_ in vb["datasets"][n_].values()])), 20.4, 0.05)
        chk("resampling, large pools: per pattern (1.1%)",
            100 * float(np.mean([c_["delta_0.05"]["pc_violation_rate_mean"] for n_ in big for c_ in vb["datasets"][n_].values()])), 1.1, 0.05)
        sub_has("leaves $20.4\\%$ of patterns over budget and\nper-pattern calibration $1.1\\%$")

    # ---------- appendix tables added from stored artifacts (make_appendix_extra.py) ----------
    import importlib.util as _ilu, tempfile as _tf
    _spec = _ilu.spec_from_file_location("apx", Path("scripts/make_appendix_extra.py"))
    if _spec and Path("scripts/make_appendix_extra.py").exists():
        apx = _ilu.module_from_spec(_spec); _spec.loader.exec_module(apx)
        for fn, lines in (("validity_iid_table.tex", apx.validity()), ("covertype_cells_table.tex", apx.covertype()),
                          ("adult_diag_table.tex", apx.adult()), ("latency_table.tex", apx.latency()),
                          ("amendments_table.tex", apx.amendments()), ("selective_table.tex", apx.selective()),
                          ("mechanisms_table.tex", apx.mechanisms()), ("model_agnostic_table.tex", apx.model_agnostic()),
                          ("strict_table.tex", apx.strict())):
            chk_bool(f"appendix table {fn} is current (regenerated == stored)",
                     Path("paper/tables", fn).read_text() == "\n".join(lines) + "\n")
    ct = load(C / "u1_pattern_covertype.json")
    if ct:
        cc = ct["datasets"]["covertype"]
        dm = [100 * v["box_marg"]["frac_patterns_demonstrably_over"] for v in cc.values()]
        chk("covertype per cell: marginal demonstrably over, min (appendix: 10.8)", min(dm), 10.8, 0.05)
        chk("covertype per cell: marginal demonstrably over, max (appendix: 41.2)", max(dm), 41.2, 0.05)
        for k_, want in ((5, 18.0), (16, 26.7), (27, 35.2)):
            chk(f"covertype: marginal mean over cells with k = {k_} (appendix: {want})",
                float(np.mean([100 * v["box_marg"]["frac_patterns_demonstrably_over"] for v in cc.values() if v["k"] == k_])), want, 0.05)
        chk("covertype per cell: pattern demonstrably over, max (appendix: 0.8)",
            max(100 * v["box_pc"]["frac_patterns_demonstrably_over"] for v in cc.values()), 0.8, 0.05)
        cost = [100 * (v["box_marg"]["cov"] - v["box_pc"]["cov"]) for v in cc.values()]
        chk("covertype per cell: coverage cost, min (appendix: 0.4)", min(cost), 0.4, 0.05)
        chk("covertype per cell: coverage cost, max (appendix: 5.8)", max(cost), 5.8, 0.05)
        parts = {}
        for r in ("0.1", "0.3", "0.5"):
            parts.update(load(C / f"u1_pattern_covertype_r{r}.json")["datasets"]["covertype"])
        chk_bool("covertype: combined artifact equals its three per-rate runs", parts == cc)
        sub_has("between $10.8$ and $41.2\\%$", "average $18.0$, $26.7$ and $35.2\\%$", "at most $0.8\\%$ at a coverage cost of\n$0.35$ to $5.8$ points")
    val = load(C / "u1_pattern_validity_iid.json")
    if val:
        vc = [v for d_ in val["datasets"].values() for v in d_.values()]
        small = sorted(v["n_cal"] for v in vc if v["n_cal"] < 60)
        chk("validity table: smallest pools, min n (appendix: 30)", float(small[0]), 30.0, 0.0)
        chk("validity table: smallest pools, max n below 60 (appendix: 58)", float(small[-1]), 58.0, 0.0)
        chk("validity table: marginal share truly over, worst (appendix: 35% on adult)",
            100 * max(v["delta_0.05"]["marg_frac_patterns_truly_over_mean"] for v in val["datasets"]["adult"].values()), 35.0, 0.05)
        chk_bool("validity table: the 35% worst share is adult's",
                 max(val["datasets"], key=lambda d_: max(v["delta_0.05"]["marg_frac_patterns_truly_over_mean"] for v in val["datasets"][d_].values())) == "adult")
        sub_has("($63$ of $1{,}000$)", "reaches $35\\%$ on \\texttt{adult}", "pools ($61$ to $117$ records, so calibration halves of $n = 30$ to $58$)")
    kn = load(C / "adult_seed0_knife_edge.json")
    if kn and "patterns_canonical" in kn:
        over = [p_ for p_ in kn["patterns"] if p_["true_pattern_risk"] > 0.10]
        chk_bool("adult diagnostic: exactly patterns 2 and 6 exceed alpha", [p_["pattern"] for p_ in over] == [2, 6])
        chk_bool("adult diagnostic: both hide workclass/education/marital-status/occupation",
                 all({"workclass", "education", "marital-status", "occupation"} <= set(p_["missing_features"]) for p_ in over))
        chk_bool("adult diagnostic: drivers include education-num", "education-num" in kn["drivers"])
        chk_bool("adult diagnostic: the narrowest box for every pattern (grid index 100)",
                 all(p_["grid_index"] == 100 for p_ in kn["patterns"]))
        chk("adult diagnostic: canonical model, largest true risk (appendix: 0.073)",
            max(p_["true_pattern_risk"] for p_ in kn["patterns_canonical"]), 0.073, 0.0005)
        sub_has("(largest true risk $0.073$)", "the narrowest\nbox, for every pattern")
    lat = load(R / "verifier_latency.json")
    if lat:
        ex = [v["exact_ms_per_feature"] for v in lat["datasets"].values()]
        chk_bool("latency: exact per feature within the stated 1--4 ms (rounded)", 0.5 <= min(ex) and max(ex) < 4.5)
        chk("latency: cold per-record worst (appendix: 12.4 ms)", max(v["cold_exact_ms_per_sample"] for v in lat["datasets"].values()), 12.4, 0.05)
        sub_has("costs at most $12.4$\\,ms", "with the current\nverifier on one thread")
    # the reproducibility map names only files that exist
    if SUBMISSION_TEX.exists():
        import re as _re, glob as _glob
        src = SUBMISSION_TEX.read_text()
        if "\\label{tab:repro}" in src:
            seg = src[src.index("\\label{tab:repro}"):]
            seg = seg[:seg.index("\\end{tabular}")].replace("\\allowbreak{}", "")
            names = {n_.replace("\\_\\allowbreak{}", "_").replace("\\_", "_")
                     for n_ in _re.findall(r"\\texttt\{([^}]*)\}", seg)}
            missing = []
            for n_ in sorted(names):
                n_ = n_.split(" ")[0].replace("{0..4}", "[0-4]")
                if n_.startswith("--"):                   # a command-line flag, not a file
                    continue
                T1D_ = Path("research/breakthrough/t1")   # the conditional-rule experiment's own folder
                if n_.endswith(".py"):
                    ok = Path("scripts", n_).exists() or Path(n_).exists() or (T1D_ / n_).exists()
                else:
                    ok = bool(_glob.glob(str(C / n_)) or _glob.glob(str(R / n_)) or _glob.glob(str(T1D_ / n_)))
                if not ok:
                    missing.append(n_)
            chk_bool(f"reproducibility map: every named script and artifact exists (missing: {missing})", not missing)

    # ---------- references ----------
    # Recent venues' programme chairs presumed rejection for two hallucinated references; the
    # gate holds every entry to a ledger confirmed against primary sources.
    import subprocess as _sp
    if SUBMISSION_TEX.exists():
        ref = _sp.run([sys.executable, "scripts/check_references.py"], capture_output=True, text=True)
        chk_bool("every reference matches its verified source (check_references.py)",
                 ref.returncode == 0)
    else:
        # the public code release does not include the manuscript: the checks of the paper's
        # text are skipped, every check of the artifacts still runs
        print(f"NOTE: {SUBMISSION_TEX} not present; checks of the manuscript text were skipped")

    # ---------- report ----------
    print(f"{'='*72}\nv2 NUMBER VERIFICATION\n{'='*72}")
    for line in PASS:
        print(f"  [ OK ] {line}")
    for line in FAIL:
        print(f"  [FAIL] {line}")
    print(f"{'-'*72}\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("\nSome documented v2 numbers do not match their artifacts. Fix the "
              "docs or re-run the experiment before citing them.")
        return 1
    print("\nALL v2 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
