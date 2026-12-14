#!/usr/bin/env bash
# Confirmatory rerun of the pre-registered protocol (results/protocol_v2.json).
#
# Everything under results/confirmatory/ is produced by this script with the
# confirmatory seed set (0-4) and nothing else. The exploratory files at the top
# level of results/ used seeds 0-2 and stay where they are; the paper must not
# mix the two. Re-running this script must reproduce the confirmatory numbers
# exactly, because every entry point is seeded.
#
# Steps 5-8 were added after the internal audit log: the default-box curve (B2) and the loop
# calibration (B1) had no artifact at all, and the grouping and conformal rows
# were still being cited from exploratory 3-seed runs (H2).
#
# Usage:  bash scripts/run_confirmatory_v2.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="0 1 2 3 4"
DATASETS="adult spambase heart_disease credit breast_cancer diabetes phoneme ilpd cylinder_bands"
# Set OUT to a fresh directory to regenerate without touching the shipped artifacts
# (e.g. OUT=results/rerun bash scripts/run_confirmatory_v2.sh); the MAR runner refuses
# to resume a file produced under another configuration.
OUT=${OUT:-results/confirmatory}
mkdir -p "$OUT"
mkdir -p "$OUT"

echo "=== [0/15] preflight ==="
# Every experiment does `if not ckpt.exists(): return None`, so a fresh clone used
# to get a silent per-dataset skip instead of an error. Fail loudly instead.
missing=0
for d in $DATASETS; do
  [ -f "models/identifiable_nam_$d.pt" ] || { echo "  MISSING models/identifiable_nam_$d.pt"; missing=1; }
done
if [ "$missing" = 1 ]; then
  echo "  -> run: python3 scripts/train_canonical_models.py --force"
  echo "     (retrained weights are statistically equivalent, not identical;"
  echo "      see the script docstring)"
  exit 1
fi
echo "  all nine checkpoints present"
echo "  protocol gate: masks must be shared across every script"
python3 -u scripts/check_mask_pairing.py

echo
echo "=== confirmatory rerun, seeds: $SEEDS ==="
echo "protocol: results/protocol_v2.json (frozen $(python3 -c "import json;print(json.load(open('results/protocol_v2.json'))['frozen_on'])"))"

echo
echo "--- [1/15] risk calibration (Thm U1): alpha sweep ---"
python3 -u scripts/run_u1_risk_calibration_pilot.py \
    --seeds $SEEDS --out "$OUT/u1_pilot.json"

echo
echo "--- [2/15] stress: mask shift, radius floor, vector chain ---"
python3 -u scripts/run_u1_stress.py \
    --seeds $SEEDS --out "$OUT/u1_stress.json"

echo
echo "--- [3/15] robust calibration over the mechanism family (Prop. U3) ---"
python3 -u scripts/run_u1_robust_mnar.py \
    --seeds $SEEDS --out "$OUT/u1_robust_mnar.json"

echo
echo "--- [4/15] certified acquisition, k=4 ---"
python3 -u scripts/run_u1_acquisition.py \
    --seeds $SEEDS --k-missing 4 --out "$OUT/u1_acquisition.json"

echo
echo "--- [5/15] full tau curve per seed (the DEFAULT box needs its own artifact) ---"
python3 -u scripts/run_u1_curve_multiseed.py \
    --seeds $SEEDS --out "$OUT/u1_curve_multiseed.json"

echo
echo "--- [6/15] mask-group conditional calibration (Cor. B) ---"
python3 -u scripts/run_u1_corB_groups.py \
    --datasets $DATASETS --seeds $SEEDS --out "$OUT/u1_corB.json"

echo
echo "--- [7/15] conformal completion set vs risk calibration (ablation row) ---"
python3 -u scripts/run_kg2_conformal_validity.py \
    --datasets $DATASETS --seeds $SEEDS --out "$OUT/kg2_conformal_validity.json"

echo
echo "--- [8/15] acquisition loop: step-0 calibration is unsound, loop rule is not ---"
python3 -u scripts/audit_loop_risk.py \
    --seeds $SEEDS --k-missing 4 --out "$OUT/u1_loop_risk_step0.json"
python3 -u scripts/audit_loop_repair.py \
    --seeds $SEEDS --k-missing 4 --out "$OUT/u1_loop_calibration.json"

echo
echo "--- [9/15] model-training variance (was missing from this pipeline) ---"
python3 -u scripts/run_u1_model_seeds.py \
    --cal-seeds $SEEDS --out "$OUT/u1_model_seeds.json"

echo
echo "--- [10/15] k sweep: does avoiding alpha/k actually buy coverage? ---"
python3 -u scripts/run_u1_k_sweep.py --seeds $SEEDS --out "$OUT/u1_k_sweep.json"

echo
echo "--- [11/15] is the exact bound load-bearing, or would MC agreement do? ---"
python3 -u scripts/run_u1_mc_baseline.py --skip-xgb --seeds $SEEDS \
    --out "$OUT/u1_mc_baseline.json"

echo
echo "--- [12/15] paired bootstrap intervals for every comparative claim ---"
python3 -u scripts/run_u1_bootstrap_ci.py --out "$OUT/u1_bootstrap_ci.json"

echo
echo "--- [13/15] boosted baselines, matched tuning budget ---"
python3 -u scripts/run_strong_baselines.py --out results/strong_baselines_tuned.json

echo
echo "--- [14/15] multiclass: exact pairwise bound vs the loose argmax rule ---"
python3 -u scripts/run_u1_multiclass.py --seeds 0 1 2 \
    --exact-pairwise --out results/u1_multiclass_exact.json

echo
echo "--- [15/15] what does the work: set vs no set, ours vs conformal, exact vs MC ---"
python3 -u scripts/run_u1_what_does_the_work.py --seeds $SEEDS \
    --out "$OUT/u1_what_does_the_work.json"

# ---- the current paper's experiments (added after an external audit found this
# ---- entry point stopped at step 15). Each is a separate, seeded script.
echo
echo "--- [16] decisive comparison, canonical + five retrained models, with per-seed counts ---"
python3 -u scripts/run_u1_decisive.py --out "$OUT/u1_decisive_ext_counts.json"
for s in 0 1 2 3 4; do
  python3 -u scripts/run_u1_decisive.py --ckpt-dir models/seeds/s$s --out "$OUT/u1_decisive_ext_seed$s.json"
done
python3 -u scripts/analyse_decisive_ext.py --dir "$OUT"

echo
echo "--- [17] pattern-conditional calibration (protocol_pattern.json) ---"
python3 -u scripts/run_u1_pattern.py --out "$OUT/u1_pattern.json"
for s in 0 1 2 3 4; do
  python3 -u scripts/run_u1_pattern.py --ckpt-dir models/seeds/s$s --out "$OUT/u1_pattern_seed$s.json"
done
python3 -u scripts/run_u1_pattern_validity.py --out "$OUT/u1_pattern_validity_iid.json"

echo
echo "--- [18] beyond MCAR: pre-registered run, corrected design, CCMV violation, exact bin instance ---"
python3 -u scripts/run_u1_mar.py --out "$OUT/u1_mar.json"
python3 -u scripts/run_u1_mar.py --est-clip 0.95 --out "$OUT/u1_mar_clip95.json"
for d in phoneme spambase adult; do
  # v4 = the corrected design with the binned heuristic's tie fix (the tables read v4)
  python3 -u scripts/run_u1_mar_v2.py --datasets $d --gammas 0.0 0.5 1.0 1.5 --out "$OUT/u1_mar_v4_$d.json"
  python3 -u scripts/run_u1_mar_v2.py --datasets $d --gammas 0.5 1.0 --alphas 0.10 --violate 1.5 --out "$OUT/u1_mar_violate_$d.json"
  for e in 0.25 0.5 1.0; do
    python3 -u scripts/run_u1_mar_v2.py --datasets $d --gammas 0.5 1.0 --alphas 0.10 --violate $e --out "$OUT/u1_mar_violate_eta${e}_$d.json"
  done
  # robustness: five retrained models, three panel splits, the gamma = 0 control
  for s in 0 1 2 3 4; do
    python3 -u scripts/run_u1_mar_v2.py --datasets $d --gammas 1.0 --alphas 0.10 --ckpt-dir models/seeds/s$s --out "$OUT/u1_mar_seed${s}_$d.json"
  done
  for p in 1 2 3; do
    python3 -u scripts/run_u1_mar_v2.py --datasets $d --gammas 1.0 --alphas 0.10 --panel-seed $p --out "$OUT/u1_mar_panel${p}_$d.json"
  done
  python3 -u scripts/run_u1_mar_v2.py --datasets $d --gammas 0.0 --alphas 0.10 --out "$OUT/u1_mar_gamma0_$d.json"
done
python3 -u scripts/run_u1_bin_exact.py --out "$OUT/u1_bin_exact.json"
python3 -u scripts/run_u1_natural.py --dataset adult --out "$OUT/u1_natural_adult.json"
python3 -u scripts/diag_adult_knife_edge.py

echo
echo "--- [19] pre-registered fresh datasets (protocol_mar.json part B, contingent part A) ---"
# models/extra/*.pt ship with the supplementary; retraining is optional:
#   python3 -u scripts/train_extra_models.py --dataset covertype
#   python3 -u scripts/train_extra_models.py --dataset diabetes130
python3 -u scripts/check_partB_degeneracy.py --out "$OUT/partB_degeneracy.json"
for r in 0.1 0.3 0.5; do
  python3 -u scripts/run_u1_pattern.py --ckpt-dir models/extra --datasets covertype --rates $r --out "$OUT/u1_pattern_covertype_r$r.json"
done
python3 scripts/run_u1_pattern.py --merge "$OUT"/u1_pattern_covertype_r0.1.json "$OUT"/u1_pattern_covertype_r0.3.json \
    "$OUT"/u1_pattern_covertype_r0.5.json --out "$OUT/u1_pattern_covertype.json"
python3 -u scripts/run_u1_mar.py --ckpt-dir models/extra --datasets covertype --out "$OUT/u1_mar_partA_covertype.json"
python3 scripts/combine_mar_partA.py --out "$OUT/u1_mar_partA_combined.json"
python3 -u scripts/run_u1_mar_v2.py --ckpt-dir models/extra --datasets covertype --gammas 0.0 0.5 1.0 1.5 --out "$OUT/u1_mar_v4_covertype.json"

echo
echo "--- [20] second review round (exploratory): other mechanisms, true labels, other model, data handling ---"
for mech in ccmv_mnar mar_noccmv; do
  for d in phoneme spambase adult; do
    python3 -u scripts/run_u1_mar_v2.py --datasets $d --gammas 0.0 0.5 1.0 1.5 --mechanism $mech --out "$OUT/u1_mar_mech_${mech}_$d.json"
  done
done
python3 -u scripts/run_u1_selective_accuracy.py --out "$OUT/u1_selective_accuracy.json"
python3 -u scripts/run_u1_model_agnostic.py --out "$OUT/u1_model_agnostic.json"
python3 -u scripts/run_u1_pattern.py --datasets adult --exclude-natural-missing --out "$OUT/u1_pattern_adult_no_natural_missing.json"
# a mechanism learned from real clinical missingness (thyroid lab tests not ordered)
#   python3 -u scripts/train_extra_models.py --dataset sick --epochs 100 --batch-size 256   (checkpoint shipped)
python3 -u scripts/check_partB_degeneracy.py --datasets sick --out "$OUT/sick_degeneracy.json"
python3 -u scripts/run_u1_natural.py --dataset sick --ckpt-dir models/extra --out "$OUT/u1_natural_sick.json"

echo
echo "=== done. confirmatory artifacts in $OUT ==="
ls -la "$OUT"
echo
echo "now run: python3 scripts/make_decisive_outputs.py; python3 scripts/make_pattern_outputs.py; python3 scripts/make_mar_outputs.py"
echo "         python3 scripts/make_main_table.py"
echo "         python3 scripts/make_family_table.py"
echo "         python3 scripts/make_work_table.py"
echo "         python3 scripts/make_appendix_extra.py"
echo "         python3 scripts/verify_v2_numbers.py   # source-level"
echo "         python3 scripts/check_pdf.py           # rendered submission"
