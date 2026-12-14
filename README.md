# Pattern-Conditional Risk Control for Decisions under Missing Features

Code, pre-registered protocols, result files and model checkpoints for the paper
*Pattern-Conditional Risk Control for Decisions under Missing Features* (Suan Lee, Semyung University). The paper is under review; the manuscript
is not included here and will be added after the review.

This repository is a clean export of the development repository. Each pre-registered
protocol (`results/protocol_*.json`, `research/*/protocol_*.json`) records its hypotheses,
decision rules and amendments; the development history in which each protocol was
committed before its run is not part of this export.

`scripts/verify_v2_numbers.py` checks every reported quantity against the stored
artifacts. Here it runs every artifact check and skips, with a note for each, the checks
of the paper's text and of the commit order of protocols and runs, which need the manuscript
and the development history.

## Reproduce

    pip install -r requirements.txt
    bash scripts/run_confirmatory_v2.sh     # every experiment in order, CPU only
    python3 scripts/make_main_table.py
    python3 scripts/make_family_table.py
    python3 scripts/make_appendix_extra.py  # appendix tables from stored artifacts
    python3 scripts/verify_v2_numbers.py    # cross-checks the reported numbers

`verify_v2_numbers.py` re-derives the closed-form propositions, checks every
reported quantity against the stored artifacts, and FAILS if a required artifact
is missing rather than silently skipping its checks.

`scripts/check_mask_pairing.py` is the protocol gate: it asserts that every
script draws the same calibration split and the same missingness masks at a given
seed, so cross-arm comparisons are paired.

## Layout

    src/                  model, exact 1-D verifier, shared protocol sampling
    scripts/              experiments, table/figure generators, verification
    results/confirmatory/ pre-registered run, seeds 0-4
    results/protocol_v2.json   the frozen protocol and its amendment log

The retrained models of the model-seed studies (`models/seeds/sK`, 27 MB) are not shipped
to keep the repository small; `scripts/run_u1_model_seeds.py` (step 7 of
`run_confirmatory_v2.sh`) retrains them into that folder before the scripts that take
`--ckpt-dir models/seeds/sK` run.

`models/` contains the nine trained checkpoints the pipeline consumes (5.4 MB),
so reproduction needs no external download. `scripts/train_canonical_models.py`
retrains them from scratch; note that the shipped checkpoints predate that script
and their seed was not recorded, so retraining gives statistically equivalent but
not identical weights. The model-seed study quantifies that band: coverage has a
standard deviation of 2.9pp across retrainings. It cannot establish the (1 - delta) guarantee,
because its evaluations share test pools and splits.

## Main experiment

    python3 scripts/run_u1_decisive.py                    # canonical model
    python3 scripts/run_u1_decisive.py --ckpt-dir models/seeds/sK \
        --out results/confirmatory/u1_decisive_seedK.json # retrained model K
    python3 scripts/analyse_decisive_ext.py               # k-cell analysis (exploratory)
    python3 scripts/make_decisive_outputs.py              # Table 2 and Figure 3

## Pattern-conditional calibration

    python3 scripts/run_u1_pattern.py                     # canonical model
    python3 scripts/run_u1_pattern.py --ckpt-dir models/seeds/sK \
        --out results/confirmatory/u1_pattern_seedK.json  # retrained model K
    python3 scripts/make_pattern_outputs.py               # Table 1 and Figure 2
    python3 scripts/run_u1_pattern_validity.py            # direct check of the guarantee (exploratory)

## Beyond MCAR (CCMV)

    python3 scripts/run_u1_mar.py                         # pre-registered MAR experiment
    python3 scripts/run_u1_mar_v2.py --datasets D --gammas 0.0 0.5 1.0 1.5 --out results/confirmatory/u1_mar_v4_D.json
                                                          # corrected design + added arms (exploratory)
    python3 scripts/run_u1_bin_exact.py                   # exact instance of Prop. ccmv(iii)
    python3 scripts/make_mar_outputs.py                   # MAR tables

## Fresh datasets (protocol_mar.json part B, contingent part A)

    python3 scripts/check_partB_degeneracy.py             # non-degeneracy rule (models/extra)
    python3 scripts/run_u1_pattern.py --ckpt-dir models/extra --datasets covertype --rates R \
        --out results/confirmatory/u1_pattern_covertype_rR.json      # R = 0.1, 0.3, 0.5, then --merge
    python3 scripts/run_u1_mar.py --ckpt-dir models/extra --datasets covertype \
        --out results/confirmatory/u1_mar_partA_covertype.json
    python3 scripts/combine_mar_partA.py                  # part A rules with covertype

The paper's appendix (Reproducibility) maps every table and figure to the scripts and
artifacts behind it.

The comparisons and decision rules are in results/protocol_decisive.json and
results/protocol_pattern.json, each fixed before its experiment was run.
