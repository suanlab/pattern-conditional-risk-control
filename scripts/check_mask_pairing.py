"""Assert that every v2 script draws the SAME split and masks at a given seed.

`results/protocol_v2.json` pre-registers
`masks_shared_across_all_methods_and_configurations: true`. It was false: two RNG
consumption orders had grown up side by side and agreed only at the chance rate,
which made every cross-script comparison in the paper unpaired -- including the
headline "at the same radius, calibrating cuts the worst-case risk fourfold".

This script imports the sampling entry point each experiment now uses and checks
they coincide exactly. It is cheap enough to run in CI and in the confirmatory
pipeline, so the property cannot silently rot again.

Exit code is non-zero on any mismatch.

Usage:
    python3 -u scripts/check_mask_pairing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.protocol_sampling import make_split, mask_table, masks_by_mode, n_missing  # noqa: E402

DATASETS = ["adult", "spambase", "heart_disease", "credit", "breast_cancer",
            "diabetes", "phoneme", "ilpd", "cylinder_bands"]
SEEDS = [0, 1, 2, 3, 4]


MASK_DRAWERS = [
    "run_u1_risk_calibration_pilot.py", "run_u1_stress.py", "run_u1_robust_mnar.py",
    "run_u1_acquisition.py", "run_u1_curve_multiseed.py", "run_u1_corB_groups.py",
    "run_kg2_conformal_validity.py", "audit_loop_risk.py", "audit_loop_repair.py",
    "run_u1_model_seeds.py", "run_u1_k_sweep.py", "run_u1_mc_baseline.py",
    "run_strong_baselines.py",
]


def check_callers() -> list[str]:
    """Every mask-drawing script must go through src.protocol_sampling.

    Testing the module in isolation says nothing about whether the experiments
    call it. An audit found run_strong_baselines.py rolling its own
    RandomState while supplying a column the paper sets against a shared-mask
    arm, and this gate did not notice.
    """
    here = Path(__file__).resolve().parent
    offenders = []
    for name in MASK_DRAWERS:
        f = here / name
        if not f.exists():
            offenders.append(f"{name}: ABSENT")
            continue
        src = f.read_text()
        if "protocol_sampling" not in src:
            offenders.append(f"{name}: does not import src.protocol_sampling")
        elif "np.random.RandomState" in src and "mask_table" not in src:
            offenders.append(f"{name}: imports the module but still rolls its own masks")
    return offenders


def main() -> int:
    bad = []
    offenders = check_callers()
    print("caller audit: every mask-drawing script must use src.protocol_sampling")
    for o in offenders:
        print(f"  OFFENDER {o}")
    print(f"  {len(MASK_DRAWERS) - len(offenders)}/{len(MASK_DRAWERS)} compliant\n")
    print(f"{'dataset':16s} {'seed':>4s} {'n':>6s} {'k':>3s} "
          f"{'split':>6s} {'mcar':>6s} {'order-indep':>12s} {'shift-pairs':>12s}")
    print("-" * 74)
    for name in DATASETS:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        X = info.X_test.float().numpy()
        Xtr = info.X_train.float().numpy()
        d, n = info.num_features, len(X)
        k = n_missing(d, 0.10)
        ref = np.median(Xtr, axis=0)
        for seed in SEEDS:
            cal, ev = make_split(n, seed)
            cal2, ev2 = make_split(n, seed)
            split_ok = np.array_equal(cal, cal2) and np.array_equal(ev, ev2)

            # the mask table must not depend on how many draws a caller already made
            a = mask_table(X, d, k, seed, "mcar")
            np.random.RandomState(seed).permutation(n)      # burn an unrelated stream
            _ = np.random.rand(1000)
            b = mask_table(X, d, k, seed, "mcar")
            order_ok = all(np.array_equal(a[i], b[i]) for i in range(n))

            # an index keeps its mask whichever half it lands in, and the MCAR
            # half of a shifted arm matches the matched-MCAR arm exactly
            shifted = masks_by_mode(X, d, k, seed, cal, ev, "mcar", "extreme", ref)
            matched = masks_by_mode(X, d, k, seed, cal, ev, "mcar", "mcar", ref)
            pair_ok = all(np.array_equal(shifted[int(i)], matched[int(i)]) for i in cal)
            mnar = mask_table(X, d, k, seed, "extreme", ref)
            pair_ok &= all(np.array_equal(shifted[int(i)], mnar[int(i)]) for i in ev)

            mcar_ok = all(np.array_equal(a[int(i)], matched[int(i)])
                          for i in list(cal) + list(ev))

            ok = split_ok and order_ok and pair_ok and mcar_ok
            if not ok:
                bad.append((name, seed, split_ok, mcar_ok, order_ok, pair_ok))
            if seed == 0:
                print(f"{name:16s} {seed:4d} {n:6d} {k:3d} "
                      f"{str(split_ok):>6s} {str(mcar_ok):>6s} "
                      f"{str(order_ok):>12s} {str(pair_ok):>12s}")

    print("-" * 74)
    if offenders:
        print(f"{len(offenders)} script(s) bypass the shared sampler; "
              f"cross-arm comparisons are not paired.")
        return 1
    if bad:
        for row in bad:
            print(f"  MISMATCH {row}")
        print(f"\n{len(bad)} (dataset, seed) cells are not paired. "
              f"Cross-script comparisons are invalid.")
        return 1
    print(f"all {len(DATASETS)} datasets x {len(SEEDS)} seeds: split, MCAR masks, "
          f"order-independence and shift pairing all identical.")
    print("cross-script comparisons are paired.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
