"""Paired intervals AND exact tests for every comparative claim in the paper.

A percentile bootstrap of the mean of a one-signed difference vector cannot
produce an interval containing zero: no resample can flip the sign. So
"excludes zero" was a restatement of one-signedness, not a test, and two of the
claims it certified rest on four effective pairs. An audit caught this.

We therefore report, alongside the interval, an exact two-sided sign/permutation
test over the non-zero pairs -- whose minimum attainable p at n effective pairs
is 2^{1-n}, so it cannot manufacture significance the design does not support --
and a Benjamini-Hochberg correction across all comparisons, which the paper had
promised and dropped.

An audit observed that the paper reports gaps of 0.6pp, 1.1pp and 0.03
acquisitions with no interval anywhere, while separately reporting that retraining
alone moves coverage by up to 2.9pp of standard deviation. Both cannot stand: a
measured noise floor has to be propagated into the comparisons it dominates.

This resamples DATASETS (the only units that are plausibly independent -- the five
calibration seeds re-partition a common test pool and share one checkpoint) and
reports a percentile interval for each paired difference. Where zero is inside the
interval, the paper must not claim the effect.

Usage:
    python3 -u scripts/run_u1_bootstrap_ci.py --out results/confirmatory/u1_bootstrap_ci.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import itertools

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

C = Path("results/confirmatory")


def load(n):
    return json.load(open(C / n))


def sign_p(d):
    """Exact two-sided sign/permutation p over the NON-ZERO pairs.

    Ties carry no information about direction, so they are dropped; with m
    non-zero pairs the smallest attainable p is 2^{1-m}. At m = 4 that is 0.125,
    which is why two of our claims cannot reach 5% however large their mean.
    """
    d = np.asarray(d, dtype=float)
    nz = d[d != 0]
    m = len(nz)
    if m == 0:
        return 1.0, 0
    obs = abs(nz.mean())
    signs = np.array(list(itertools.product([-1, 1], repeat=m)))
    means = np.abs((signs * nz).mean(axis=1))
    return float((means >= obs - 1e-12).mean()), m


def boot(diffs, B, rng):
    """Percentile CI plus an exact sign test for a paired per-dataset difference."""
    d = np.asarray(diffs, dtype=float)
    if len(d) == 0:
        return None
    idx = rng.randint(0, len(d), size=(B, len(d)))
    means = d[idx].mean(axis=1)
    p, m = sign_p(d)
    return {"mean": float(d.mean()),
            "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)),
            "n": len(d), "n_effective_pairs": m,
            "sign_p": p,
            "min_attainable_p": float(2.0 ** (1 - m)) if m else 1.0,
            "significant": bool(p < 0.05),
            "excludes_zero": bool(np.percentile(means, 2.5) > 0
                                  or np.percentile(means, 97.5) < 0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--out", default="results/confirmatory/u1_bootstrap_ci.json")
    args = ap.parse_args()
    rng = np.random.RandomState(20260814)

    cm, st = load("u1_curve_multiseed.json"), load("u1_stress.json")["settings"]
    rb, cb = load("u1_robust_mnar.json"), load("u1_corB.json")["settings"]
    acq = load("u1_acquisition.json")["settings"]["uniform cost"]["datasets"]
    mc = load("u1_mc_baseline.json")["datasets"]
    out = {"_bootstrap": args.boot, "_unit": "dataset", "claims": {}}

    r08 = st["(b) radius floor rho>=0.8"]["datasets"]
    common = [d for d in cm["datasets"] if d in r08]
    out["claims"]["calibration cost at matched radius (pp coverage)"] = boot(
        [100 * (cm["datasets"][d]["curve"]["0.1"]["mean_cov"] - r08[d]["eval_cov"])
         for d in common], args.boot, rng)
    out["claims"]["calibration risk reduction at matched radius"] = boot(
        [cm["datasets"][d]["curve"]["0.1"]["mean_risk"] - r08[d]["eval_risk"]
         for d in common], args.boot, rng)

    a0 = st["A0 baseline (matched MCAR)"]["datasets"]
    out["claims"]["no floor vs rho>=0.8 (pp coverage)"] = boot(
        [100 * (a0[d]["eval_cov"] - r08[d]["eval_cov"]) for d in common],
        args.boot, rng)

    dd = rb["datasets"]
    ok = [n for n, v in dd.items() if v["mcar"].get("robust") and v["extreme"].get("robust")]
    out["claims"]["robust MCAR premium (pp)"] = boot(
        [100 * (dd[n]["mcar"]["naive"]["cov"] - dd[n]["mcar"]["robust"]["cov"])
         for n in ok], args.boot, rng)
    out["claims"]["robust vs oracle under MNAR (pp)"] = boot(
        [100 * (dd[n]["extreme"]["oracle"]["cov"] - dd[n]["extreme"]["robust"]["cov"])
         for n in ok], args.boot, rng)

    q1 = cb["Q1 matched MCAR (does grouping fix per-group risk?)"]["datasets"]
    out["claims"]["grouping coverage cost (pp)"] = boot(
        [100 * (v["marginal"]["cov"] - v["grouped"]["cov"]) for v in q1.values()],
        args.boot, rng)

    out["claims"]["greedy vs myopic-optimal (acquisitions)"] = boot(
        [v["expcert"] - v["greedy"] for v in acq.values()], args.boot, rng)
    out["claims"]["greedy vs information-driven (acquisitions)"] = boot(
        [v["variance"] - v["greedy"] for v in acq.values()], args.boot, rng)
    out["claims"]["greedy vs random (acquisitions)"] = boot(
        [v["random"] - v["greedy"] for v in acq.values()], args.boot, rng)
    out["claims"]["greedy vs exhaustive oracle (acquisitions)"] = boot(
        [v["greedy"] - v["oracle"] for v in acq.values()], args.boot, rng)

    out["claims"]["exact vs MC certificate (pp coverage)"] = boot(
        [100 * (v["exact_nam"]["cov"] - v["mc_nam"]["cov"]) for v in mc.values()],
        args.boot, rng)

    # the four-arm comparison that replaced the k-sweep as the central result
    w = load("u1_what_does_the_work.json")["datasets"]
    def arm(a, b, key="cov"):
        return [100 * (v["arms"][a][key] - v["arms"][b][key])
                for v in w.values() if a in v["arms"] and b in v["arms"]]
    out["claims"]["completion set vs no set (pp coverage)"] = boot(
        arm("quantile", "margin"), args.boot, rng)
    out["claims"]["our box vs conformal, same walk (pp)"] = boot(
        arm("quantile", "conformal"), args.boot, rng)
    out["claims"]["exact bound vs MC agreement (pp)"] = boot(
        arm("quantile", "mc"), args.boot, rng)

    ks = load("u1_k_sweep.json")["by_k"]
    for k in ks:
        dsk = ks[k]["datasets"]
        out["claims"][f"ours vs conformal at k={k} (pp coverage)"] = boot(
            [100 * (v["ours_cov"] - v["conformal_cov"]) for v in dsk.values()],
            args.boot, rng)

    # Benjamini-Hochberg across every comparison, which the plan promised
    live = [(k, v) for k, v in out["claims"].items() if v]
    order = sorted(live, key=lambda kv: kv[1]["sign_p"])
    M = len(order)
    passed = set()
    for i, (k, v) in enumerate(order, 1):
        if v["sign_p"] <= 0.05 * i / M:
            passed = {kk for kk, _ in order[:i]}
    for k, v in live:
        v["bh_significant"] = k in passed

    print(f"paired over datasets: bootstrap CI, exact sign test, BH across {M}\n")
    print(f"{'claim':46s} {'mean':>8s} {'95% CI':>18s} {'pairs':>6s} "
          f"{'sign p':>7s} {'BH':>4s}")
    print("-" * 96)
    for kk, v in out["claims"].items():
        if v is None:
            continue
        print(f"{kk[:46]:46s} {v['mean']:8.3f} [{v['lo']:7.3f},{v['hi']:7.3f}] "
              f"{v['n_effective_pairs']:6d} {v['sign_p']:7.3f} "
              f"{'yes' if v['bh_significant'] else 'no':>4s}")
    n_excl = sum(v["excludes_zero"] for _, v in live)
    n_sig = sum(v["significant"] for _, v in live)
    n_bh = sum(v["bh_significant"] for _, v in live)
    print("-" * 96)
    print(f"  exclude zero (bootstrap): {n_excl}/{M}   "
          f"sign test p<.05: {n_sig}/{M}   after BH: {n_bh}/{M}")
    underpowered = [k for k, v in live if v["min_attainable_p"] > 0.05]
    if underpowered:
        print(f"  cannot reach 5% at any effect size ({len(underpowered)}): "
              + ", ".join(k[:34] for k in underpowered))
    out["_summary"] = {"n_claims": M, "n_excludes_zero": n_excl,
                       "n_sign_significant": n_sig, "n_bh_significant": n_bh,
                       "underpowered_by_design": underpowered,
                       "not_significant": [k for k, v in live if not v["significant"]]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
