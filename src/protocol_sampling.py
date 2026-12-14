"""Single source of truth for the calibration split and the missingness masks.

`results/protocol_v2.json` pre-registers
`masks_shared_across_all_methods_and_configurations: true`, and the paper's
appendix repeats it. Neither was true. Two RNG consumption orders had grown up
side by side:

    scripts A (pilot, curve, acquisition, loop, model seeds)
        rng = RandomState(seed); perm = rng.permutation(n)
        masks = {i: rng.choice(...) for i in range(n)}          # index order

    scripts B (stress, robust, corB)
        rng = RandomState(seed); perm = rng.permutation(n)
        cal_masks = {i: rng.choice(...) for i in perm[:n//2]}   # permuted order
        ev_masks  = {i: rng.choice(...) for i in perm[n//2:]}

Both start from the same seed, so the *splits* agree, but the mask streams
diverge immediately and end up agreeing only at the chance rate (credit: 2/200
against a 10% chance rate). Every cross-script comparison in the paper was
therefore unpaired, including the headline "at the same radius, calibrating cuts
the worst-case risk fourfold": the two sides came from different mask streams.

The fix is to make both objects a pure function of (seed, dataset shape) and
nothing else -- in particular, independent of how many random draws the caller
has already made, and of which half an index lands in.

Rules this module enforces:
  * the split RNG and the mask RNG are separate streams, so consuming one never
    shifts the other;
  * masks are always built for all n indices in index order, then selected from,
    so an index keeps its mask whichever half it falls in and whichever script
    asks;
  * the MCAR and MNAR tables are independent of each other, so a shift
    experiment that calibrates under one and evaluates under the other still
    holds the *other* mechanism's masks fixed across arms;
  * the MNAR reference is a training-data statistic, never a calibration one
    (Theorem U1's independence assumption).

Usage:
    from src.protocol_sampling import make_split, mask_table
    cal_idx, ev_idx = make_split(n, seed)
    masks = mask_table(X_test_np, d, k, seed, "mcar", ref_median)
"""
from __future__ import annotations

import numpy as np

# Offset keeping the mask stream disjoint from the split stream. Arbitrary but
# fixed: changing it reshuffles every mask in every experiment.
_MASK_STREAM_OFFSET = 1_000_003


def make_split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Calibration / evaluation halves of a seeded permutation of range(n).

    Depends only on (n, seed). The first half calibrates, the second evaluates
    and is never used for selection.
    """
    perm = np.random.RandomState(seed).permutation(n)
    return perm[: n // 2], perm[n // 2:]


def mask_table(X_np: np.ndarray, d: int, k: int, seed: int, mode: str,
               ref_median: np.ndarray | None = None) -> dict[int, np.ndarray]:
    """Missing-feature set for every row of X_np, as a pure function of inputs.

    mode "mcar"    : k features uniformly at random, from a dedicated stream.
    mode "extreme" : self-masking MNAR -- the k features whose value is farthest
                     from `ref_median`, which must be a TRAINING-data statistic.
    """
    n = len(X_np)
    if mode == "extreme":
        if ref_median is None:
            raise ValueError("self-masking MNAR needs a training-data reference median")
        return {i: np.argsort(np.abs(X_np[i] - ref_median))[-k:] for i in range(n)}
    if mode != "mcar":
        raise ValueError(f"unknown mask mode {mode!r}")
    rng = np.random.RandomState(_MASK_STREAM_OFFSET + seed)
    return {i: rng.choice(d, size=k, replace=False) for i in range(n)}


def masks_by_mode(X_np: np.ndarray, d: int, k: int, seed: int,
                  cal_idx: np.ndarray, ev_idx: np.ndarray,
                  cal_mode: str, eval_mode: str,
                  ref_median: np.ndarray | None = None) -> dict[int, np.ndarray]:
    """One mask per index, drawn under cal_mode on the calibration half and
    eval_mode on the evaluation half.

    Both tables are built in full first, so switching one half's mechanism does
    not perturb the other half's masks -- which is what makes the matched-MCAR,
    matched-MNAR and shifted arms comparable to each other.
    """
    tables = {m: mask_table(X_np, d, k, seed, m, ref_median)
              for m in {cal_mode, eval_mode}}
    out = {}
    for i in cal_idx:
        out[int(i)] = tables[cal_mode][int(i)]
    for i in ev_idx:
        out[int(i)] = tables[eval_mode][int(i)]
    return out


def n_missing(d: int, rate: float) -> int:
    """Pre-registered rule: k = max(1, floor(rate * d))."""
    return max(1, int(d * rate))
