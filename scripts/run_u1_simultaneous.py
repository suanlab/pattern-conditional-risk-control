"""Simultaneous pattern-conditional calibration: Bonferroni vs the union gatekeeper.

Exploratory; added in a later revision (App. "Simultaneity"). Same resampling design as
scripts/run_u1_pattern_validity.py: the held-out pool is the population, so pattern
risks are known exactly; calibration sets of half the pool are drawn i.i.d. (with
replacement), with the same RNG seeds; the same 20 sampled k-subsets (fewer on phoneme)
and the same grid; delta = 0.05.

Procedures, all at overall confidence 1 - delta:
  pc       per-pattern walk at delta (not simultaneous; reference)
  bonf     per-pattern walk at delta/P over the P listed patterns
  gate     union gatekeeper over the listed patterns S: one walk on max_{m in S} l(x, m)
           at delta1, then each pattern continues from that box at (delta - delta1)/P
  gateall  the same with stage 1 over ALL C(d, k) patterns of size k (Lemma: the union
           loss is a sort of the per-feature slacks); unlisted patterns are certified at
           the stage-1 box, so the guarantee covers every pattern of size k
  bonfall  per-pattern walk at delta/C(d, k) (the like-for-like guarantee for gateall)
The split delta1/delta is chosen from {0, 1/4, 1/2, 3/4, 1} (gateall: > 0) by rerunning the
procedure on 100 resamples of size n_cal from the TRAINING records (independent of the
calibration data; the loss needs no labels), maximising the mean certified fraction.

Reported per cell: the mean certified fraction over the listed patterns (a pattern that
abstains everywhere counts 0) and the any-pattern violation rate (some listed pattern's true
risk at its selection exceeds alpha). For gateall, where C(d, k) <= 20000, the violation is
also checked over every pattern of size k by enumeration. --check-lemma compares the closed
form with brute-force enumeration on every record and grid point.

Usage: python3 -u scripts/run_u1_simultaneous.py [--draws 1000] [--check-lemma]
Output: results/confirmatory/u1_simultaneous.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import n_missing  # noqa: E402

_spec = importlib.util.spec_from_file_location("pat", Path(__file__).parent / "run_u1_pattern.py")
pat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pat)
dec = pat.dec

DELTA = 0.05
RATES = [0.30, 0.50]
ALPHAS = [0.10, 0.05]
N_PAT = 20
FRACS = [0.5, 0.25, 0.75, 0.0, 1.0]      # candidate delta1/delta; order breaks ties
ENUM_LIMIT = 20000
TUNE_SUB = 8000
B_TUNE = 100


def train_contribs(name, P):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    model = IdentifiableNAM(num_features=P["d"], hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(f"{dec.CKPT_DIR}/identifiable_nam_{name}.pt",
                                     map_location="cpu", weights_only=False))
    model.eval()
    Xtr = info.X_train.float().numpy()
    with torch.no_grad():
        c = np.stack([model.feature_contribution(torch.as_tensor(Xtr[:, j]), j).numpy()
                      for j in range(P["d"])], 1)
    if len(c) > TUNE_SUB:
        c = c[np.random.RandomState(99).choice(len(c), TUNE_SUB, replace=False)]
    return c


def pattern_losses(F, ref, c, qb_t, S):
    """(n, P) loss of every record under every pattern (rows of the 0/1 matrix S), and certified."""
    lo = F[:, None] - (c - qb_t[None, :, 0]) @ S.T
    hi = F[:, None] - (c - qb_t[None, :, 1]) @ S.T
    one, zero = lo > 0, hi < 0
    return (one | zero) & (one.astype(int) != ref[:, None]), one | zero


def union_loss_all(F, ref, c, qb_t, k):
    """1{some pattern of size k gives a wrong certificate}: with slacks a_j = f_j(x_j) - min f_j
    and b_j = max f_j - f_j(x_j), certified 1 is possible iff F > sum of the k smallest a_j, and
    certified 0 iff F + sum of the k smallest b_j < 0."""
    a = np.sort(c - qb_t[None, :, 0], axis=1)[:, :k].sum(1)
    b = np.sort(qb_t[None, :, 1] - c, axis=1)[:, :k].sum(1)
    return ((ref == 0) & (F - a > 0)) | ((ref == 1) & (F + b < 0))


def max_risk_all(F, ref, c, qb_t, d, k):
    """Largest pool risk over every pattern of size k (None if C(d, k) > ENUM_LIMIT)."""
    if comb(d, k) > ENUM_LIMIT:
        return None
    cmb = list(combinations(range(d), k))
    best = 0.0
    for s in range(0, len(cmb), 2000):
        S = np.zeros((len(cmb[s:s + 2000]), d))
        for r, m in enumerate(cmb[s:s + 2000]):
            S[r, list(m)] = 1.0
        best = max(best, float(pattern_losses(F, ref, c, qb_t, S)[0].mean(0).max()))
    return best


def check_lemma(F, ref, c, qb, d, k):
    """Mismatches between the closed form and brute force over all C(d, k) patterns."""
    cmb = list(combinations(range(d), k))
    S = np.zeros((len(cmb), d))
    for r, m in enumerate(cmb):
        S[r, list(m)] = 1.0
    bad = 0
    for t in pat.TAUS:
        brute = pattern_losses(F, ref, c, qb[t], S)[0].any(1)
        bad += int((brute != union_loss_all(F, ref, c, qb[t], k)).sum())
    return bad


def walk(E, ub, alpha, start=None):
    """E: (B, G, P) error counts -> (B, P) last index of the passing prefix (-1: none).
    start (B,): indices <= start count as already passed (continuation from stage 1)."""
    ok = ub[E] <= alpha
    if start is not None:
        ok |= np.arange(E.shape[1])[None, :, None] <= start[:, None, None]
    fail = ~ok
    return np.where(fail.any(1), fail.argmax(1), E.shape[1]) - 1


def gatekeep(E, EU, n_cal, frac, alpha):
    """E: (B, G, P) per-pattern counts, EU: (B, G) union counts -> (B, P) selections, and the
    stage-1 selection (B,)."""
    B, G, P = E.shape
    s0 = (walk(EU[:, :, None], pat.cp_upper_table(n_cal, frac * DELTA), alpha)[:, 0]
          if frac > 0 else np.full(B, -1))
    if frac == 1.0:
        return np.repeat(s0[:, None], P, 1), s0
    return walk(E, pat.cp_upper_table(n_cal, (1 - frac) * DELTA / P), alpha, s0), s0


def certified(sel, Cp):
    P = sel.shape[1]
    return np.where(sel >= 0, Cp[np.maximum(sel, 0), np.arange(P)[None, :]], 0.0).mean(1)


def resample_counts(rng, n, n_cal, B, W, U):
    Z = np.stack([np.bincount(rng.choice(n, n_cal, replace=True), minlength=n) for _ in range(B)]).astype(np.float32)
    E = np.rint(np.einsum("bn,gnp->bgp", Z, W, optimize=True)).astype(int)
    return E, {nm: np.rint(Z @ u.T).astype(int) for nm, u in U.items()}


def losses(P, c, S, k):
    F = P["bias"] + c.sum(1)
    ref = (F > 0).astype(int)
    G = len(pat.TAUS)
    W = np.zeros((G, len(c), len(S)), dtype=np.float32)
    Cp = np.zeros((G, len(S)))
    UA = np.zeros((G, len(c)), dtype=np.float32)
    for gi, t in enumerate(pat.TAUS):
        w, cert = pattern_losses(F, ref, c, P["qb"][t], S)
        W[gi], Cp[gi] = w, cert.mean(0)
        UA[gi] = union_loss_all(F, ref, c, P["qb"][t], k)
    return W, Cp, {"S": W.max(2), "all": UA}


def tune(P, c_tr, S, k, alpha, n_cal):
    W, Cp, U = losses(P, c_tr, S, k)
    E, EU = resample_counts(np.random.RandomState(4242 + k), len(c_tr), n_cal, B_TUNE, W, U)
    out = {}
    for nm in ("S", "all"):
        sc = {f: float(certified(gatekeep(E, EU[nm], n_cal, f, alpha)[0], Cp).mean())
              for f in FRACS if not (nm == "all" and f == 0.0)}
        out[nm] = max(sc, key=lambda f: (sc[f], -FRACS.index(f)))
    return out


def run(P, c_tr, k, alpha, draws, rng):
    d, n = P["d"], len(P["c_te"])
    n_cal = n // 2
    if pat.cp_upper_table(n_cal, DELTA)[0] > alpha:
        return None
    S = pat.sample_patterns(np.random.RandomState(700_000 + k), d, k)[:N_PAT]
    nP, nall = len(S), comb(d, k)
    W, Cp, U = losses(P, P["c_te"], S, k)
    R = W.mean(1)                                          # (G, P) true pool risk
    F = P["bias"] + P["c_te"].sum(1)
    maxall = [max_risk_all(F, P["ref"], P["c_te"], P["qb"][t], d, k) for t in pat.TAUS]
    E, EU = resample_counts(rng, n, n_cal, draws, W, U)
    fr = tune(P, c_tr, S, k, alpha, n_cal)

    def viol(sel):
        return (sel >= 0) & (R[np.maximum(sel, 0), np.arange(nP)[None, :]] > alpha)

    sels = {"pc": walk(E, pat.cp_upper_table(n_cal, DELTA), alpha),
            "bonf": walk(E, pat.cp_upper_table(n_cal, DELTA / nP), alpha),
            "bonfall": walk(E, pat.cp_upper_table(n_cal, DELTA / nall), alpha)}
    sels["gate"], _ = gatekeep(E, EU["S"], n_cal, fr["S"], alpha)
    sels["gateall"], s0 = gatekeep(E, EU["all"], n_cal, fr["all"], alpha)
    out = {"n_pool": n, "n_cal": n_cal, "P": nP, "C(d,k)": nall, "draws": draws,
           "frac_gate": fr["S"], "frac_gateall": fr["all"]}
    for nm, sel in sels.items():
        out[nm] = {"cert": float(certified(sel, Cp).mean()), "any_viol": float(viol(sel).any(1).mean())}
    if maxall[0] is not None:                              # every pattern of size k, enumerated
        unl = np.array([s >= 0 and maxall[s] > alpha for s in s0])
        out["gateall"]["any_viol_all_patterns"] = float((viol(sels["gateall"]).any(1) | unl).mean())
    out["gateall"]["union_viol"] = float(np.mean([s >= 0 and U["all"][s].mean() > alpha for s in s0]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--datasets", nargs="+", default=pat.PROTO["datasets"])
    ap.add_argument("--check-lemma", action="store_true")
    ap.add_argument("--out", default="results/confirmatory/u1_simultaneous.json")
    args = ap.parse_args()
    res = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {
        "_note": "exploratory; held-out pool as population; see script docstring",
        "delta": DELTA, "datasets": {}, "lemma_check": {}}
    for name in args.datasets:
        P = dec.prep(name)
        if args.check_lemma:
            F = P["bias"] + P["c_te"].sum(1)
            for k in range(1, 5):
                if comb(P["d"], k) <= ENUM_LIMIT:
                    bad = check_lemma(F, P["ref"], P["c_te"], P["qb"], P["d"], k)
                    res["lemma_check"][f"{name}_k{k}"] = {"records": len(F), "grid": len(pat.TAUS), "mismatches": bad}
                    print(f"lemma {name} k={k}: {bad} mismatches over {len(F)} records x {len(pat.TAUS)} grid points", flush=True)
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
            continue
        c_tr = train_contribs(name, P)
        seen = set()
        for rate in RATES:
            k = n_missing(P["d"], rate)
            for alpha in ALPHAS:
                key = f"k{k}_a{alpha:.2f}"
                if (k, alpha) in seen or key in res["datasets"].get(name, {}):
                    continue
                seen.add((k, alpha))
                r = run(P, c_tr, k, alpha, args.draws, np.random.RandomState(12345 + 100 * k + int(1000 * alpha)))
                if r is None:
                    continue
                res["datasets"].setdefault(name, {})[key] = r
                Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name:15s} {key} n_cal={r['n_cal']:5d} "
                      + " ".join(f"{m}={100 * r[m]['cert']:5.1f}({100 * r[m]['any_viol']:4.1f})"
                                 for m in ("pc", "bonf", "gate", "gateall", "bonfall"))
                      + f" frac={r['frac_gate']}/{r['frac_gateall']} allpat={r['gateall'].get('any_viol_all_patterns')}",
                      flush=True)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
