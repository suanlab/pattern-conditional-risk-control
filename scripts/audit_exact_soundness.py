"""Numerical soundness audit of the exact 1D verifier (TOP_PLAN W2 kill gate).

Cross-checks `src.verifier_exact.exact_feature_bounds` (float64 region tracing)
against an *independent* certified oracle over >=10,000 (network, interval)
cases. The oracle is a branch-and-bound global optimizer using vectorized
float64 interval arithmetic implemented here from the raw weights -- it shares
no code with either `src.verifier` (torch IBP) or `src.verifier_exact`
(breakpoint tracing), so an algorithmic or floating-point bug in either would
show up as a disagreement.

Oracle contract: for each case it returns enclosures [Lmin, Umin] and
[Lmax, Umax] with width <= tol such that the true (real-arithmetic, float64
weights) min/max lie inside. Checks per case:

  soundness   : exact_min <= Umin + atol   and  exact_max >= Lmax - atol
                (a violation means the exact verifier could certify a sample
                 whose true output range crosses the threshold -> UNSOUND)
  completeness: exact_min >= Lmin - atol   and  exact_max <= Umax + atol
                (a violation means over-conservatism only, never unsoundness)

Case mix: all shape functions of the 9 canonical trained IdentifiableNAM
checkpoints (random subintervals of [-5, 5] standardized space) plus random
FeatureNetworks across widths and weight scales.

Usage:
    python3 -u scripts/audit_exact_soundness.py --out results/soundness_audit_exact.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.nam import FeatureNetwork  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402

CANONICAL = [
    "breast_cancer", "credit", "adult", "heart_disease", "diabetes",
    "spambase", "phoneme", "ilpd", "cylinder_bands",
]


def _weights(net: FeatureNetwork) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract (W, b) float64 pairs for the Linear layers, in order."""
    out = []
    for layer in net.net:
        if isinstance(layer, torch.nn.Linear):
            W = layer.weight.detach().cpu().numpy().astype(np.float64)
            b = (layer.bias.detach().cpu().numpy().astype(np.float64)
                 if layer.bias is not None else np.zeros(W.shape[0]))
            out.append((W, b))
    return out


def _forward_np(ws: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray) -> np.ndarray:
    """float64 numpy forward pass on scalar inputs x of shape (N,)."""
    a = x[:, None]
    for i, (W, b) in enumerate(ws):
        a = a @ W.T + b
        if i < len(ws) - 1:
            a = np.maximum(a, 0.0)
    return a[:, 0]


def _interval_forward(ws, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized interval propagation for N scalar input intervals."""
    a_lo, a_hi = lo[:, None], hi[:, None]
    for i, (W, b) in enumerate(ws):
        mid = 0.5 * (a_lo + a_hi)
        rad = 0.5 * (a_hi - a_lo)
        n_mid = mid @ W.T + b
        n_rad = rad @ np.abs(W).T
        a_lo, a_hi = n_mid - n_rad, n_mid + n_rad
        if i < len(ws) - 1:
            a_lo = np.maximum(a_lo, 0.0)
            a_hi = np.maximum(a_hi, 0.0)
    return a_lo[:, 0], a_hi[:, 0]


def bb_enclosures(ws, lb: float, ub: float, tol: float = 1e-8,
                  max_rounds: int = 200) -> dict:
    """Branch-and-bound enclosures for min and max of the PWL net on [lb, ub].

    Returns dict with Lmin<=true_min<=Umin and Lmax<=true_max<=Umax,
    plus achieved enclosure widths (may exceed tol if max_rounds hit).
    """
    res = {}
    for side in ("min", "max"):
        lo = np.array([lb]); hi = np.array([ub])
        incumbent = np.inf  # upper bound on the true min (of g)
        best_floor = -np.inf
        for _ in range(max_rounds):
            ib_lo, ib_hi = _interval_forward(ws, lo, hi)
            g_lb = ib_lo if side == "min" else -ib_hi  # lower bounds of g=f or g=-f
            mids = 0.5 * (lo + hi)
            pts = np.concatenate([lo, mids, hi])
            vals = _forward_np(ws, pts)
            g_vals = vals if side == "min" else -vals
            incumbent = min(incumbent, float(g_vals.min()))
            floor = float(g_lb.min())
            if incumbent - floor <= tol:
                best_floor = floor
                break
            keep = g_lb < incumbent  # intervals that may still beat incumbent
            if not np.any(keep):
                best_floor = incumbent  # everything pruned: enclosure collapses
                break
            lo, hi = lo[keep], hi[keep]
            m = 0.5 * (lo + hi)
            lo = np.concatenate([lo, m])
            hi = np.concatenate([m, hi])
            best_floor = floor
        # Intervals pruned with g_lb >= incumbent (including g_lb == incumbent, where the
        # interval holding the minimiser is tight and dropped by the strict test above)
        # cannot hold a value below the incumbent, so the true minimum of g is at least
        # min(floor over the kept intervals, incumbent). Reporting the kept floor alone
        # gave Lmin > Umin -- an impossible enclosure -- on two cases of the first audit.
        best_floor = min(best_floor, incumbent)
        if side == "min":
            res["Lmin"], res["Umin"] = best_floor, incumbent
        else:  # g = -f: true_max in [-incumbent... ] -> flip
            res["Lmax"], res["Umax"] = -incumbent, -best_floor
    res["wmin"] = res["Umin"] - res["Lmin"]
    res["wmax"] = res["Umax"] - res["Lmax"]
    return res


def build_cases(rng: np.random.RandomState, n_random_nets: int,
                intervals_per: int) -> list[tuple[str, FeatureNetwork, float, float]]:
    cases: list[tuple[str, FeatureNetwork, float, float]] = []
    # (a) trained canonical shape functions
    for name in CANONICAL:
        ckpt = Path(f"models/identifiable_nam_{name}.pt")
        if not ckpt.exists():
            continue
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        d = sd["running_means"].shape[0] if "running_means" in sd else 0
        model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
        model.load_state_dict(sd)
        model.eval()
        for j in range(d):
            net = model.get_feature_network(j)
            for _ in range(intervals_per):
                a, b = sorted(rng.uniform(-5.0, 5.0, size=2).tolist())
                cases.append((f"{name}:f{j}", net, a, b))
    # (b) random nets across widths and weight scales
    sizes = [(16, 16, 8), (32, 32, 16), (64, 64, 32)]
    scales = [0.5, 1.0, 2.0]
    for k in range(n_random_nets):
        torch.manual_seed(10_000 + k)
        net = FeatureNetwork(hidden_sizes=sizes[k % len(sizes)])
        s = scales[(k // len(sizes)) % len(scales)]
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * s)
        for _ in range(intervals_per):
            a, b = sorted(rng.uniform(-4.0, 4.0, size=2).tolist())
            cases.append((f"rand{k}", net, a, b))
    return cases


def _audit_case(packed):
    """Worker: one (tag, net, a, b) case -> deviation record."""
    tag, net, a, b, tol = packed
    torch.set_num_threads(1)
    ws = _weights(net)
    import src.verifier_exact as _ve
    _called = {"fallback": False}
    _orig = _ve._lipschitz_grid_fallback
    def _spy(*a_, **k_):
        _called["fallback"] = True
        return _orig(*a_, **k_)
    _ve._lipschitz_grid_fallback = _spy
    elo, ehi = exact_feature_bounds(net, a, b)
    _ve._lipschitz_grid_fallback = _orig
    enc = bb_enclosures(ws, a, b, tol=tol)
    return {
        "tag": tag, "interval": [a, b], "exact": [elo, ehi],
        "oracle": {k: enc[k] for k in ("Lmin", "Umin", "Lmax", "Umax")},
        "ds_min": elo - enc["Umin"],          # >0 => potential unsoundness
        "ds_max": enc["Lmax"] - ehi,
        "dc_min": enc["Lmin"] - elo,          # >0 => over-conservative / inexact
        "dc_max": ehi - enc["Umax"],
        "width": max(enc["wmin"], enc["wmax"]),
        "fallback": _called["fallback"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random-nets", type=int, default=640)
    ap.add_argument("--intervals-per", type=int, default=12)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 4))
    ap.add_argument("--out", default="results/soundness_audit_exact_v3.json")
    args = ap.parse_args()

    rng = np.random.RandomState(0)
    cases = build_cases(rng, args.n_random_nets, args.intervals_per)
    print(f"total cases: {len(cases)}  workers: {args.workers}")

    t0 = time.time()
    worst = {"sound_min": 0.0, "sound_max": 0.0, "comp_min": 0.0, "comp_max": 0.0,
             "oracle_width": 0.0}
    viol = {lvl: 0 for lvl in (1e-4, 1e-6, 1e-8)}
    unconverged = 0
    worst_case = None
    worst_comp_case, worst_comp = None, -1.0
    n_fallback, comp_over_1e6 = 0, []
    packed = [(tag, net, a, b, args.tol) for tag, net, a, b in cases]
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(_audit_case, packed, chunksize=8)):
            if rec["width"] > 10 * args.tol:
                unconverged += 1
            prev = worst["sound_min"] + worst["sound_max"]
            worst["sound_min"] = max(worst["sound_min"], rec["ds_min"])
            worst["sound_max"] = max(worst["sound_max"], rec["ds_max"])
            worst["comp_min"] = max(worst["comp_min"], rec["dc_min"])
            worst["comp_max"] = max(worst["comp_max"], rec["dc_max"])
            worst["oracle_width"] = max(worst["oracle_width"], rec["width"])
            if worst["sound_min"] + worst["sound_max"] > prev:
                worst_case = {k: rec[k] for k in ("tag", "interval", "exact", "oracle")}
            n_fallback += int(rec["fallback"])
            dc = max(rec["dc_min"], rec["dc_max"])
            if dc > 1e-6:
                comp_over_1e6.append({k: rec[k] for k in ("tag", "interval", "exact", "oracle", "fallback")})
            if dc > worst_comp:
                worst_comp = dc
                worst_comp_case = {k: rec[k] for k in ("tag", "interval", "exact", "oracle", "fallback")}
            for lvl in viol:
                if rec["ds_min"] > lvl or rec["ds_max"] > lvl:
                    viol[lvl] += 1
            if (i + 1) % 1000 == 0:
                print(f"  {i+1}/{len(cases)}  worst_sound={max(worst['sound_min'], worst['sound_max']):.3e}"
                      f"  worst_comp={max(worst['comp_min'], worst['comp_max']):.3e}"
                      f"  ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "n_cases": len(cases),
        "oracle": "independent numpy float64 interval-arithmetic branch-and-bound",
        "oracle_tol": args.tol,
        "unconverged_enclosures": unconverged,
        "max_soundness_deviation": max(worst["sound_min"], worst["sound_max"]),
        "max_completeness_deviation": max(worst["comp_min"], worst["comp_max"]),
        "max_oracle_enclosure_width": worst["oracle_width"],
        "soundness_violations": {f"tol_{lvl:g}": v for lvl, v in viol.items()},
        "worst_soundness_case": worst_case,
        "n_fallback": n_fallback,
        "worst_completeness_case": worst_comp_case,
        "completeness_cases_over_1e-6": comp_over_1e6,
        "runtime_sec": time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "worst_soundness_case"}, indent=2))
    print(f"saved -> {args.out}")

    ok = out["max_soundness_deviation"] <= 1e-6
    print("W2 GATE:", "PASS (no soundness deviation > 1e-6)" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    main()
