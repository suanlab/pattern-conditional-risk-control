"""Exact (sound and complete) bound verification for univariate ReLU networks.

Each NAM shape function f_i is a scalar-input MLP with ReLU activations, hence a
continuous piecewise-linear (PWL) function of a single scalar x. On any interval
[lb, ub] its exact min and max can be computed in closed form by:

  1. tracing the finitely many linear regions of f_i restricted to [lb, ub], and
  2. evaluating the affine output on each region (an affine function attains its
     extrema at the region endpoints).

This is exact -- not a grid approximation and not an IBP over-approximation --
because between consecutive breakpoints (ReLU sign changes) the function is affine.
Numerical contract: breakpoints are computed and the network is evaluated at them in
float64; the returned extrema are the float64 values of the network at the traced
breakpoints and endpoints. They are exact in real arithmetic up to the rounding of
those breakpoints and evaluations, not a formally verified floating-point enclosure.
A dense-grid diagnostic approaches this bound
as the grid density grows but can miss a narrow spike between grid points; exact
region tracing has no such gap.

Complexity: for a width-w depth-L network with a 1D input the number of linear
regions is finite and, empirically for the (64,64,32) shape functions here, in the
low hundreds. Each ReLU layer splits each incoming region at the points where its
units cross zero. We cap the region count and fall back to a Lipschitz-corrected
dense grid (still sound) if the cap is exceeded, recording the fallback.

Public API mirrors src.verifier.compute_feature_bounds_batch so this can be a
drop-in replacement in the missing-aware certification path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.nam import FeatureNetwork


# A linear region: on x in [x_lo, x_hi] the current layer activation vector is
# a(x) = w * x + c, with w, c float64 arrays of shape (width,).
@dataclass
class _Region:
    x_lo: float
    x_hi: float
    w: np.ndarray
    c: np.ndarray


def _extract_layers(feature_net: FeatureNetwork) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Return an ordered list; Linear -> (W, b) float64, ReLU -> None."""
    ordered: list[tuple[np.ndarray, np.ndarray] | None] = []
    for layer in feature_net.net:
        if isinstance(layer, nn.Linear):
            W = layer.weight.detach().cpu().numpy().astype(np.float64)
            if layer.bias is not None:
                b = layer.bias.detach().cpu().numpy().astype(np.float64)
            else:
                b = np.zeros(W.shape[0], dtype=np.float64)
            ordered.append((W, b))
        elif isinstance(layer, nn.ReLU):
            ordered.append(None)
        else:  # pragma: no cover - architecture is fixed
            raise TypeError(f"Unsupported layer type in FeatureNetwork: {type(layer)}")
    return ordered


def exact_feature_bounds(
    feature_net: FeatureNetwork,
    lb: float,
    ub: float,
    max_regions: int = 200_000,
) -> tuple[float, float]:
    """Exact min and max of a univariate ReLU network on [lb, ub].

    Args:
        feature_net: scalar-input ReLU MLP (one NAM shape function).
        lb, ub: interval endpoints (lb <= ub).
        max_regions: safety cap on linear-region count; if exceeded we fall back
            to a Lipschitz-corrected dense grid (still a *sound* bound).

    Returns:
        (f_min, f_max): exact bounds when region tracing completes; sound bounds
        under the (rare) fallback.
    """
    if ub < lb:
        lb, ub = ub, lb
    if ub == lb:
        val = float(feature_net(torch.tensor([[lb]], dtype=torch.float32)).item())
        return val, val

    layers = _extract_layers(feature_net)

    # Input activation a(x) = x  ->  w=[1], c=[0] over the whole interval.
    regions: list[_Region] = [
        _Region(lb, ub, np.array([1.0], dtype=np.float64), np.array([0.0], dtype=np.float64))
    ]

    for layer in layers:
        if layer is not None:  # Linear: affine map, no new breakpoints
            W, b = layer
            for r in regions:
                r.w = W @ r.w
                r.c = W @ r.c + b
            continue

        # ReLU: split each region at unit sign-changes, then apply max(0, .)
        new_regions: list[_Region] = []
        for r in regions:
            w, c = r.w, r.c
            # breakpoints x* where w[u]*x + c[u] == 0, inside (x_lo, x_hi)
            nz = np.abs(w) > 0.0
            bps: list[float] = []
            if np.any(nz):
                xs = -c[nz] / w[nz]
                for xb in xs:
                    if r.x_lo < xb < r.x_hi:
                        bps.append(float(xb))
            cuts = [r.x_lo] + sorted(bps) + [r.x_hi]
            # Remove only exact duplicates. An absolute tolerance here used to merge
            # distinct kinks closer than 1e-15 into one region with a single
            # activation pattern, which can yield a false bound (regression test:
            # tests/test_verifier_exact.py::test_close_kinks_are_not_merged).
            uniq: list[float] = []
            for v in cuts:
                if not uniq or v > uniq[-1]:
                    uniq.append(v)
            if len(uniq) == 1:
                uniq = [r.x_lo, r.x_hi]
            for a, bnd in zip(uniq[:-1], uniq[1:]):
                mid = 0.5 * (a + bnd)
                preact_mid = w * mid + c
                active = preact_mid > 0.0
                nw = np.where(active, w, 0.0)
                ncc = np.where(active, c, 0.0)
                new_regions.append(_Region(a, bnd, nw, ncc))
            if len(new_regions) > max_regions:
                return _lipschitz_grid_fallback(feature_net, lb, ub)
        regions = new_regions

    # The function is affine on each region, so its extrema over [lb, ub] are attained
    # at region endpoints (the input breakpoints). Evaluate the network itself there,
    # in float64, instead of trusting each region's traced affine form: a region whose
    # activation pattern was mis-assigned by rounding then cannot report a wrong value.
    xs = np.unique(np.array([x for r in regions for x in (r.x_lo, r.x_hi)], dtype=np.float64))
    ys = _forward64(layers, xs)
    return float(ys.min()), float(ys.max())


def _forward64(layers: list[tuple[np.ndarray, np.ndarray] | None], xs: np.ndarray) -> np.ndarray:
    """Evaluate the scalar network at points xs in float64."""
    a = xs[None, :]                                   # (1, n)
    for layer in layers:
        if layer is None:
            a = np.maximum(a, 0.0)
        else:
            W, b = layer
            a = W @ a + b[:, None]
    return a[0]


def _lipschitz_grid_fallback(
    feature_net: FeatureNetwork, lb: float, ub: float, n_grid: int = 20_001
) -> tuple[float, float]:
    """Sound fallback: dense grid min/max widened by the exact Lipschitz slack.

    The network is L-Lipschitz with L = prod of per-layer spectral-norm upper
    bounds (here the product of max abs row sums works as a cheap upper bound).
    Between grid points spaced h apart the function moves at most L*h/2, so
    widening the grid min/max by that amount yields a sound (conservative) bound.
    """
    device = next(feature_net.parameters()).device
    ts = torch.linspace(lb, ub, n_grid, device=device)
    with torch.no_grad():
        vals = feature_net(ts.unsqueeze(-1)).flatten().cpu().numpy()
    L = 1.0
    for layer in feature_net.net:
        if isinstance(layer, nn.Linear):
            W = layer.weight.detach().cpu().numpy()
            L *= float(np.max(np.sum(np.abs(W), axis=1)))
    h = (ub - lb) / (n_grid - 1)
    slack = 0.5 * L * h
    return float(vals.min() - slack), float(vals.max() + slack)


def compute_feature_bounds_exact_batch(
    feature_net: FeatureNetwork,
    lb: float,
    ub: float,
    device: torch.device | None = None,  # accepted for signature parity; unused
) -> tuple[float, float]:
    """Drop-in exact replacement for verifier.compute_feature_bounds_batch."""
    return exact_feature_bounds(feature_net, lb, ub)


def exact_region_endpoints(
    feature_net: FeatureNetwork, lb: float, ub: float, max_regions: int = 200_000
) -> list[float] | None:
    """Breakpoints of a univariate ReLU network on [lb, ub], endpoints included.

    `exact_feature_bounds` returns only (min, max), which is enough to bound one
    network but not to bound a *difference* of two: min(f - g) is generally
    strictly greater than min(f) - max(g), and using the latter for the multiclass
    argmax rule makes the certificate loose without making it unsound.

    Exposing the breakpoints lets a caller bound f - g exactly, since the
    difference is piecewise linear with breakpoints contained in the union of the
    two networks' own. Returns None if the region cap is exceeded, so the caller
    can fall back to the (sound, loose) independent bounds rather than silently
    losing exactness.
    """
    if ub < lb:
        lb, ub = ub, lb
    if ub == lb:
        return [lb]

    layers = _extract_layers(feature_net)
    regions: list[_Region] = [
        _Region(lb, ub, np.array([1.0], dtype=np.float64),
                np.array([0.0], dtype=np.float64))
    ]
    for layer in layers:
        if layer is not None:
            W, b = layer
            for r in regions:
                r.w = W @ r.w
                r.c = W @ r.c + b
            continue
        new_regions: list[_Region] = []
        for r in regions:
            w, c = r.w, r.c
            nz = np.abs(w) > 0.0
            bps: list[float] = []
            if np.any(nz):
                for xb in (-c[nz] / w[nz]):
                    if r.x_lo < xb < r.x_hi:
                        bps.append(float(xb))
            cuts = [r.x_lo] + sorted(bps) + [r.x_hi]
            uniq: list[float] = []
            for v in cuts:
                if not uniq or v > uniq[-1] + 1e-15:
                    uniq.append(v)
            if len(uniq) == 1:
                uniq = [r.x_lo, r.x_hi]
            for a, bnd in zip(uniq[:-1], uniq[1:]):
                mid = 0.5 * (a + bnd)
                active = (w * mid + c) > 0.0
                new_regions.append(_Region(a, bnd, np.where(active, w, 0.0),
                                           np.where(active, c, 0.0)))
            if len(new_regions) > max_regions:
                return None
        regions = new_regions

    pts = sorted({r.x_lo for r in regions} | {r.x_hi for r in regions})
    return pts
