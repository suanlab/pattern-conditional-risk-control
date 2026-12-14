"""Learned greedy-CMI acquisition policy on our own model (protocol P-a).

docs/v2_paper_skeleton.md 3.1 records why running GDFS/SEFA end to end would
confound the acquisition policy with the prediction model: they train their own
arbitrary-mask predictor jointly with the selector, and that predictor cannot
issue a certificate for our stopping rule. Protocol P-a is the clean comparison
-- transplant the *policy* onto our NAM and keep the certificate stopping rule
fixed. This script does that without depending on their packages.

What GDFS does, and what we reproduce. GDFS trains a selector to predict which
feature yields the largest conditional-mutual-information gain, approximated by
the drop in the predictor's loss when that feature is revealed. With an additive
model the exact loss drop for every candidate feature is cheap, so we can build
an exact regression target rather than the estimate they must settle for:

    delta_j(x, M) = loss(prediction with M missing) - loss(prediction with M\\{j\\})

A small MLP is trained on (masked input, mask indicator) -> delta over features,
using the frozen NAM as the predictor. At test time the selector ranks the
missing features and we acquire until the certificate fires, exactly as for our
heuristics. Any advantage it shows is therefore attributable to the policy.

Usage:
    python3 -u scripts/run_u1_learned_afa.py --out results/u1_learned_afa.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

TAUS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50]


def cp_upper(k, n, delta):
    if n == 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def certifies(base, B, missing):
    if len(missing) == 0:
        return True
    return bool(base + B[missing, 0].sum() > 0 or base + B[missing, 1].sum() < 0)


class Selector(nn.Module):
    """(masked x, mask) -> predicted loss drop per feature. GDFS-style head."""

    def __init__(self, d, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d))

    def forward(self, x_masked, obs_mask):
        return self.net(torch.cat([x_masked * obs_mask, obs_mask], dim=1))


def train_selector(contrib_tr, y_tr, bias, d, k, seed, epochs=40, batch=256):
    """Regress the exact per-feature loss drop under random masks."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    n = len(contrib_tr)
    sel = Selector(d)
    opt = torch.optim.Adam(sel.parameters(), lr=1e-3)
    med_contrib = np.median(contrib_tr, axis=0)      # imputed contribution
    yt = torch.as_tensor(y_tr, dtype=torch.float32)

    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            B_ = len(b)
            masks = np.zeros((B_, d), dtype=bool)
            for r in range(B_):
                masks[r, rng.choice(d, size=k, replace=False)] = True
            # logit with the missing block imputed at the median contribution
            imp = np.where(masks, med_contrib[None, :], contrib_tr[b])
            logit0 = bias + imp.sum(axis=1)
            l0 = np.log1p(np.exp(-np.abs(logit0))) + np.maximum(0, -logit0 * (2 * y_tr[b] - 1))
            # revealing j replaces its imputed value with the true one
            delta = np.zeros((B_, d), dtype=np.float32)
            for j in range(d):
                lj = logit0 + np.where(masks[:, j], contrib_tr[b, j] - med_contrib[j], 0.0)
                l1 = np.log1p(np.exp(-np.abs(lj))) + np.maximum(0, -lj * (2 * y_tr[b] - 1))
                delta[:, j] = np.where(masks[:, j], l0 - l1, 0.0)
            xb = torch.as_tensor(imp, dtype=torch.float32)
            ob = torch.as_tensor(~masks, dtype=torch.float32)
            tgt = torch.as_tensor(delta)
            opt.zero_grad()
            pred = sel(xb, ob)
            loss = ((pred - tgt) ** 2 * torch.as_tensor(masks, dtype=torch.float32)).mean()
            loss.backward()
            opt.step()
    sel.eval()
    return sel, med_contrib


def acquire(base_full, contrib_i, B, missing, order):
    remaining = list(missing)
    for step, j in enumerate(order):
        remaining = [q for q in remaining if q != j]
        base = base_full + sum(contrib_i[q] for q in missing if q not in remaining)
        if certifies(base, B, np.array(remaining, dtype=int)):
            return step + 1
    return len(order)


def eval_dataset(name, alpha, delta, seed, k_fixed):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    X_train, X_test = info.X_train.float(), info.X_test.float()
    y_train = info.y_train.numpy().astype(float)
    d = info.num_features
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if not ckpt.exists():
        return None
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    Xtr = X_train.numpy()

    bounds = {}
    for tau in TAUS:
        lo, hi = np.quantile(Xtr, tau, axis=0), np.quantile(Xtr, 1 - tau, axis=0)
        b = np.zeros((d, 2))
        for j in range(d):
            elo, ehi = exact_feature_bounds(model.get_feature_network(j),
                                            float(lo[j]), float(hi[j]))
            b[j] = (elo - shifts[j], ehi - shifts[j])
        bounds[tau] = b

    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack([model.feature_contribution(X_test[:, j], j).numpy()
                            for j in range(d)], axis=1)
        contrib_tr = np.stack([model.feature_contribution(X_train[:, j], j).numpy()
                               for j in range(d)], axis=1)
    true_label = ((bias + contrib.sum(axis=1)) > 0).astype(int)

    rng = np.random.RandomState(seed)
    n = len(X_test)
    perm = rng.permutation(n)
    cal_idx, ev_idx = perm[: n // 2], perm[n // 2:]
    k = min(k_fixed, d - 1)
    masks = {i: rng.choice(d, size=k, replace=False) for i in range(n)}

    def cal_risk(tau):
        b = bounds[tau]
        err = 0
        for i in cal_idx:
            m = masks[i]
            obs = np.ones(d, dtype=bool); obs[m] = False
            base = bias + contrib[i, obs].sum()
            if certifies(base, b, m):
                if (1 if base + b[m, 0].sum() > 0 else 0) != true_label[i]:
                    err += 1
        return err, len(cal_idx)

    tau_hat = None
    for tau in TAUS:
        e, nn_ = cal_risk(tau)
        if cp_upper(e, nn_, delta) <= alpha:
            tau_hat = tau
        else:
            break
    if tau_hat is None:
        return None
    B = bounds[tau_hat]
    width = B[:, 1] - B[:, 0]

    sel, med_contrib = train_selector(contrib_tr, y_train, bias, d, k, seed)

    res = {"greedy": [], "learned": []}
    for i in ev_idx:
        m = masks[i]
        obs = np.ones(d, dtype=bool); obs[m] = False
        base_full = bias + contrib[i, obs].sum()
        if certifies(base_full, B, m):
            continue
        g_order = [int(m[t]) for t in np.argsort(-width[m])]
        imp = np.where(~obs, med_contrib, contrib[i])
        with torch.no_grad():
            sc = sel(torch.as_tensor(imp[None, :], dtype=torch.float32),
                     torch.as_tensor(obs[None, :].astype(np.float32))).numpy()[0]
        l_order = [int(m[t]) for t in np.argsort(-sc[m])]
        res["greedy"].append(acquire(base_full, contrib[i], B, m, g_order))
        res["learned"].append(acquire(base_full, contrib[i], B, m, l_order))

    if not res["greedy"]:
        return None
    return {"tau_hat": tau_hat, "n_uncertified": len(res["greedy"]),
            "greedy": float(np.mean(res["greedy"])),
            "learned": float(np.mean(res["learned"]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["heart_disease", "credit", "diabetes", "phoneme",
                             "ilpd", "cylinder_bands"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--k-missing", type=int, default=4)
    ap.add_argument("--out", default="results/u1_learned_afa.json")
    args = ap.parse_args()

    out = {"_alpha": args.alpha, "_delta": args.delta, "_k": args.k_missing,
           "_seeds": args.seeds, "_policy": "GDFS-style learned selector on our NAM "
           "(protocol P-a: policy transplanted, certificate stopping rule fixed)",
           "datasets": {}}
    print(f"{'dataset':16s} {'greedy':>8s} {'learned':>8s} {'diff':>7s}")
    print("-" * 44)
    G, L = [], []
    for name in args.datasets:
        recs = [eval_dataset(name, args.alpha, args.delta, s, args.k_missing)
                for s in args.seeds]
        recs = [r for r in recs if r]
        if not recs:
            print(f"{name:16s}  [skip]")
            continue
        g = float(np.mean([r["greedy"] for r in recs]))
        l = float(np.mean([r["learned"] for r in recs]))
        out["datasets"][name] = {"greedy": g, "learned": l, "diff": l - g}
        G.append(g); L.append(l)
        print(f"{name:16s} {g:8.2f} {l:8.2f} {l - g:+7.2f}")
    if G:
        out["_summary"] = {"mean_greedy": float(np.mean(G)),
                           "mean_learned": float(np.mean(L)),
                           "learned_better": bool(np.mean(L) < np.mean(G))}
        print(f"\nmean: greedy {np.mean(G):.3f} | learned {np.mean(L):.3f} -> "
              f"{'learned wins' if np.mean(L) < np.mean(G) else 'greedy wins'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
