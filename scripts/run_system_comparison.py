"""System-vs-system comparison (protocol P-b) and a NeuMiss baseline.

P-a compared acquisition policies with the predictor held fixed. P-b is the other
half: each side runs its own predictor with its own policy and objective, and we
plot accuracy against acquisition cost. The point is not to declare a winner on a
single axis -- the two systems optimise different things -- but to show what each
buys at matched cost.

Systems compared:
  masked-MLP + learned selector   the GDFS/SEFA architecture: one predictor
                                  trained over random masks, plus a selector
                                  trained to rank features by loss reduction.
                                  Reimplemented here rather than imported, so
                                  the environment stays unmodified and both
                                  sides see identical splits, masks and costs.
  NeuMiss + width policy          Neumann-series architecture for missing data
                                  (Le Morvan et al.), a principled
                                  impute-then-regress competitor.
  Ours + certificate           ours: additive model, exact bounds, stopping
                                  when the label is provably invariant.

Reported per acquisition budget: accuracy, and for our side the certified
coverage that the others cannot produce at all.

Usage:
    python3 -u scripts/run_system_comparison.py --out results/system_comparison.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.verifier_exact import exact_feature_bounds  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

TAU_DEFAULT = 0.10


class MaskedMLP(nn.Module):
    """Arbitrary-mask predictor: the component GDFS/SEFA train alongside a selector."""

    def __init__(self, d, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, x, obs):
        return self.net(torch.cat([x * obs, obs], dim=1)).squeeze(-1)


class NeuMiss(nn.Module):
    """Neumann-series block for missing data, followed by a linear head.

    Reimplementation of the architecture idea in Le Morvan et al.: iterate
    h <- (W h) * observed + h0 so that the network approximates the conditional
    expectation of the missing coordinates before the predictive layer.
    """

    def __init__(self, d, depth=4, hidden=64):
        super().__init__()
        self.depth = depth
        self.W = nn.Linear(d, d, bias=False)
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, obs):
        h0 = x * obs
        h = h0
        for _ in range(self.depth):
            h = self.W(h) * obs + h0
        return self.head(h).squeeze(-1)


def train_masked(model, X, y, d, k, seed, epochs=60, batch=256, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    n = len(Xt)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            obs = np.ones((len(b), d), dtype=np.float32)
            for r in range(len(b)):
                # random budget so the predictor sees every acquisition stage
                kk = rng.randint(0, k + 1)
                if kk:
                    obs[r, rng.choice(d, size=kk, replace=False)] = 0.0
            opt.zero_grad()
            out = model(Xt[b], torch.as_tensor(obs))
            loss = lossf(out, yt[b])
            loss.backward()
            opt.step()
    model.eval()
    return model


def train_selector(pred, X, y, d, k, seed, epochs=30, batch=256):
    """Rank features by the loss drop their revelation gives, under the masked MLP."""
    torch.manual_seed(seed + 1)
    rng = np.random.RandomState(seed + 1)
    sel = nn.Sequential(nn.Linear(2 * d, 128), nn.ReLU(),
                        nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, d))
    opt = torch.optim.Adam(sel.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    n = len(Xt)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            B = len(b)
            miss = np.zeros((B, d), dtype=bool)
            for r in range(B):
                miss[r, rng.choice(d, size=k, replace=False)] = True
            obs = torch.as_tensor((~miss).astype(np.float32))
            with torch.no_grad():
                l0 = bce(pred(Xt[b], obs), yt[b])
                delta = torch.zeros(B, d)
                for j in range(d):
                    o2 = obs.clone(); o2[:, j] = 1.0
                    lj = bce(pred(Xt[b], o2), yt[b])
                    delta[:, j] = torch.where(torch.as_tensor(miss[:, j]), l0 - lj,
                                              torch.zeros(B))
            opt.zero_grad()
            p = sel(torch.cat([Xt[b] * obs, obs], dim=1))
            loss = ((p - delta) ** 2 * torch.as_tensor(miss.astype(np.float32))).mean()
            loss.backward()
            opt.step()
    sel.eval()
    return sel


def eval_dataset(name, seed, k, budgets):
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    Xtr = info.X_train.numpy().astype(np.float32)
    ytr = info.y_train.numpy().astype(np.float32)
    Xte = info.X_test.numpy().astype(np.float32)
    yte = info.y_test.numpy().astype(int)
    d = Xtr.shape[1]
    ckpt = Path(f"models/identifiable_nam_{name}.pt")
    if not ckpt.exists():
        return None

    rng = np.random.RandomState(seed)
    masks = [rng.choice(d, size=k, replace=False) for _ in range(len(Xte))]

    # ---- their system: masked predictor + learned selector
    pred = train_masked(MaskedMLP(d), Xtr, ytr, d, k, seed)
    sel = train_selector(pred, Xtr, ytr, d, k, seed)
    nm = train_masked(NeuMiss(d), Xtr, ytr, d, k, seed)

    # ---- ours: NAM + exact bounds at the default box
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    lo = np.quantile(Xtr, TAU_DEFAULT, axis=0); hi = np.quantile(Xtr, 1 - TAU_DEFAULT, axis=0)
    B = np.zeros((d, 2))
    for j in range(d):
        a, b_ = exact_feature_bounds(model.get_feature_network(j), float(lo[j]), float(hi[j]))
        B[j] = (a - shifts[j], b_ - shifts[j])
    bias = model.bias.item()
    with torch.no_grad():
        contrib = np.stack([model.feature_contribution(
            torch.as_tensor(Xte[:, j]), j).numpy() for j in range(d)], axis=1)
    width = B[:, 1] - B[:, 0]

    Xt_te = torch.as_tensor(Xte)
    out = {}
    for budget in budgets:
        acc_them = acc_nm = acc_us = 0
        cert_us = 0
        for i, m in enumerate(masks):
            # their policy: rank the missing features by the learned selector
            obs = np.ones(d, dtype=np.float32); obs[m] = 0.0
            ot = torch.as_tensor(obs[None, :])
            with torch.no_grad():
                sc = sel(torch.cat([Xt_te[i:i + 1] * ot, ot], dim=1)).numpy()[0]
            order_them = [int(m[t]) for t in np.argsort(-sc[m])][:budget]
            o2 = obs.copy(); o2[order_them] = 1.0
            with torch.no_grad():
                acc_them += int((pred(Xt_te[i:i + 1],
                                      torch.as_tensor(o2[None, :])).item() > 0) == yte[i])
                acc_nm += int((nm(Xt_te[i:i + 1],
                                  torch.as_tensor(o2[None, :])).item() > 0) == yte[i])
            # ours: width policy, same budget, then certify
            order_us = [int(m[t]) for t in np.argsort(-width[m])][:budget]
            rem = np.array([q for q in m if q not in order_us], dtype=int)
            obs_us = np.ones(d, dtype=bool); obs_us[rem] = False
            base = bias + contrib[i, obs_us].sum()
            f_lo = base + (B[rem, 0].sum() if len(rem) else 0.0)
            f_hi = base + (B[rem, 1].sum() if len(rem) else 0.0)
            if len(rem) == 0 or f_lo > 0 or f_hi < 0:
                cert_us += 1
            acc_us += int(((f_lo > 0) if (f_lo > 0 or f_hi < 0) else (base > 0)) == yte[i])
        n = len(masks)
        out[budget] = {"masked_mlp": acc_them / n, "neumiss": acc_nm / n,
                       "ours": acc_us / n, "ours_cert_cov": cert_us / n}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["heart_disease", "credit", "diabetes", "ilpd"])
    ap.add_argument("--k-missing", type=int, default=4)
    ap.add_argument("--budgets", type=int, nargs="+", default=[0, 1, 2, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default="results/system_comparison.json")
    args = ap.parse_args()

    out = {"_k": args.k_missing, "_budgets": args.budgets, "_seeds": args.seeds,
           "_note": "P-b: each system runs its own predictor and policy on identical "
                    "splits, masks and budgets. Objectives differ by design.",
           "datasets": {}}
    agg = {b: {m: [] for m in ("masked_mlp", "neumiss", "ours", "ours_cert_cov")}
           for b in args.budgets}
    for name in args.datasets:
        recs = [eval_dataset(name, s, args.k_missing, args.budgets) for s in args.seeds]
        recs = [r for r in recs if r]
        if not recs:
            print(f"{name:16s} [skip]")
            continue
        per = {}
        for b in args.budgets:
            per[b] = {m: float(np.mean([r[b][m] for r in recs]))
                      for m in ("masked_mlp", "neumiss", "ours", "ours_cert_cov")}
            for m in per[b]:
                agg[b][m].append(per[b][m])
        out["datasets"][name] = per
        print(f"{name:16s} " + "  ".join(
            f"b={b}: mlp {per[b]['masked_mlp']:.3f} nm {per[b]['neumiss']:.3f} "
            f"ours {per[b]['ours']:.3f}" for b in args.budgets))

    out["_summary"] = {str(b): {m: float(np.mean(v)) for m, v in agg[b].items()}
                       for b in args.budgets if agg[b]["ours"]}
    print("\nmean accuracy by acquisition budget:")
    print(f"{'budget':>7s} {'masked-MLP':>11s} {'NeuMiss':>9s} {'Ours':>9s} {'cert cov':>9s}")
    for b in args.budgets:
        s = out["_summary"].get(str(b))
        if s:
            print(f"{b:>7d} {s['masked_mlp']:11.3f} {s['neumiss']:9.3f} "
                  f"{s['ours']:9.3f} {s['ours_cert_cov']:9.1%}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    main()
