"""T1: conditional completion set vs set-free and Baghi-style rules (protocol_t1.json).

Resampling design of scripts/run_u1_pattern_validity.py: the pool is the population,
calibration halves are drawn i.i.d. with replacement (shared by every arm), each of 20
sampled MCAR patterns is calibrated by the paper's walk, and the true pool risk and the
certified fraction are read at the selected grid point. Existing project code is imported
read-only; outputs go to research/breakthrough/t1/.

Usage (from the project root):
  python3 -u research/breakthrough/t1/run_t1.py --datasets covertype support2 hmeq bank_nat
  python3 -u research/breakthrough/t1/run_t1.py --set canonical --out research/breakthrough/t1/t1_canonical.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import n_missing  # noqa: E402

_spec = importlib.util.spec_from_file_location("nat", ROOT / "scripts/run_u1_natural.py")
nat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nat)
pat, dec = nat.pat, nat.dec
PROTO = json.loads((Path(__file__).parent / "protocol_t1.json").read_text())
DELTA, DRAWS, N_PAT, G = 0.05, 1000, 20, 101
RATES, ALPHAS = (0.30, 0.50), (0.10, 0.05)
PRIMARY = list(PROTO["datasets_primary"])
CANONICAL = ["adult", "spambase", "heart_disease", "credit", "breast_cancer", "diabetes", "phoneme", "ilpd", "cylinder_bands"]
ARMS = ["box", "margin_global", "margin_sd", "margin_asym", "cmean", "cavg", "cond"]
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(20)
GH_W = GH_W / GH_W.sum()


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def load(name):
    ckpt = "models/extra" if name in PRIMARY else "models"
    dec.CKPT_DIR = ckpt
    P = dec.prep(name)
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    d = P["d"]
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(f"{ckpt}/identifiable_nam_{name}.pt", map_location="cpu", weights_only=False))
    model.eval()
    Xtr = info.X_train.float().numpy()
    if name in nat.CONFIG and name != "adult":              # natural-missingness datasets
        nat_tr, nat_te, _, _, oth_tr, oth_te = nat.natural_patterns_full(name)
        keep_tr = ~nat_tr.any(1) & ~oth_tr
        pool = ~nat_te.any(1) & ~oth_te
    else:
        keep_tr = np.ones(len(Xtr), bool)
        pool = np.ones(len(P["Xte"]), bool)
    Xtr = Xtr[keep_tr]
    if len(Xtr) > 20000:
        Xtr = Xtr[np.random.RandomState(0).choice(len(Xtr), 20000, replace=False)]
    with torch.no_grad():
        ctr = np.stack([model.feature_contribution(torch.as_tensor(Xtr[:, j]), j).numpy() for j in range(d)], 1).astype(np.float64)
    ftr = P["bias"] + ctr.sum(1)
    return dict(d=d, c=P["c_te"][pool].astype(np.float64), ref=P["ref"][pool], bias=P["bias"], qb=P["qb"],
                c_med=P["c_med"], wlo=P["c_med"] - P["q10c"], whi=P["q90c"] - P["c_med"], sd=P["sd"],
                tmax=1.5 * float(np.abs(ftr).max()), mu=ctr.mean(0), Sig=np.cov(ctr.T) + 1e-8 * np.eye(d))


def arm_losses(D, S):
    """Per arm: (G, n, P) wrong-certificate and certified indicators, most conservative first."""
    c, ref = D["c"], D["ref"]
    n, P = len(c), len(S)
    full = D["bias"] + c.sum(1)
    hid = c @ S.T                                         # (n, P) true hidden sums
    base = full[:, None] - hid
    xh = full[:, None] - (c - D["c_med"][None, :]) @ S.T  # median imputation
    mC = np.zeros((n, P)); sC = np.zeros(P); sT = np.zeros(P)
    mu, Sig = D["mu"], D["Sig"]
    for p in range(P):
        m = S[p].astype(bool); o = ~m
        vT = Sig[np.ix_(m, m)].sum()
        b = np.linalg.solve(Sig[np.ix_(o, o)], Sig[np.ix_(o, m)].sum(1))
        mC[:, p] = mu[m].sum() + (c[:, o] - mu[o]) @ b
        sC[p] = np.sqrt(max(vT - Sig[np.ix_(m, o)].sum(0) @ b, 1e-12)); sT[p] = np.sqrt(vT)
    z = base + mC
    pav = (sigmoid(z[None] + sC[None, None, :] * GH_X[:, None, None]) * GH_W[:, None, None]).sum(0)
    ts, cs, qs, lams = np.linspace(D["tmax"], 0, G), np.linspace(20, 0, G), np.linspace(8, 0, G), np.linspace(1.0, 0.5, G)
    out = {}

    def make(lo_fn, hi_fn):
        W = np.zeros((G, n, P), bool); C = np.zeros((G, n, P), bool)
        for g in range(G):
            one, zero = lo_fn(g) > 0, hi_fn(g) < 0
            C[g] = one | zero
            W[g] = C[g] & (one.astype(int) != ref[:, None])
        return W, C

    out["box"] = make(lambda g: full[:, None] - (c - D["qb"][pat.TAUS[g]][None, :, 0]) @ S.T,
                      lambda g: full[:, None] - (c - D["qb"][pat.TAUS[g]][None, :, 1]) @ S.T)
    out["margin_global"] = make(lambda g: xh - ts[g], lambda g: xh + ts[g])
    sc = S @ D["sd"]
    out["margin_sd"] = make(lambda g: xh - cs[g] * sc[None, :], lambda g: xh + cs[g] * sc[None, :])
    wl, wh = S @ D["wlo"], S @ D["whi"]
    out["margin_asym"] = make(lambda g: xh - cs[g] * wl[None, :], lambda g: xh + cs[g] * wh[None, :])
    out["cmean"] = make(lambda g: z - ts[g], lambda g: z + ts[g])
    # cavg: certify label 1 if p >= lambda, label 0 if p <= 1 - lambda (lambda > 0.5); lambda = 0.5 certifies all
    out["cavg"] = make(lambda g: pav - lams[g] + (1e-12 if lams[g] == 0.5 else 0.0), lambda g: pav - (1 - lams[g]) - (1e-12 if lams[g] == 0.5 else 0.0))
    out["cond"] = make(lambda g: z - qs[g] * sC[None, :], lambda g: z + qs[g] * sC[None, :])
    r2 = float(np.mean(1 - sC ** 2 / np.maximum(sT ** 2, 1e-12)))
    return out, r2


def run_cell(D, k, alpha, rng):
    n = len(D["c"]); n_cal = n // 2
    ub = pat.cp_upper_table(n_cal, DELTA)
    if ub[0] > alpha:
        return None
    S = pat.sample_patterns(np.random.RandomState(700_000 + k), D["d"], k)[:N_PAT].astype(np.float64)
    P = len(S)
    losses, r2 = arm_losses(D, S)
    Z = np.stack([np.bincount(rng.choice(n, n_cal, replace=True), minlength=n) for _ in range(DRAWS)]).astype(np.float32)
    res = {"n_pool": n, "n_cal": n_cal, "k": k, "P": P, "R2": r2}
    for a, (W, C) in losses.items():
        R, Cp = W.mean(1), C.mean(1)                      # (G, P) true risk and certified fraction
        E = np.rint(Z @ W.transpose(1, 0, 2).reshape(n, G * P).astype(np.float32)).astype(int).reshape(DRAWS, G, P)
        fail = ub[E] > alpha
        sel = np.where(fail.any(1), fail.argmax(1), G) - 1   # (B, P)
        cov = np.where(sel >= 0, Cp[np.maximum(sel, 0), np.arange(P)[None, :]], 0.0)
        vio = (sel >= 0) & (R[np.maximum(sel, 0), np.arange(P)[None, :]] > alpha)
        res[a] = {"cert": float(cov.mean()), "viol_max": float(vio.mean(0).max()), "viol_mean": float(vio.mean()),
                  "abstain": float((sel < 0).mean())}
    return res


def main() -> int:
    global DRAWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--set", choices=["primary", "canonical"], default="primary")
    ap.add_argument("--out", default=None)
    ap.add_argument("--draws", type=int, default=DRAWS)
    args = ap.parse_args()
    DRAWS = args.draws
    names = args.datasets or (PRIMARY if args.set == "primary" else CANONICAL)
    out_p = Path(args.out or Path(__file__).parent / f"t1_{args.set}.json")
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for name in names:
        D = load(name)
        seen = set()
        for rate in RATES:
            k = n_missing(D["d"], rate)
            for alpha in ALPHAS:
                key = f"k{k}_a{alpha:.2f}"
                if (k, alpha) in seen or key in res.get(name, {}):
                    continue
                seen.add((k, alpha))
                r = run_cell(D, k, alpha, np.random.RandomState(12345 + 100 * k + int(1000 * alpha)))
                if r is None:
                    continue
                res.setdefault(name, {})[key] = r
                out_p.write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name:14s} {key:10s} n={r['n_pool']:5d} R2={r['R2']:.2f} | "
                      + " ".join(f"{a}={100 * r[a]['cert']:5.1f}({100 * r[a]['viol_max']:4.1f})" for a in ARMS), flush=True)
    print(f"saved -> {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
