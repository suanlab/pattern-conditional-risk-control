"""Shared setup for the round-15 natural-missingness experiments (protocol_r15.json).

Reproduces, read-only, the setup of scripts/run_u1_natural.py (mechanism learned on the
always-observed features from the training records' natural patterns, transplanted onto
the naturally complete held-out records) and adds what the new arms need: the
training-split NAM contributions of the naturally complete training records (for the
Gaussian outcome model of E5) and the hidden feature values of the pool (for E3).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.nam_identifiable import IdentifiableNAM  # noqa: E402

_spec = importlib.util.spec_from_file_location("nat", ROOT / "scripts/run_u1_natural.py")
nat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nat)
_spec = importlib.util.spec_from_file_location("ny", ROOT / "scripts/run_u1_natural_y.py")
ny = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ny)
D, pat, dec = nat.D, nat.pat, nat.dec
CKPT = {"adult": "models", "sick": "models/extra", "support2": "models/extra", "hmeq": "models/extra",
        "bank_nat": "models/extra"}


def setup(name):
    """Everything run_u1_natural.main builds before its slope loop, plus training contributions."""
    dec.CKPT_DIR = CKPT[name]
    nat_tr, nat_te, cols, names = nat.natural_patterns(name)
    info = D.DATASET_LOADERS[name](test_size=0.2, random_state=42)
    Xtr, Xte_all = info.X_train.float().numpy(), info.X_test.float().numpy()
    d = Xtr.shape[1]
    obs_always = [j for j in range(d) if j not in cols]
    keys_tr = [tuple(sorted(np.array(cols)[r])) for r in nat_tr]
    uniq, cnt = np.unique(np.array([",".join(map(str, k)) for k in keys_tr]), return_counts=True)
    keep = [u for u, c in zip(uniq, cnt) if c >= 0.001 * len(keys_tr)]
    pats = [[]] + [sorted(int(x) for x in u.split(",")) for u in keep if u != ""]
    lab = {",".join(map(str, p)): i for i, p in enumerate(pats)}
    ytr = np.array([lab.get(",".join(map(str, k)), -1) for k in keys_tr])
    ok = ytr >= 0
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = lambda X: (X[:, obs_always] - mu[obs_always]) / sd[obs_always]  # noqa: E731
    mech = LogisticRegression(max_iter=5000).fit(Z(Xtr[ok]), ytr[ok])
    est = {}
    for m in range(1, len(pats)):
        obs = [j for j in range(d) if j not in pats[m]]
        sel = (ytr == m) | (ytr == 0)
        Xs = (Xtr[sel][:, obs] - mu[obs]) / sd[obs]
        clf = LogisticRegression(max_iter=5000).fit(Xs, (ytr[sel] == m).astype(int))
        est[m] = (clf, obs, np.exp(clf.decision_function(Xs)))
    P = dec.prep(name)
    complete = ~nat_te.any(1)
    Pc = {k: (v[complete] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(Xte_all) else v)
          for k, v in P.items()}
    # training contributions of the naturally complete training records (outcome model of E5)
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(f"{CKPT[name]}/identifiable_nam_{name}.pt", map_location="cpu", weights_only=False))
    model.eval()
    Xc = Xtr[~nat_tr.any(1)]
    with torch.no_grad():
        ctr = np.stack([model.feature_contribution(torch.as_tensor(Xc[:, j]), j).numpy() for j in range(d)], 1).astype(np.float64)
    return dict(name=name, d=d, pats=pats, names=names, mech=mech, est=est, Z=Z, mu=mu, sd=sd,
                obs_always=obs_always, Pc=Pc, X=Pc["Xte"], ctr=ctr, train_freq=np.bincount(ytr[ok], minlength=len(pats)).tolist())


def learned_mechanism(S, slope, eta=0.0):
    """Pattern probabilities of the transplanted mechanism at `slope`, with an optional
    self-masking term eta * sum_{j in m} tanh(z_j) on each incomplete pattern's logit.
    Returns Pi, the full-record ratio Pi/Pi_0 and the always-observed part c_m(x_A)."""
    X = S["X"]
    L0 = S["mech"].intercept_[None, :] + slope * (S["Z"](X) @ S["mech"].coef_.T)
    L = L0.copy()
    if eta:
        zt = np.tanh((X - S["mu"]) / S["sd"])
        for m, p in enumerate(S["pats"]):
            if m:
                L[:, m] += eta * zt[:, p].sum(1)
    Pi = np.exp(L - L.max(1, keepdims=True)); Pi /= Pi.sum(1, keepdims=True)
    c = np.exp(L0 - L0[:, [0]])
    return Pi, Pi / Pi[:, [0]], c


def est_acceptance(S, X, q=0.95):
    cols = [np.ones(len(X))]
    for m in range(1, len(S["pats"])):
        clf, obs, odds = S["est"][m]
        B = odds.max() if q is None else np.quantile(odds, q)
        cols.append(np.minimum(1.0, np.exp(clf.decision_function((X[:, obs] - S["mu"][obs]) / S["sd"][obs])) / B))
    return np.stack(cols, 1)


def est_odds(S, X):
    """unclipped estimated odds of each incomplete pattern against the complete one."""
    cols = [np.ones(len(X))]
    for m in range(1, len(S["pats"])):
        clf, obs, _ = S["est"][m]
        cols.append(np.exp(clf.decision_function((X[:, obs] - S["mu"][obs]) / S["sd"][obs])))
    return np.stack(cols, 1)
