"""E1 (conditional box) and E4 (selective-risk walk) of protocol_r15.json, T1 resampling design.

research/breakthrough/t1/run_t1.py is imported read-only: its load(), arm_losses() and
random stream are reused, so the T1 arms are recomputed and must match t1_primary.json /
t1_canonical.json. New arms (E1):
  mbox  feature-space box [mean_j +- q sd_j] (clipped to the training range), exact bounds
  cbox  feature-space box [m_j(x_O) +- q s_j] around the Gaussian conditional mean of each
        hidden feature given the observed features (clipped to the training range); bounds
        exact over the distinct values for features with <= 32 of them, otherwise over a
        4,097-point grid with linearly interpolated end points (error reported)
E4: for box, cond and cavg, a selective-risk walk (Clopper-Pearson on the wrong certificates
among the certified calibration records), starting where the training records' certified
fraction times the calibration size reaches twice the minimum size.

Usage: python3 -u research/r15/run_e14.py --set primary
       python3 -u research/r15/run_e14.py --set canonical
Output: research/r15/e14_{set}.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("t1", ROOT / "research/breakthrough/t1/run_t1.py")
t1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(t1)
from src.data import DATASET_LOADERS  # noqa: E402
from src.nam_identifiable import IdentifiableNAM  # noqa: E402
from src.protocol_sampling import n_missing  # noqa: E402
from src.verifier_exact import exact_feature_bounds, exact_region_endpoints  # noqa: E402
from src.verifier_missing import _eval_centering_shift  # noqa: E402

pat, nat = t1.pat, t1.nat
DELTA, DRAWS, N_PAT, G = t1.DELTA, t1.DRAWS, t1.N_PAT, t1.G
QS = np.linspace(8, 0, G)
NGRID, NDISC = 4097, 32
SEL_ARMS = ["box", "cond", "cavg"]
EXACT_BP = False


def extras(name):
    """Feature-space quantities on the same training records and pool as t1.load."""
    ckpt = "models/extra" if name in t1.PRIMARY else "models"
    info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
    d = info.num_features
    model = IdentifiableNAM(num_features=d, hidden_sizes=(64, 64, 32))
    model.load_state_dict(torch.load(f"{ckpt}/identifiable_nam_{name}.pt", map_location="cpu", weights_only=False))
    model.eval()
    Xtr = info.X_train.float().numpy(); Xte = info.X_test.float().numpy()
    if name in nat.CONFIG and name != "adult":
        nat_tr, nat_te, _, _, oth_tr, oth_te = nat.natural_patterns_full(name)
        keep_tr = ~nat_tr.any(1) & ~oth_tr
        pool = ~nat_te.any(1) & ~oth_te
    else:
        keep_tr = np.ones(len(Xtr), bool); pool = np.ones(len(Xte), bool)
    Xtr = Xtr[keep_tr]
    if len(Xtr) > 20000:
        Xtr = Xtr[np.random.RandomState(0).choice(len(Xtr), 20000, replace=False)]
    with torch.no_grad():
        ctr = np.stack([model.feature_contribution(torch.as_tensor(Xtr[:, j]), j).numpy() for j in range(d)], 1).astype(np.float64)
    shifts = np.array([_eval_centering_shift(model, j) for j in range(d)])
    lo_r, hi_r = Xtr.min(0).astype(np.float64), Xtr.max(0).astype(np.float64)
    feats = []
    for j in range(d):
        u = np.unique(Xtr[:, j]).astype(np.float64)
        if len(u) <= NDISC:
            v, disc = u, True
        elif EXACT_BP:
            # amendment (protocol_r15.json): the shape function is affine between the ReLU
            # breakpoints, so interpolation on the breakpoint set is exact (up to rounding)
            bp = exact_region_endpoints(model.get_feature_network(j), float(lo_r[j]), float(hi_r[j]))
            if bp is None:
                raise RuntimeError(f"breakpoint cap exceeded on feature {j}")
            v, disc = np.unique(np.asarray(bp, dtype=np.float64)), False
        else:
            v, disc = np.linspace(lo_r[j], hi_r[j], NGRID), False
        with torch.no_grad():
            fv = model.feature_contribution(torch.as_tensor(v.astype(np.float32)), j).numpy().astype(np.float64)
        feats.append(dict(v=v, f=fv, disc=disc, st=sparse_tables(fv)))
    Xf = Xtr.astype(np.float64)
    mu, Sig = Xf.mean(0), np.cov(Xf.T)
    Sig = Sig + 1e-6 * float(np.mean(np.diag(Sig))) * np.eye(d)
    return dict(model=model, shifts=shifts, Xpool=Xte[pool].astype(np.float64), Xtr_sub=Xtr, ctr=ctr, lo_r=lo_r, hi_r=hi_r,
                feats=feats, mu_x=mu, Sig_x=Sig, sd_x=Xf.std(0))


def sparse_tables(f):
    lv = [np.stack([f, f])]
    k = 1
    while (1 << k) <= len(f):
        prev = lv[-1]; h = 1 << (k - 1)
        mn = np.minimum(prev[0][:-h], prev[0][h:]); mx = np.maximum(prev[1][:-h], prev[1][h:])
        lv.append(np.stack([mn, mx])); k += 1
    return lv


def range_minmax(st, ia, ib):
    """min and max of f[ia..ib] (inclusive, ia <= ib) by sparse table."""
    L = ib - ia + 1
    lvl = np.floor(np.log2(np.maximum(L, 1))).astype(int)
    mn = np.empty(ia.shape); mx = np.empty(ia.shape)
    for k in np.unique(lvl):
        sel = lvl == k
        t = st[k]; a = ia[sel]; b = ib[sel] - (1 << k) + 1
        mn[sel] = np.minimum(t[0][a], t[0][b]); mx[sel] = np.maximum(t[1][a], t[1][b])
    return mn, mx


def feat_bounds(F, a, b, centre):
    """contribution bounds of one feature over [a, b] (arrays), F from extras()."""
    v, f = F["v"], F["f"]
    if F["disc"]:
        ia = np.searchsorted(v, a - 1e-9, "left"); ib = np.searchsorted(v, b + 1e-9, "right") - 1
        empty = ia > ib
        near = np.abs(v[None, :] - np.clip(centre, v[0], v[-1]).reshape(-1)[:, None]).argmin(1).reshape(centre.shape)
        near = np.broadcast_to(near, a.shape)
        ia2 = np.where(empty, near, ia); ib2 = np.where(empty, near, ib)
        return range_minmax(F["st"], ia2, ib2)
    fa, fb = np.interp(a, v, f), np.interp(b, v, f)
    ia = np.searchsorted(v, a, "left"); ib = np.searchsorted(v, b, "right") - 1
    inner = ia <= ib
    mn = np.minimum(fa, fb); mx = np.maximum(fa, fb)
    if inner.any():
        m2, x2 = range_minmax(F["st"], ia[inner], ib[inner])
        mn[inner] = np.minimum(mn[inner], m2); mx[inner] = np.maximum(mx[inner], x2)
    return mn, mx


def exact_bounds(E, j, a, b):
    e0, e1 = exact_feature_bounds(E["model"].get_feature_network(j), float(a), float(b))
    return e0 - E["shifts"][j], e1 - E["shifts"][j]


def new_arms(D, E, S, check=False):
    """mbox and cbox (G, n, P) wrong / certified indicators and containment (G, P)."""
    c, ref = D["c"], D["ref"]; n, P = len(c), len(S)
    full = D["bias"] + c.sum(1)
    X = E["Xpool"]; d = X.shape[1]
    out = {}
    # mbox: unconditional, exact bounds, per-feature constants (cached per dataset)
    if "mbox_bounds" not in E:
        mlo = np.zeros((G, d)); mhi = np.zeros((G, d)); ma = np.zeros((G, d)); mb = np.zeros((G, d))
        for g, q in enumerate(QS):
            a = np.clip(E["mu_x"] - q * E["sd_x"], E["lo_r"], E["hi_r"]); b = np.clip(E["mu_x"] + q * E["sd_x"], E["lo_r"], E["hi_r"])
            ma[g], mb[g] = a, b
            for j in range(d):
                mlo[g, j], mhi[g, j] = exact_bounds(E, j, a[j], b[j])
        E["mbox_bounds"] = (mlo, mhi, ma, mb)
    mlo, mhi, ma, mb = E["mbox_bounds"]
    W = np.zeros((G, n, P), bool); C = np.zeros((G, n, P), bool); Ct = np.zeros((G, P))
    for p in range(P):
        M = S[p].astype(bool)
        base = full - c[:, M].sum(1)
        lo = base[None, :] + mlo[:, M].sum(1)[:, None]; hi = base[None, :] + mhi[:, M].sum(1)[:, None]
        one, zero = lo > 0, hi < 0
        C[:, :, p] = one | zero; W[:, :, p] = (one | zero) & (one.astype(int) != ref[None, :])
        inside = (X[None, :, M] >= ma[:, None, M] - 1e-9) & (X[None, :, M] <= mb[:, None, M] + 1e-9)
        Ct[:, p] = inside.all(2).mean(1)
    out["mbox"] = (W, C, Ct)
    # cbox: conditional
    W = np.zeros((G, n, P), bool); C = np.zeros((G, n, P), bool); Ct = np.zeros((G, P))
    mu, Sig = E["mu_x"], E["Sig_x"]
    err = []
    rs = np.random.RandomState(4242)
    for p in range(P):
        M = S[p].astype(bool); O = ~M
        B = np.linalg.solve(Sig[np.ix_(O, O)], Sig[np.ix_(O, M)]).T          # (|M|, |O|)
        mC = mu[M][None, :] + (X[:, O] - mu[O]) @ B.T                        # (n, |M|)
        sC = np.sqrt(np.maximum(np.diag(Sig[np.ix_(M, M)] - B @ Sig[np.ix_(O, M)]), 0.0))
        base = full - c[:, M].sum(1)
        LO = np.tile(base[None, :], (G, 1)); HI = LO.copy(); IN = np.ones((G, n), bool)
        for t_, j in enumerate(np.where(M)[0]):
            ctr_ = mC[:, t_][None, :]
            a = np.clip(ctr_ - QS[:, None] * sC[t_], E["lo_r"][j], E["hi_r"][j])
            b = np.clip(ctr_ + QS[:, None] * sC[t_], E["lo_r"][j], E["hi_r"][j])
            mn, mx = feat_bounds(E["feats"][j], a, b, np.broadcast_to(ctr_, a.shape))
            LO += mn; HI += mx
            IN &= (X[None, :, j] >= a - 1e-9) & (X[None, :, j] <= b + 1e-9)
            if check and not E["feats"][j]["disc"] and len(err) < 2000:
                for _ in range(max(1, 2000 // (P * 10))):
                    g_, i_ = rs.randint(G), rs.randint(n)
                    e0, e1 = exact_bounds(E, j, a[g_, i_], b[g_, i_])
                    err.append(max(abs(e0 - mn[g_, i_]), abs(e1 - mx[g_, i_])))
        one, zero = LO > 0, HI < 0
        C[:, :, p] = one | zero; W[:, :, p] = (one | zero) & (one.astype(int) != ref[None, :])
        Ct[:, p] = IN.mean(1)
    out["cbox"] = (W, C, Ct)
    return out, (float(np.max(err)) if err else 0.0, len(err))


def box_containment(name, D, E, S):
    lo_e = np.stack([np.quantile(E["Xtrain_q"], t, axis=0) for t in pat.TAUS])
    hi_e = np.stack([np.quantile(E["Xtrain_q"], 1 - t, axis=0) for t in pat.TAUS])
    X = E["Xpool"]; Ct = np.zeros((G, len(S)))
    for p in range(len(S)):
        M = S[p].astype(bool)
        inside = (X[None, :, M] >= lo_e[:, None, M] - 1e-9) & (X[None, :, M] <= hi_e[:, None, M] + 1e-9)
        Ct[:, p] = inside.all(2).mean(1)
    return Ct


def walk_metrics(R, Cp, E_, ub, alpha, P):
    fail = ub[E_] > alpha
    sel = np.where(fail.any(1), fail.argmax(1), G) - 1
    cov = np.where(sel >= 0, Cp[np.maximum(sel, 0), np.arange(P)[None, :]], 0.0)
    vio = (sel >= 0) & (R[np.maximum(sel, 0), np.arange(P)[None, :]] > alpha)
    return sel, {"cert": float(cov.mean()), "viol_max": float(vio.mean(0).max()), "viol_mean": float(vio.mean()),
                 "abstain": float((sel < 0).mean())}


def run_cell(name, D, Dtr, E, k, alpha, rng, check):
    n = len(D["c"]); n_cal = n // 2
    ub = pat.cp_upper_table(n_cal, DELTA)
    if ub[0] > alpha:
        return None
    S = pat.sample_patterns(np.random.RandomState(700_000 + k), D["d"], k)[:N_PAT].astype(np.float64)
    P = len(S)
    losses, r2 = t1.arm_losses(D, S)
    extra, gerr = new_arms(D, E, S, check)
    Z = np.stack([np.bincount(rng.choice(n, n_cal, replace=True), minlength=n) for _ in range(DRAWS)]).astype(np.float32)
    res = {"n_pool": n, "n_cal": n_cal, "k": k, "P": P, "R2": r2, "grid_error_max": gerr[0], "grid_error_checks": gerr[1]}
    cont = {"box": box_containment(name, D, E, S), "mbox": extra["mbox"][2], "cbox": extra["cbox"][2]}
    allarms = dict(losses); allarms["mbox"] = extra["mbox"][:2]; allarms["cbox"] = extra["cbox"][:2]
    counts = lambda A: np.rint(Z @ A.transpose(1, 0, 2).reshape(n, G * P).astype(np.float32)).astype(int).reshape(DRAWS, G, P)  # noqa: E731
    nmin = math.ceil(math.log(DELTA) / math.log(1 - alpha))
    trl, _ = t1.arm_losses(Dtr, S)
    for a, (W, C) in allarms.items():
        R, Cp = W.mean(1), C.mean(1)
        Ec = counts(W)
        sel, m = walk_metrics(R, Cp, Ec, ub, alpha, P)
        if a in cont:
            ct = cont[a]
            cv = ct[np.maximum(sel, 0), np.arange(P)[None, :]]
            m["containment"] = float(cv[sel >= 0].mean()) if (sel >= 0).any() else None
        if a in SEL_ARMS:
            Ssel = np.where(Cp > 0, R / np.maximum(Cp, 1e-12), 0.0)
            vS = (sel >= 0) & (Ssel[np.maximum(sel, 0), np.arange(P)[None, :]] > alpha)
            m["joint_walk_selective_viol_max"] = float(vS.mean(0).max())
            Nc = counts(C)
            ubS = np.where(Ec >= Nc, 1.0, beta_dist.ppf(1 - DELTA, Ec + 1, np.maximum(Nc - Ec, 1)))
            failS = ubS > alpha
            ctr_frac = trl[a][1].mean(1)                                    # (G, P) training certified fraction
            okstart = ctr_frac * n_cal >= 2 * nmin
            g0 = np.where(okstart.any(0), okstart.argmax(0), -1)
            selS = np.full((DRAWS, P), -1)
            for p in range(P):
                if g0[p] < 0:
                    continue
                f = failS[:, g0[p]:, p]
                first = np.where(f.any(1), f.argmax(1), G - g0[p])
                selS[:, p] = np.where(first > 0, g0[p] + first - 1, -1)
            covS = np.where(selS >= 0, Cp[np.maximum(selS, 0), np.arange(P)[None, :]], 0.0)
            vioS = (selS >= 0) & (Ssel[np.maximum(selS, 0), np.arange(P)[None, :]] > alpha)
            vioSR = (selS >= 0) & (R[np.maximum(selS, 0), np.arange(P)[None, :]] > alpha)
            m["selective_walk"] = {"cert": float(covS.mean()), "selective_viol_max": float(vioS.mean(0).max()),
                                   "selective_viol_mean": float(vioS.mean()), "joint_viol_max": float(vioSR.mean(0).max()),
                                   "abstain": float((selS < 0).mean()), "start_index": g0.tolist()}
        res[a] = m
    return res


def main() -> int:
    global DRAWS, EXACT_BP
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["primary", "canonical"], default="primary")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--exact-bp", action="store_true", help="exact breakpoint bounds for the conditional box (amendment)")
    args = ap.parse_args()
    EXACT_BP = args.exact_bp
    DRAWS = args.draws; t1.DRAWS = args.draws
    names = args.datasets or (t1.PRIMARY if args.set == "primary" else t1.CANONICAL)
    out_p = Path(args.out) if args.out else Path(__file__).parent / f"e14_{args.set}.json"
    stored = json.loads((ROOT / f"research/breakthrough/t1/t1_{args.set}.json").read_text())
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for name in names:
        D = t1.load(name)
        E = extras(name)
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        E["Xtrain_q"] = info.X_train.float().numpy()               # the box's quantiles (dec.prep uses all training records)
        ftr = D["bias"] + E["ctr"].sum(1)
        Dtr = dict(D, c=E["ctr"], ref=(ftr > 0).astype(int))
        seen, first = set(), True
        for rate in t1.RATES:
            k = n_missing(D["d"], rate)
            for alpha in t1.ALPHAS:
                key = f"k{k}_a{alpha:.2f}"
                if (k, alpha) in seen or key in res.get(name, {}):
                    continue
                seen.add((k, alpha))
                r = run_cell(name, D, Dtr, E, k, alpha, np.random.RandomState(12345 + 100 * k + int(1000 * alpha)), first)
                if r is None:
                    continue
                first = False
                st = stored.get(name, {}).get(key)
                r["reproduction"] = bool(st) and all(r[a]["cert"] == st[a]["cert"] and r[a]["viol_max"] == st[a]["viol_max"]
                                                     for a in ("box", "cmean", "cavg", "cond"))
                res.setdefault(name, {})[key] = r
                out_p.write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name:14s} {key:10s} repro={r['reproduction']} gerr={r['grid_error_max']:.2e} | "
                      + " ".join(f"{a}={100 * r[a]['cert']:5.1f}({100 * r[a]['viol_max']:4.1f})" for a in ["box", "mbox", "cbox", "cond", "cavg"])
                      + " | S: " + " ".join(f"{a}={100 * r[a]['selective_walk']['cert']:5.1f}({100 * r[a]['selective_walk']['selective_viol_max']:4.1f})" for a in SEL_ARMS),
                      flush=True)
    print(f"saved -> {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
