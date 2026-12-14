"""MAR experiment, corrected design (review), with added arms. Exploratory.

Differences from the pre-registered run (scripts/run_u1_mar.py, results/u1_mar.json):
  * calibration halves are drawn WITH replacement from the pool, so calibration
    records are i.i.d. from the population whose risks define the truth (the
    pre-registered run drew without replacement, which shrinks violation rates);
  * the true-ratio bound B_m is the largest ratio in the population (the pool),
    not the unattainable supremum of the tanh parametrisation, which discarded
    records needlessly;
  * shift strengths gamma in {0.5, 1.0, 1.5};
  * the estimated ratio is used with its bound at the maximum and at the 99th,
    95th and 90th training percentiles, and the exact total variation between the
    law of a kept record and the pattern-m population is computed for each;
  * a weighted conformal-risk-control arm (all complete records weighted by the true
    ratio, test weight bounded by B_m) that controls risk in expectation only;
  * a weighted empirical-Bernstein arm (all complete records, true ratio normalised to
    mean one over complete records): a high-probability bound that discards nothing;
  * per-pattern abstention rates and violation rates conditional on a selection;
  * optional --violate eta: pattern m's logit also depends on a feature that m hides,
    so CCMV fails; the "true" arm then uses the drivers-only ratio (misspecified).
  * optional --mechanism (added after a second review round; exploratory):
      ccmv_mnar   pattern m's log-odds against the complete pattern depend on one
                  feature that m OBSERVES but another pattern hides (softmax). CCMV holds
                  by construction, but Pr(M = m | x) depends, through the normalisation,
                  on features m hides: missing not at random. The ratio pi_m / pi_0 is a
                  function of x_O(m), so the "true" arm is valid.
      mar_noccmv  Pr(M = m | x) = pi_m (1 + lam z_f(m)) / (1 + lam) for incomplete m, with
                  f(m) observed under m, and the complete pattern takes the rest. Each
                  pattern's probability depends only on what it observes (MAR), but the
                  complete pattern's does not, so the odds depend on hidden features and
                  CCMV fails. lam = gamma / 1.5. The "true" arm uses pi_m / pi_0 of the
                  full record: computable only because the simulation knows the
                  mechanism, not identifiable from observed data.

Usage:
    python3 -u scripts/run_u1_mar_v2.py [--draws 1000] [--violate 1.0 --out ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DATASET_LOADERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("mar", Path(__file__).parent / "run_u1_mar.py")
mar = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mar)
pat, dec = mar.pat, mar.dec
SIGNS, BASE = mar.SIGNS, mar.BASE
DELTA = 0.05
CLIPS = [None, 0.99, 0.95, 0.90]


N_BINS = 10
DELTA_W = 0.025          # budget for the ratio intervals; the walk then runs at DELTA - DELTA_W


def fit_binned(Xtr, pats, probs, gamma, seed):
    """Computable variant (Prop. ccmv(iii)): per pattern, bin the logistic score of
    'pattern m vs complete' into N_BINS training-quantile bins, and bound the per-bin
    ratio omega_b = p_m(b)/p_0(b) above by Clopper-Pearson intervals fitted on the
    training split (Bonferroni over 3 * N_BINS one-sided bounds at DELTA_W). Returns,
    per pattern, the acceptance function omega_bar(b(x))/max_b omega_bar and the
    level factor c_hat >= E_0[omega_bar], so the walk runs at alpha / c_hat."""
    from scipy.stats import beta as _beta
    rng = np.random.RandomState(seed)
    Pm = probs(Xtr, gamma)
    M = np.minimum((rng.random_sample(len(Xtr))[:, None] > np.cumsum(Pm, 1)).sum(1), len(pats) - 1)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    eps = DELTA_W / (3 * N_BINS)
    up = lambda k, n: 1.0 if k >= n else float(_beta.ppf(1 - eps, k + 1, n - k))
    lo = lambda k, n: 0.0 if k == 0 else float(_beta.ppf(eps, k, n - k + 1))
    out = {}
    for m in range(1, len(pats)):
        obs = [j for j in range(Xtr.shape[1]) if j not in pats[m]]
        sel = (M == m) | (M == 0)
        Xs = (Xtr[sel][:, obs] - mu[obs]) / sd[obs]
        yb = (M[sel] == m).astype(int)
        clf = LogisticRegression(max_iter=2000).fit(Xs, yb)
        sc = clf.decision_function(Xs)
        # unique edges: scores with many ties used to produce empty bins, whose zero
        # lower bound was capped at 1e6 and blew c_hat up (an audit's finding)
        edges = np.unique(np.quantile(sc[yb == 0], np.linspace(0, 1, N_BINS + 1)[1:-1]))
        nb = len(edges) + 1
        b = np.searchsorted(edges, sc)
        n1, n0 = int(yb.sum()), int((1 - yb).sum())
        k1 = np.bincount(b[yb == 1], minlength=nb); k0 = np.bincount(b[yb == 0], minlength=nb)
        om = np.array([0.0 if k0[j] == 0 and k1[j] == 0 else
                       (np.inf if lo(k0[j], n0) == 0 else up(k1[j], n1) / lo(k0[j], n0)) for j in range(nb)])
        if np.isfinite(om).all():
            c_hat = float(sum(up(k0[j], n0) * om[j] for j in range(nb)))
            B = float(om.max())
        else:                       # a bin without complete records but with pattern-m records
            c_hat, B = np.inf, np.inf
        out[m] = (lambda X, clf=clf, obs=obs, edges=edges, om=om, B=B:
                  (np.zeros(len(X)) if not np.isfinite(B) else
                   om[np.searchsorted(edges, clf.decision_function((X[:, obs] - mu[obs]) / sd[obs]))] / B), c_hat)
    return out


def betting_pass(X, a, delta):
    """Waudby-Smith--Ramdas style betting test of H0: E[X] >= a for X in [0, 1], one column
    per grid point (X: n x G). Capital K_t = prod_i (1 + lam_i (a - X_i)) with predictable
    plug-in bets; H0 is rejected (the grid point passes) if max_t K_t >= 1/delta (Ville)."""
    n = X.shape[0]
    i = np.arange(1, n + 1)[:, None]
    cs = np.cumsum(X, 0)
    mu = (0.5 + np.vstack([np.zeros((1, X.shape[1])), cs[:-1]])) / i          # predictable mean
    dev = (X - mu) ** 2
    var = (0.25 + np.vstack([np.zeros((1, X.shape[1])), np.cumsum(dev, 0)[:-1]])) / i
    lam = np.minimum(0.5 / (1 - a), np.sqrt(2 * np.log(1 / delta) / (n * var)))
    logK = np.cumsum(np.log1p(lam * (a - X)), 0)
    return logK.max(0) >= np.log(1 / delta)


def betting_pass_orig(X, a, delta):
    """Almeida et al. (2025), Theorem 8 (WSR p-value) exactly, for losses X in [0, 1]
    (one column per grid point) and threshold a:
        mu_i = (1/2 + sum_{j<=i} X_j) / (1 + i)
        s2_i = (1/4 + sum_{j<=i} (X_j - mu_j)^2) / (1 + i),   s2_0 = 1/4
        nu_i = min(1, sqrt(2 log(1/delta) / (n s2_{i-1})))
        K_i  = prod_{j<=i} (1 - nu_j (X_j - a)),   p = 1 / max_i K_i.
    The grid point passes (H0: risk > a rejected) if p <= delta."""
    n = X.shape[0]
    i = np.arange(1, n + 1)[:, None]
    mu = (0.5 + np.cumsum(X, 0)) / (1 + i)
    s2 = (0.25 + np.cumsum((X - mu) ** 2, 0)) / (1 + i)
    s2_prev = np.vstack([np.full((1, X.shape[1]), 0.25), s2[:-1]])
    nu = np.minimum(1.0, np.sqrt(2 * np.log(1 / delta) / (n * s2_prev)))
    logK = np.cumsum(np.log1p(-nu * (X - a)), 0)
    return logK.max(0) >= np.log(1 / delta)


def clip_name(c):
    return "est_max" if c is None else f"est_q{int(round(100 * c))}"


def run(P, Xtr, gamma, alpha, draws, seed, violate=0.0, panel_seed=None, mechanism="drivers"):
    d, X, n = P["d"], P["Xte"], len(P["Xte"])
    drivers, pats, probs0, _ = mar.mechanism(P, P["med"], P["scale"])
    if panel_seed is not None:        # random panel assignment instead of index order
        rest = [j for j in range(d) if j not in drivers]
        rest = list(np.random.RandomState(panel_seed).permutation(rest))
        pn = [sorted(int(j) for j in a) for a in np.array_split(np.array(rest), 3)]
        pats = [[], pn[0], pn[1], pn[2], sorted(pn[0] + pn[1]), sorted(pn[0] + pn[2]), sorted(pn[1] + pn[2])]
    K = len(pats)
    zt = lambda X_, j: np.tanh((X_[:, j] - P["med"][j]) / P["scale"][j])
    hid = [None] + [pats[m][0] for m in range(1, K)]          # a feature pattern m hides

    # one driving feature per incomplete pattern, from a panel the pattern observes but
    # another pattern hides: P1 <- P2, P2 <- P3, P3 <- P1, P1uP2 <- P3, P1uP3 <- P2, P2uP3 <- P1
    panel = [None, pats[2] if K > 2 else [], pats[3], pats[1], pats[3], pats[2], pats[1]]
    fsel = [None] + [max(panel[m], key=lambda j: P["sd"][j]) for m in range(1, K)]
    fsign = [0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]

    def probs(X_, g):
        if mechanism == "ccmv_mnar":
            L = np.stack([np.log(BASE[m]) + (np.zeros(len(X_)) if m == 0 else g * fsign[m] * zt(X_, fsel[m]))
                          for m in range(K)], 1)
            L -= L.max(1, keepdims=True); E = np.exp(L)
            return E / E.sum(1, keepdims=True)
        if mechanism == "mar_noccmv":
            lam = g / 1.5
            Pm = np.stack([BASE[m] * (1.0 + lam * fsign[m] * zt(X_, fsel[m])) / (1.0 + lam)
                           for m in range(1, K)], 1)
            return np.concatenate([1.0 - Pm.sum(1, keepdims=True), Pm], 1)
        if violate == 0.0:
            return probs0(X_, g)
        Z = np.stack([np.tanh((X_[:, j] - P["med"][j]) / P["scale"][j]) for j in drivers], 1)
        L = np.stack([np.log(BASE[m]) + g * (s * Z[:, 0] + t * Z[:, 1])
                      + (0.0 if m == 0 else violate * zt(X_, hid[m]))
                      for m, (s, t) in enumerate(SIGNS)], 1)
        L -= L.max(1, keepdims=True); E = np.exp(L)
        return E / E.sum(1, keepdims=True)

    rng = np.random.RandomState(seed)
    ests = {c: mar.fit_estimated(Xtr, pats, probs, gamma, np.random.RandomState(seed + 1), c) for c in CLIPS}
    binned = fit_binned(Xtr, pats, probs, gamma, seed + 1)
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    G = len(pat.TAUS)
    S = np.zeros((K, d))
    for m, p in enumerate(pats):
        S[m, p] = 1.0
    W = np.zeros((G, n, K), dtype=np.float32)
    Cc = np.zeros((G, n, K), dtype=np.float32)
    for gi, t in enumerate(pat.TAUS):
        lo = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 0]) @ S.T
        hi = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 1]) @ S.T
        one, zero = lo > 0, hi < 0
        Cc[gi] = one | zero
        W[gi] = (one | zero) & (one.astype(int) != ref[:, None])
    Pi = probs(X, gamma)
    R_true = np.einsum("gnk,nk->gk", W, Pi) / Pi.sum(0)
    cov_w = Pi[:, 1:] / Pi[:, 1:].sum()
    # true ratio pi_m / pi_0 (drivers-only formula when CCMV is violated: misspecified)
    Zd = np.stack([zt(X, j) for j in drivers], 1)
    ratio_true = np.stack([np.ones(n)] + [np.exp(gamma * (SIGNS[m][0] * Zd[:, 0] + SIGNS[m][1] * Zd[:, 1]))
                                          for m in range(1, K)], 1)
    if mechanism != "drivers":        # the mechanism's own ratio pi_m / pi_0 (see docstring)
        ratio_true = Pi / Pi[:, [0]]
    acc = {"true": ratio_true / ratio_true.max(0, keepdims=True)}   # B_m = population maximum
    for c in CLIPS:
        acc[clip_name(c)] = np.stack([np.ones(n)] + [ests[c][m](X) for m in range(1, K)], 1)
    acc["est_bin"] = np.stack([np.ones(n)] + [binned[m][0](X) for m in range(1, K)], 1)
    level = {a: np.full(K, alpha) for a in acc}
    level["est_bin"] = np.array([alpha] + [alpha / binned[m][1] for m in range(1, K)])
    # exact TV between the law of a kept record and the pattern-m population
    tv = {}
    for a, A in acc.items():
        q = Pi[:, [0]] * A; q = q / q.sum(0, keepdims=True)
        p = Pi / Pi.sum(0, keepdims=True)
        tv[a] = (0.5 * np.abs(q - p).sum(0))[1:].tolist()
    arms = ["naive"] + list(acc) + ["wcrc", "web", "wbet", "wbet_orig"]
    # weights normalised so that E_complete[w] = 1: then E_complete[w * loss] = R_m
    p0 = Pi[:, 0] / Pi[:, 0].sum()
    w_norm = ratio_true / (p0[:, None] * ratio_true).sum(0, keepdims=True)
    lg = np.log(2.0 / DELTA)
    viol = {a: np.zeros(K) for a in arms}; abst = {a: np.zeros(K) for a in arms}
    cov = {a: [] for a in arms + ["marginal"]}; kept = {a: [] for a in arms}
    marg_over = []
    n_half = n // 2
    for b in range(draws):
        cal = rng.choice(n, n_half, replace=True)                  # i.i.d. from the pool
        Mcal = np.minimum((rng.random_sample(n_half)[:, None] > np.cumsum(Pi[cal], 1)).sum(1), K - 1)
        cc = cal[Mcal == 0]
        coins = rng.random_sample((len(cc), K))
        for a in arms:
            sel = np.full(K, -1)
            for m in range(1, K):
                if a in ("wbet", "wbet_orig"):
                    # weighted betting test on Z = w * loss scaled to [0, 1] by B;
                    # wbet: our WSR-style variant (stake cap 0.5/(1-a), predictable mean);
                    # wbet_orig: Almeida et al. (2025) Theorem 8 as written
                    if len(cc) < 2:
                        continue
                    w = w_norm[cc, m]; Bw = w_norm[:, m].max()
                    Xz = (W[:, cc, m] * w[None, :]).T / Bw                    # n x G
                    ok = (betting_pass if a == "wbet" else betting_pass_orig)(Xz, alpha / Bw, DELTA)
                    fails = np.where(~ok)[0]
                    sel[m] = (fails[0] if len(fails) else G) - 1
                    kept[a].append(len(cc))
                    continue
                if a == "web":
                    # weighted empirical Bernstein (Maurer and Pontil, 2009) on Z = w * loss in [0, B]
                    if len(cc) < 2:
                        continue
                    w = w_norm[cc, m]; Bw = w_norm[:, m].max(); nn = len(cc)
                    Z = W[:, cc, m] * w[None, :]
                    mu = Z.mean(1); var = Z.var(1, ddof=1)
                    ucb = mu + np.sqrt(2 * var * lg / nn) + 7 * Bw * lg / (3 * (nn - 1))
                    fails = np.where(ucb > alpha)[0]
                    sel[m] = (fails[0] if len(fails) else G) - 1
                    kept[a].append(nn)
                    continue
                if a == "wcrc":
                    w = ratio_true[cc, m]; Bm = ratio_true[:, m].max()
                    if len(cc) == 0:
                        continue
                    e = (W[:, cc, m] * w[None, :]).sum(1)
                    ok = (e + Bm) / (w.sum() + Bm) <= alpha
                    fails = np.where(~ok)[0]
                    sel[m] = (fails[0] if len(fails) else G) - 1
                    kept[a].append(len(cc))
                    continue
                keep = np.ones(len(cc), bool) if a == "naive" else coins[:, m] < acc[a][cc, m]
                rows = cc[keep]
                kept[a].append(len(rows))
                if len(rows) == 0:
                    continue
                if a == "est_bin":   # walk at delta - delta_w and level alpha / c_hat
                    ub = pat.cp_upper_table(len(rows), DELTA - DELTA_W)
                    sel[m] = pat.first_pass_index(W[:, rows, m].sum(1).astype(int)[:, None], ub, level[a][m])[0]
                else:
                    ub = pat.cp_upper_table(len(rows), DELTA)
                    sel[m] = pat.first_pass_index(W[:, rows, m].sum(1).astype(int)[:, None], ub, alpha)[0]
            c = 0.0
            for m in range(1, K):
                if sel[m] < 0:
                    abst[a][m] += 1; continue
                viol[a][m] += R_true[sel[m], m] > alpha
                c += float((Cc[sel[m], :, m] * cov_w[:, m - 1]).sum())
            cov[a].append(c)
        freq = np.bincount(Mcal, minlength=K)[1:].astype(float)
        if freq.sum() > 0 and len(cc) > 0:
            mm = 1 + rng.choice(K - 1, size=len(cc), p=freq / freq.sum())
            ub = pat.cp_upper_table(len(cc), DELTA)
            s = pat.first_pass_index(W[:, cc, mm].sum(1).astype(int)[:, None], ub, alpha)[0]
            if s >= 0:
                marg_over.append(float((R_true[s, 1:] > alpha).mean()))
                cov["marginal"].append(float(sum((Cc[s, :, m] * cov_w[:, m - 1]).sum() for m in range(1, K))))
            else:
                cov["marginal"].append(0.0)
    res = {"n_pool": n, "draws": draws, "pattern_probs": Pi.mean(0).round(4).tolist(),
           "est_bin_c_hat": [float(binned[m][1]) for m in range(1, K)],
           "sampling": "with replacement", "violate": violate, "mechanism": mechanism}
    for a in arms:
        vr = viol[a][1:] / draws
        cond = viol[a][1:] / np.maximum(draws - abst[a][1:], 1)
        res[a] = {"violation_rate_per_pattern": vr.tolist(), "violation_rate_max": float(vr.max()),
                  "conditional_violation_rate_max": float(cond.max()),
                  "abstain_rate_per_pattern": (abst[a][1:] / draws).tolist(),
                  "abstain_rate_mean": float((abst[a][1:] / draws).mean()),
                  "coverage": float(np.mean(cov[a])), "records_used_mean": float(np.mean(kept[a])) if kept[a] else 0.0}
        if a in tv:
            res[a]["tv_per_pattern"] = tv[a]; res[a]["tv_max"] = float(max(tv[a]))
    res["marginal"] = {"frac_patterns_truly_over_mean": float(np.mean(marg_over)) if marg_over else None,
                       "coverage": float(np.mean(cov["marginal"])) if cov["marginal"] else None}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--datasets", nargs="+", default=["phoneme", "spambase", "adult"])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--violate", type=float, default=0.0)
    ap.add_argument("--panel-seed", type=int, default=None)
    ap.add_argument("--mechanism", choices=["drivers", "ccmv_mnar", "mar_noccmv"], default="drivers")
    ap.add_argument("--ckpt-dir", default="models")
    ap.add_argument("--out", default="results/confirmatory/u1_mar_v2.json")
    args = ap.parse_args()
    dec.CKPT_DIR = args.ckpt_dir
    out = Path(args.out)
    import hashlib
    config = {"draws": args.draws, "violate": args.violate, "panel_seed": args.panel_seed,
              "ckpt_dir": args.ckpt_dir, **({"mechanism": args.mechanism} if args.mechanism != "drivers" else {}),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]}
    if out.exists():
        res = json.loads(out.read_text())
        # resuming must not silently reuse cells computed under other settings or code
        if res.get("_config") != config:
            raise SystemExit(f"{out} was produced with config {res.get('_config')}, not {config}; "
                             "refusing to resume -- write to a new --out")
    else:
        res = {"_note": __doc__.strip().splitlines()[0], "_config": config, "datasets": {}}
    for name in args.datasets:
        P = None
        for gamma in args.gammas:
            for alpha in args.alphas:
                key = f"g{gamma:.1f}_a{alpha:.2f}"
                if key in res["datasets"].get(name, {}):
                    continue
                if P is None:
                    P = dec.prep(name)
                    Xtr = DATASET_LOADERS[name](test_size=0.2, random_state=42).X_train.float().numpy()
                r = run(P, Xtr, gamma, alpha, args.draws, 20260928 + int(10 * gamma) + int(1000 * alpha), args.violate,
                        args.panel_seed, args.mechanism)
                res["datasets"].setdefault(name, {})[key] = r
                out.write_text(json.dumps(res, indent=1) + "\n")
                f = lambda a: f"{a}: v{100 * r[a]['violation_rate_max']:4.1f} c{100 * r[a]['coverage']:5.1f}"
                print(f"{name:12s} g={gamma:.1f} a={alpha:.2f} | " + " | ".join(
                    f(a) for a in ["naive", "true", "est_bin", "est_q95", "wbet", "wbet_orig"]) +
                    f" | TV q95 {r['est_q95']['tv_max']:.3f}", flush=True)
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
