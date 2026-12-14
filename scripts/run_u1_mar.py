"""Pattern-conditional calibration when values are missing at random (MAR).

Protocol and decision rules: results/protocol_mar.json, committed before this
script was first run on real data.

Under MCAR the test pattern m can be applied to every complete calibration record.
Under MAR two things break: the records that are complete are a selected
subpopulation, and the instances that show pattern m differ from them. If the
mechanism depends only on values that pattern m observes (so that
p(x_mis | x_obs, M = m) = p(x_mis | x_obs, M = complete), the available-case
missing-values restriction), the population of pattern m is recovered from the
complete records by the density ratio w_m(x_O) = p(x_O | M = m) / p(x_O | complete).
Rejection sampling -- keep complete record i with probability w_m(x_i) / B_m --
turns the complete records into an i.i.d. sample from that population (Park et al.,
2022, for covariate shift), so the walk and its Clopper-Pearson bound apply
unchanged to the kept records.

Mechanism (simulated on complete data). Two "driver" features, the two with the
largest training spread of f_j, are always observed; the others form three panels.
Seven patterns: complete, each panel missing, each pair of panels missing, with
    logit_m(x) = b_m + gamma * (s_m z_1 + t_m z_2),   z_k = tanh((x_k - med_k)/scale_k),
fixed signs (s_m, t_m) and base rates 0.40 / 0.12 / 0.08 at z = 0. The mechanism
depends only on the drivers, which every pattern observes, so it is MAR and satisfies
the restriction above. The true acceptance probability is then
    w_m / B_m = exp(gamma (s_m z_1 + t_m z_2 - |s_m| - |t_m|)).

Arms, each per pattern on the complete records of a calibration half:
  naive      apply m to every complete record (the MCAR procedure);
  oracle     rejection sampling with the true ratio;
  estimated  rejection sampling with a ratio estimated on the TRAINING split by
             logistic regression of "pattern m vs complete" on x_O (all features
             pattern m observes; the estimator is not told only drivers matter),
             B_m = the largest estimated ratio on training records;
  marginal   one walk, each complete record under a pattern drawn from the
             calibration half's pattern frequencies (the marginal MCAR procedure).

Validity is measured against the truth: the held-out pool is the population, the
pattern-m population is the pool weighted by pi_m(x), and each of `draws` redraws
resamples the calibration half, the masks and the acceptance coins.

Usage:
    python3 -u scripts/run_u1_mar.py [--draws 1000] [--smoke]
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

_spec = importlib.util.spec_from_file_location("pat", Path(__file__).parent / "run_u1_pattern.py")
pat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pat)
dec = pat.dec

PROTO = json.loads(Path("results/protocol_mar.json").read_text())["part_A_mar"]
SIGNS = [(0, 0), (1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (0, 1)]   # complete, 3 single, 3 double
BASE = [0.40, 0.12, 0.12, 0.12, 0.08, 0.08, 0.08]


def mechanism(P, Xtr_med, Xtr_scale):
    d = P["d"]
    drivers = list(np.argsort(-P["sd"])[:2])
    rest = [j for j in range(d) if j not in drivers]
    panels = [list(a) for a in np.array_split(np.array(rest), 3)]
    pats = [[], panels[0], panels[1], panels[2], panels[0] + panels[1],
            panels[0] + panels[2], panels[1] + panels[2]]
    pats = [sorted(int(j) for j in p) for p in pats]

    def z(X):
        return np.tanh((X[:, drivers] - Xtr_med[drivers]) / Xtr_scale[drivers])

    def logits(X, gamma):
        Z = z(X)
        return np.stack([np.log(BASE[m]) + gamma * (s * Z[:, 0] + t * Z[:, 1])
                         for m, (s, t) in enumerate(SIGNS)], axis=1)

    def probs(X, gamma):
        L = logits(X, gamma)
        L -= L.max(1, keepdims=True)
        E = np.exp(L)
        return E / E.sum(1, keepdims=True)

    def accept_true(X, m, gamma):
        s, t = SIGNS[m]
        Z = z(X)
        return np.exp(gamma * (s * Z[:, 0] + t * Z[:, 1] - abs(s) - abs(t)))

    return drivers, pats, probs, accept_true


def fit_estimated(Xtr, pats, probs, gamma, rng, clip_q=None):
    """Per pattern: logistic regression of 'pattern m' vs 'complete' on x_O, fitted on
    the training split with masks drawn from the mechanism. Returns acceptance fns."""
    Pm = probs(Xtr, gamma)
    M = np.minimum((rng.random_sample(len(Xtr))[:, None] > np.cumsum(Pm, 1)).sum(1), len(pats) - 1)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    out = {}
    for m in range(1, len(pats)):
        obs = [j for j in range(Xtr.shape[1]) if j not in pats[m]]
        sel = (M == m) | (M == 0)
        Xs = (Xtr[sel][:, obs] - mu[obs]) / sd[obs]
        clf = LogisticRegression(max_iter=2000).fit(Xs, (M[sel] == m).astype(int))
        odds_tr = np.exp(clf.decision_function(Xs))
        # pre-registered: B = largest training ratio; exploratory --est-clip: a quantile
        B = float(odds_tr.max() if clip_q is None else np.quantile(odds_tr, clip_q))
        out[m] = (lambda X, clf=clf, obs=obs, B=B:
                  np.minimum(1.0, np.exp(clf.decision_function((X[:, obs] - mu[obs]) / sd[obs])) / B))
    return out


def run(P, Xtr, gamma, alpha, draws, seed, clip_q=None):
    d, X, n = P["d"], P["Xte"], len(P["Xte"])
    med, scale = P["med"], P["scale"]
    drivers, pats, probs, accept_true = mechanism(P, med, scale)
    rng = np.random.RandomState(seed)
    est = fit_estimated(Xtr, pats, probs, gamma, np.random.RandomState(seed + 1), clip_q)
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    G, K = len(pat.TAUS), len(pats)
    S = np.zeros((K, d))
    for m, p in enumerate(pats):
        S[m, p] = 1.0
    W = np.zeros((G, n, K), dtype=np.float32)      # wrong certificate of record i under pattern m
    Cc = np.zeros((G, n, K), dtype=np.float32)     # any certificate
    for gi, t in enumerate(pat.TAUS):
        lo = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 0]) @ S.T
        hi = full[:, None] - (P["c_te"] - P["qb"][t][None, :, 1]) @ S.T
        one, zero = lo > 0, hi < 0
        Cc[gi] = one | zero
        W[gi] = (one | zero) & (one.astype(int) != ref[:, None])
    Pi = probs(X, gamma)                                          # (n, K)
    R_true = np.einsum("gnk,nk->gk", W, Pi) / Pi.sum(0)           # pattern-m population risk
    cov_w = Pi[:, 1:] / Pi[:, 1:].sum()                           # test distribution over incomplete
    acc_true = np.stack([accept_true(X, m, gamma) for m in range(K)], 1)
    acc_est = np.stack([np.ones(n)] + [est[m](X) for m in range(1, K)], 1)
    n_half = n // 2
    arms = ["naive", "oracle", "estimated"]
    viol = {a: np.zeros(K) for a in arms}
    abst = {a: np.zeros(K) for a in arms}
    cov = {a: [] for a in arms + ["marginal"]}
    marg_over, marg_R_viol, n_used = [], 0, {a: [] for a in arms}
    for b in range(draws):
        cal = rng.permutation(n)[:n_half]
        Mcal = np.minimum((rng.random_sample(len(cal))[:, None] > np.cumsum(Pi[cal], 1)).sum(1), K - 1)
        cc = cal[Mcal == 0]                                        # complete cases
        coins = rng.random_sample((len(cc), K))
        sel_by_arm = {}
        for a in arms:
            if a == "naive":
                keep = np.ones((len(cc), K), bool)
            else:
                A = acc_true if a == "oracle" else acc_est
                keep = coins < A[cc]
            sel = np.full(K, -1)
            for m in range(1, K):
                rows = cc[keep[:, m]]
                n_used[a].append(len(rows))
                if len(rows) == 0:
                    continue
                ub = pat.cp_upper_table(len(rows), PROTO["delta"])
                e = W[:, rows, m].sum(1).astype(int)
                sel[m] = pat.first_pass_index(e[:, None], ub, alpha)[0]
            sel_by_arm[a] = sel
            c = 0.0
            for m in range(1, K):
                if sel[m] < 0:
                    abst[a][m] += 1
                    continue
                if R_true[sel[m], m] > alpha:
                    viol[a][m] += 1
                c += float((Cc[sel[m], :, m] * cov_w[:, m - 1]).sum())
            cov[a].append(c)
        # marginal (MCAR) walk on complete cases, patterns from calibration frequencies
        freq = np.bincount(Mcal, minlength=K)[1:].astype(float)
        if freq.sum() > 0 and len(cc) > 0:
            mm = 1 + rng.choice(K - 1, size=len(cc), p=freq / freq.sum())
            ub = pat.cp_upper_table(len(cc), PROTO["delta"])
            e = W[:, cc, mm].sum(1).astype(int)
            s = pat.first_pass_index(e[:, None], ub, alpha)[0]
            if s >= 0:
                marg_over.append(float((R_true[s, 1:] > alpha).mean()))
                R_marg = float((R_true[s, 1:] * (Pi[:, 1:].sum(0) / Pi[:, 1:].sum())).sum())
                marg_R_viol += int(R_marg > alpha)
                cov["marginal"].append(float(sum((Cc[s, :, m] * cov_w[:, m - 1]).sum() for m in range(1, K))))
            else:
                cov["marginal"].append(0.0)
    res = {"drivers": [int(j) for j in drivers], "patterns": pats, "n_pool": n, "draws": draws,
           "pattern_probs": Pi.mean(0).round(4).tolist()}
    for a in arms:
        vr = viol[a][1:] / draws
        res[a] = {"violation_rate_per_pattern": vr.tolist(), "violation_rate_max": float(vr.max()),
                  "violation_rate_mean": float(vr.mean()),
                  "abstain_rate_mean": float((abst[a][1:] / draws).mean()),
                  "coverage": float(np.mean(cov[a])), "records_used_mean": float(np.mean(n_used[a]))}
    res["marginal"] = {"frac_patterns_truly_over_mean": float(np.mean(marg_over)) if marg_over else None,
                       "marginal_risk_violation_rate": marg_R_viol / draws,
                       "coverage": float(np.mean(cov["marginal"]))}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=PROTO["draws"])
    ap.add_argument("--datasets", nargs="+", default=PROTO["datasets"])
    ap.add_argument("--ckpt-dir", default="models")
    ap.add_argument("--out", default="results/confirmatory/u1_mar.json")
    ap.add_argument("--smoke", action="store_true", help="3 draws, one cell, print nothing but 'ok'")
    ap.add_argument("--est-clip", type=float, default=None,
                    help="EXPLORATORY (not pre-registered): B for the estimated ratio = this "
                         "quantile of training ratios instead of their maximum")
    args = ap.parse_args()
    dec.CKPT_DIR = args.ckpt_dir
    out = Path(args.out)
    res = json.loads(out.read_text()) if out.exists() and not args.smoke else \
        {"_protocol": "results/protocol_mar.json", "_est_clip": args.est_clip, "datasets": {}}
    for name in args.datasets:
        P = None
        for gamma in PROTO["gammas"]:
            for alpha in PROTO["alphas"]:
                key = f"g{gamma:.1f}_a{alpha:.2f}"
                if key in res["datasets"].get(name, {}):
                    continue
                if P is None:
                    P = dec.prep(name)
                    Xtr = DATASET_LOADERS[name](test_size=0.2, random_state=42).X_train.float().numpy()
                r = run(P, Xtr, gamma, alpha, 3 if args.smoke else args.draws, PROTO["seed"], args.est_clip)
                if args.smoke:
                    print("ok"); return 0
                res["datasets"].setdefault(name, {})[key] = r
                out.write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name:15s} gamma={gamma:.1f} a={alpha:.2f} | viol max naive "
                      f"{100 * r['naive']['violation_rate_max']:5.1f}% oracle {100 * r['oracle']['violation_rate_max']:5.1f}% "
                      f"est {100 * r['estimated']['violation_rate_max']:5.1f}% | cov naive {100 * r['naive']['coverage']:5.1f} "
                      f"oracle {100 * r['oracle']['coverage']:5.1f} est {100 * r['estimated']['coverage']:5.1f} "
                      f"marg {100 * r['marginal']['coverage']:5.1f}", flush=True)
    primary(res)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {out}")
    return 0


def primary(res):
    thr = PROTO["decision_rules"]
    feas = {}
    for name, cells in res["datasets"].items():
        c = cells.get(f"g{PROTO['primary_gamma']:.1f}_a{PROTO['primary_alpha']:.2f}")
        if c is None:
            continue
        # feasible: every arm selects something for every pattern in most draws
        if all(c[a]["abstain_rate_mean"] <= 0.5 for a in ("naive", "oracle", "estimated")):
            feas[name] = c
    p1 = bool(feas) and all(c["oracle"]["violation_rate_max"] <= thr["P1_oracle_max"] for c in feas.values())
    n_naive_fail = sum(c["naive"]["violation_rate_max"] > thr["P2_naive_fail"] for c in feas.values())
    p2 = bool(feas) and n_naive_fail >= len(feas) / 2
    p3 = bool(feas) and all(c["estimated"]["violation_rate_max"] <= thr["P3_est_max"] for c in feas.values()) and \
        float(np.mean([c["estimated"]["violation_rate_mean"] for c in feas.values()])) <= thr["P3_est_mean"]
    res["_primary"] = {"feasible": list(feas), "P1_oracle_valid": p1, "P2_naive_fails": p2,
                       "naive_failing_datasets": int(n_naive_fail), "P3_estimated_valid": p3}
    print("PRIMARY:", json.dumps(res["_primary"]))


if __name__ == "__main__":
    sys.exit(main())
