"""Round 16 (protocol_r16.json): a learned plug-in of the coverage-optimal rule.

The T1 resampling design (research/breakthrough/t1/run_t1.py) is reused read-only. The new
arm estimates eta(x_O) = Pr(yhat = 1 | x_O) with a gradient-boosted classifier trained on
masked training records (NaN for hidden features) and certifies argmax when
min(eta, 1 - eta) <= t. The T1 arms cmean, cavg and cond are recomputed in the same run.

Usage: python3 -u research/r16/run_r16.py --set primary [--datasets ...] [--out ...]
       python3 research/r16/run_r16.py --evaluate      (applies the frozen rules)
Output: research/r16/parts/r16_{set}_{dataset}.json, research/r16/r16_decisions.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

H = Path(__file__).parent
ROOT = H.parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("t1", ROOT / "research/breakthrough/t1/run_t1.py")
t1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(t1)
_spec = importlib.util.spec_from_file_location("e14", ROOT / "research/r15/run_e14.py")
e14 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(e14)
from src.data import DATASET_LOADERS  # noqa: E402
from src.protocol_sampling import n_missing  # noqa: E402

PROTO = json.loads((H / "protocol_r16.json").read_text())
pat = t1.pat
DELTA, G, DRAWS = t1.DELTA, t1.G, t1.DRAWS
LIM = 0.0707
TS = np.linspace(0.0, 0.5, G)                 # most conservative (t = 0) first
REPS, CAP = 5, 100_000


def train_eta(Xtr, yhat_tr, d, k):
    rs = np.random.RandomState(55_000 + k)
    X = np.repeat(Xtr, REPS, 0).astype(np.float64)
    y = np.repeat(yhat_tr, REPS, 0)
    for i in range(len(X)):
        X[i, rs.choice(d, k, replace=False)] = np.nan
    if len(X) > CAP:
        keep = np.random.RandomState(0).choice(len(X), CAP, replace=False)
        X, y = X[keep], y[keep]
    ho = np.random.RandomState(1).rand(len(X)) < 0.2
    clf = HistGradientBoostingClassifier(random_state=0).fit(X[~ho], y[~ho])
    p = np.clip(clf.predict_proba(X[ho])[:, 1], 1e-12, 1 - 1e-12)
    diag = {"holdout_logloss": float(-np.mean(y[ho] * np.log(p) + (1 - y[ho]) * np.log(1 - p))),
            "holdout_acc": float(np.mean((p >= 0.5) == y[ho])), "rows": int(len(X))}
    return clf, diag


def learned_losses(clf, Xpool, ref, S):
    n, P = len(Xpool), len(S)
    W = np.zeros((G, n, P), bool); C = np.zeros((G, n, P), bool)
    for p in range(P):
        Xm = Xpool.astype(np.float64).copy()
        Xm[:, S[p].astype(bool)] = np.nan
        eta = clf.predict_proba(Xm)[:, 1]
        lab = (eta >= 0.5).astype(int)
        r = np.minimum(eta, 1 - eta)
        for g, t in enumerate(TS):
            cert = r <= t
            C[g, :, p] = cert
            W[g, :, p] = cert & (lab != ref)
    return W, C


def run_cell(D, E, Xtr, yhat_tr, k, alpha, rng):
    n = len(D["c"]); n_cal = n // 2
    ub = pat.cp_upper_table(n_cal, DELTA)
    if ub[0] > alpha:
        return None
    S = pat.sample_patterns(np.random.RandomState(700_000 + k), D["d"], k)[:t1.N_PAT].astype(np.float64)
    P = len(S)
    losses, _ = t1.arm_losses(D, S)
    clf, diag = train_eta(Xtr, yhat_tr, D["d"], k)
    losses = {a: losses[a] for a in ("cmean", "cavg", "cond")}
    losses["learned"] = learned_losses(clf, E["Xpool"], D["ref"], S)
    Z = np.stack([np.bincount(rng.choice(n, n_cal, replace=True), minlength=n) for _ in range(DRAWS)]).astype(np.float32)
    res = {"n_pool": n, "n_cal": n_cal, "k": k, "P": P, "eta_model": diag}
    for a, (W, C) in losses.items():
        R, Cp = W.mean(1), C.mean(1)
        Ec = np.rint(Z @ W.transpose(1, 0, 2).reshape(n, G * P).astype(np.float32)).astype(int).reshape(DRAWS, G, P)
        _, m = e14.walk_metrics(R, Cp, Ec, ub, alpha, P)
        res[a] = m
    return res


def evaluate():
    out = {}
    for set_ in ("primary", "canonical"):
        r = {}
        for f in sorted((H / "parts").glob(f"r16_{set_}_*.json")):
            r.update(json.loads(f.read_text()))
        if not r:
            continue
        stored = json.loads((ROOT / f"research/breakthrough/t1/t1_{set_}.json").read_text())
        repro = all(abs(c[a]["cert"] - stored[n][k][a]["cert"]) < 1e-12 and c[a]["viol_max"] == stored[n][k][a]["viol_max"]
                    and c[a]["abstain"] == stored[n][k][a]["abstain"]
                    for n in r for k, c in r[n].items() for a in ("cmean", "cavg", "cond"))
        gain = {n: 100 * float(np.mean([c["learned"]["cert"] - max(c[a]["cert"] for a in ("cmean", "cavg", "cond"))
                                         for c in r[n].values()])) for n in r}
        rows = {n: {a: 100 * float(np.mean([c[a]["cert"] for c in r[n].values()])) for a in ("learned", "cmean", "cavg", "cond")}
                | {"learned_viol_max": 100 * max(c["learned"]["viol_max"] for c in r[n].values())} for n in r}
        o = {"gain_per_dataset": gain, "gain_mean": float(np.mean(list(gain.values()))), "rows": rows, "reproduction": repro,
             "learned_valid_all": all(c["learned"]["viol_max"] <= LIM for n in r for c in r[n].values())}
        if set_ == "primary":
            P4 = PROTO["datasets_primary"]
            if all(n in r for n in P4):
                gm = float(np.mean([gain[n] for n in P4]))
                o.update({"L1": gm >= -1.0, "L2": gm >= 1.0 and sum(gain[n] > 0 for n in P4) >= 3,
                          "V": all(c["learned"]["viol_max"] <= LIM for n in P4 for c in r[n].values())})
        out[set_] = o
    (H / "r16_decisions.json").write_text(json.dumps(out, indent=1) + "\n")
    for s_, o in out.items():
        print(s_, {k: v for k, v in o.items() if not isinstance(v, dict)})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["primary", "canonical"], default="primary")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    if args.evaluate:
        return evaluate()
    names = args.datasets or (t1.PRIMARY if args.set == "primary" else t1.CANONICAL)
    for name in names:
        out_p = Path(args.out) if args.out else H / "parts" / f"r16_{args.set}_{name}.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        res = json.loads(out_p.read_text()) if out_p.exists() else {}
        D = t1.load(name)
        E = e14.extras(name)
        Xtr = E["Xtr_sub"]
        ftr = D["bias"] + E["ctr"].sum(1)
        yhat_tr = (ftr > 0).astype(int)
        seen = set()
        for rate in t1.RATES:
            k = n_missing(D["d"], rate)
            for alpha in t1.ALPHAS:
                key = f"k{k}_a{alpha:.2f}"
                if (k, alpha) in seen or key in res.get(name, {}):
                    continue
                seen.add((k, alpha))
                r = run_cell(D, E, Xtr, yhat_tr, k, alpha, np.random.RandomState(12345 + 100 * k + int(1000 * alpha)))
                if r is None:
                    continue
                res.setdefault(name, {})[key] = r
                out_p.write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name:14s} {key:10s} | " + " ".join(f"{a}={100 * r[a]['cert']:5.1f}({100 * r[a]['viol_max']:4.1f})"
                                                       for a in ("learned", "cmean", "cavg", "cond"))
                      + f" | eta acc {r['eta_model']['holdout_acc']:.3f}", flush=True)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
