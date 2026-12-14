"""Agreement target vs correctness target for per-pattern calibration.

Exploratory; added in a later revision (audits asked why the certificate is calibrated
against the model's own full-information decision rather than the true label). Same
models, splits, MCAR masks and grid as the pattern experiment (run_u1_pattern.py);
the per-pattern walk is run on the complete calibration records with the test
pattern applied, once with the agreement loss
    l_agree = 1{C != abstain and C != yhat(X)}     (the paper's target; label-free)
and once with the correctness loss
    l_true  = 1{C != abstain and C != Y}           (needs labels).
On the evaluation half, each record under its own pattern, we report the certified
fraction, the realised agreement risk, the realised correctness risk, and accuracy on
certified records, for both selections.

Usage: python3 -u scripts/run_u1_correctness_target.py [--rates 0.1 0.3 0.5] [--alphas 0.10 0.05]
Output: results/confirmatory/u1_correctness_target.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.data import DATASET_LOADERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("pat", Path(__file__).parent / "run_u1_pattern.py")
pat = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pat)
dec = pat.dec


def run_cell(P, y, k, alpha, delta, seeds):
    d, n = P["d"], len(P["Xte"])
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    D0 = {t: P["c_te"] - P["qb"][t][None, :, 0] for t in pat.TAUS}
    D1 = {t: P["c_te"] - P["qb"][t][None, :, 1] for t in pat.TAUS}
    keys = ["cov", "risk_agree", "risk_true", "acc_cert", "abstain_patterns"]
    out = {tgt: {k_: [] for k_ in keys} for tgt in ("agree", "true")}
    for seed in seeds:
        cal, ev = make_split(n, seed)
        masks = mask_table(P["Xte"], d, k, seed, "mcar")
        M = np.zeros((n, d))
        for i in range(n):
            M[i, masks[i]] = 1.0
        ub = pat.cp_upper_table(len(cal), delta)
        U, inv = np.unique(M[ev], axis=0, return_inverse=True)
        for tgt, target in (("agree", ref), ("true", y)):
            sel = np.full(len(U), -1)
            alive = np.arange(len(U))
            for gi, t in enumerate(pat.TAUS):
                if len(alive) == 0:
                    break
                lo = full[cal, None] - D0[t][cal] @ U[alive].T
                hi = full[cal, None] - D1[t][cal] @ U[alive].T
                one, zero = lo > 0, hi < 0
                w = (one | zero) & (one.astype(int) != target[cal, None])
                ok = ub[w.sum(0)] <= alpha
                sel[alive[ok]] = gi
                alive = alive[ok]
            per = sel[inv]
            cert = np.zeros(len(ev), bool); lab = np.zeros(len(ev), int)
            for gi in np.unique(per[per >= 0]):
                r = np.where(per == gi)[0]
                t = pat.TAUS[gi]
                lo = full[ev[r]] - (D0[t][ev[r]] * M[ev[r]]).sum(1)
                hi = full[ev[r]] - (D1[t][ev[r]] * M[ev[r]]).sum(1)
                cert[r] = (lo > 0) | (hi < 0); lab[r] = (lo > 0).astype(int)
            o = out[tgt]
            o["cov"].append(cert.mean())
            o["risk_agree"].append((cert & (lab != ref[ev])).mean())
            o["risk_true"].append((cert & (lab != y[ev])).mean())
            if cert.any():
                o["acc_cert"].append((lab[cert] == y[ev][cert]).mean())
            o["abstain_patterns"].append(float((sel < 0).mean()))
    return {tgt: {k_: (float(np.mean(v)) if v else None) for k_, v in o.items()} for tgt, o in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=pat.PROTO["datasets"])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.05])
    ap.add_argument("--out", default="results/confirmatory/u1_correctness_target.json")
    args = ap.parse_args()
    seeds, delta = pat.PROTO["seeds"], pat.PROTO["delta"]
    out = {"_note": __doc__.strip().splitlines()[0], "delta": delta, "seeds": seeds, "datasets": {}}
    if Path(args.out).exists():
        out = json.loads(Path(args.out).read_text())
    for name in args.datasets:
        info = DATASET_LOADERS[name](test_size=0.2, random_state=42)
        y = info.y_test.numpy().astype(int).ravel()
        P = None
        for rate in args.rates:
            k = n_missing(info.num_features, rate)
            for alpha in args.alphas:
                key = f"k{k}_a{alpha:.2f}"
                if key in out["datasets"].get(name, {}):
                    continue
                if P is None:
                    P = dec.prep(name)
                r = run_cell(P, y, k, alpha, delta, seeds)
                out["datasets"].setdefault(name, {})[key] = {"rate": rate, "k": k, "alpha": alpha, **r}
                Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
                f = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"  # noqa: E731
                a, c = r["agree"], r["true"]
                print(f"{name:15s} k={k:2d} a={alpha:.2f} | agree: cov {f(a['cov'])} Ragree {f(a['risk_agree'])} "
                      f"Rtrue {f(a['risk_true'])} | true: cov {f(c['cov'])} Ragree {f(c['risk_agree'])} "
                      f"Rtrue {f(c['risk_true'])}", flush=True)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
