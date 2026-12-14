"""Pattern-conditional risk calibration, against marginal calibration.

Protocol and decision rule: results/protocol_pattern.json, committed before this
script was first run.

Marginal calibration controls the certificate risk averaged over missingness
patterns. Because calibration records are complete and masks are MCAR, any test
pattern m can be applied to every calibration record, and the walk run on those
losses controls R_m, the risk for that pattern (missing-data augmentation). Both
the risk box and the asymmetric set-free margin rule are calibrated both ways.

Per-pattern validity is measured on complete evaluation records: each sampled
pattern is applied to every evaluation record and its realised risk measured. A
pattern is "demonstrably over budget" when the one-sided 95% Clopper-Pearson
lower bound of that risk exceeds alpha, so small evaluation sets cannot produce
the count by noise alone.

All tallies are matrix operations over (records x patterns): for a box with
per-feature bounds B, the lower bound of record r under pattern m is
full_r - sum_{j in m} (f_j(x_rj) - B_j0).

Usage:
    python3 -u scripts/run_u1_pattern.py [--ckpt-dir models/seeds/sK --out ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist, binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol_sampling import make_split, mask_table, n_missing  # noqa: E402
from src.data import DATASET_LOADERS  # noqa: E402

_spec = importlib.util.spec_from_file_location("dec", Path(__file__).parent / "run_u1_decisive.py")
dec = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(dec)

PROTO = json.loads(Path("results/protocol_pattern.json").read_text())
TAUS = [round(float(t), 6) for t in dec.TAU_FREE]
CS = np.linspace(20.0, 0.0, 201)
N_PATTERNS = 50
ARMS = ["box_marg", "box_pc", "asym_marg", "asym_pc"]


def unrank_combination(i, d, k):
    """The i-th k-subset of range(d) in itertools.combinations (lexicographic) order."""
    out, x = [], 0
    for slot in range(k, 0, -1):
        while True:
            c = comb(d - x - 1, slot - 1)       # subsets that start with x here
            if i < c:
                out.append(x); x += 1; break
            i -= c; x += 1
    return out


ENUM_LIMIT = 15_000_000


def sample_patterns(rng, d, k):
    """N_PATTERNS distinct k-subsets drawn uniformly without replacement.

    Up to ENUM_LIMIT subsets this draws ranks exactly as the first version did
    (rng.choice over the enumerated list) and unranks them, so every cell computed
    by that version is reproduced bit for bit -- but without materialising the list,
    which for spambase (C(57,17) ~ 4e13) exhausted memory. Beyond the limit, where no
    cell had been computed, subsets are drawn directly and duplicates rejected.
    """
    N = comb(d, k)
    size = min(N_PATTERNS, N)
    if N <= ENUM_LIMIT:
        picks = [unrank_combination(int(i), d, k) for i in rng.choice(N, size=size, replace=False)]
    else:
        seen, picks = set(), []
        while len(picks) < size:
            s = tuple(sorted(int(v) for v in rng.choice(d, size=k, replace=False)))
            if s not in seen:
                seen.add(s); picks.append(list(s))
    S = np.zeros((size, d))
    for r, s in enumerate(picks):
        S[r, s] = 1.0
    return S


def cp_upper_table(n, delta):
    e = np.arange(n + 1)
    ub = np.where(e >= n, 1.0, beta_dist.ppf(1 - delta, np.minimum(e + 1, n), np.maximum(n - e, 1)))
    ub[n] = 1.0
    return ub


def cp_lower(e, n, conf=0.95):
    return 0.0 if e == 0 else float(beta_dist.ppf(1 - conf, e, n - e + 1))


def first_pass_index(E, ub, alpha):
    """E: (G, P) error counts along the grid. Returns, per column, the last index
    of the passing prefix, or -1 if the first grid point already fails."""
    ok = ub[E] <= alpha
    fail = ~ok
    first_fail = np.where(fail.any(0), fail.argmax(0), E.shape[0])
    return first_fail - 1


def run_cell(P, k, alpha, delta, seeds):
    d, Xte, n = P["d"], P["Xte"], len(P["Xte"])
    full = P["bias"] + P["c_te"].sum(1)
    ref = P["ref"]
    D0 = {t: P["c_te"] - P["qb"][t][None, :, 0] for t in TAUS}     # f_j(x) - lower extreme
    D1 = {t: P["c_te"] - P["qb"][t][None, :, 1] for t in TAUS}     # f_j(x) - upper extreme
    Dm = P["c_te"] - P["c_med"][None, :]                            # f_j(x) - f_j(median)
    wlo = P["c_med"] - P["q10c"]
    whi = P["q90c"] - P["c_med"]
    out = {a: {"cov": [], "feasible": 0, "over": [], "over_real": [], "maxr": []} for a in ARMS}
    for seed in seeds:
        cal, ev = make_split(n, seed)
        masks = mask_table(Xte, d, k, seed, "mcar")
        M = np.zeros((n, d))
        for i in range(n):
            M[i, masks[i]] = 1.0
        rng = np.random.RandomState(900_000 + 1000 * seed + k)
        S = sample_patterns(rng, d, k)
        # patterns to calibrate for: the evaluation records' own + the sampled ones
        Pev = M[ev]
        U, inv = np.unique(np.vstack([Pev, S]), axis=0, return_inverse=True)
        inv_ev, inv_s = inv[:len(ev)], inv[len(ev):]
        ub = cp_upper_table(len(cal), delta)

        def box_err(rows, Pm, t):
            lo = full[rows, None] - D0[t][rows] @ Pm.T
            hi = full[rows, None] - D1[t][rows] @ Pm.T
            one, zero = lo > 0, hi < 0
            cert = one | zero
            return cert, cert & (one.astype(int) != ref[rows, None])

        def asym_err(rows, Pm, c):
            xh = full[rows, None] - Dm[rows] @ Pm.T
            one = (xh - c * (Pm @ wlo)[None, :]) > 0
            zero = (xh + c * (Pm @ whi)[None, :]) < 0
            cert = one | zero
            return cert, cert & (one.astype(int) != ref[rows, None])

        def rowwise(rows, Pm, err_fn, g):
            """Each row under its OWN pattern (Pm[i] for rows[i]). Computed directly:
            building the (rows x rows) tally and taking its diagonal was quadratic."""
            if err_fn is box_err:
                lo = full[rows] - (D0[g][rows] * Pm).sum(1)
                hi = full[rows] - (D1[g][rows] * Pm).sum(1)
            else:
                xh = full[rows] - (Dm[rows] * Pm).sum(1)
                lo = xh - g * (Pm @ wlo)
                hi = xh + g * (Pm @ whi)
            one, zero = lo > 0, hi < 0
            cert = one | zero
            return cert, cert & (one.astype(int) != ref[rows])

        for kind, grid, err_fn in (("box", TAUS, box_err), ("asym", list(CS), asym_err)):
            # ---- marginal: one selection, each calibration record under its own mask
            s_m = None
            for gi, g in enumerate(grid):
                _, w = rowwise(cal, M[cal], err_fn, g)
                if ub[int(w.sum())] <= alpha:
                    s_m = gi
                else:
                    break
            # ---- pattern-conditional: a selection per unique pattern
            # Walk every pattern in lockstep and drop a pattern at its first failure.
            # Same result as evaluating the whole grid and taking the first failure,
            # but a failed pattern costs nothing afterwards.
            sel = np.full(len(U), -1)
            alive = np.arange(len(U))
            for gi, g in enumerate(grid):
                if len(alive) == 0:
                    break
                _, w = err_fn(cal, U[alive], g)
                ok = ub[w.sum(0)] <= alpha
                sel[alive[ok]] = gi
                alive = alive[ok]
            for arm, per_pattern in ((f"{kind}_marg", None), (f"{kind}_pc", sel)):
                if per_pattern is None and s_m is None:
                    continue
                # a pattern-conditional seed counts as feasible only if some pattern is
                # selectable; "every pattern abstains" is the analogue of an infeasible
                # marginal walk and must not enter the means as coverage 0 / risk 0
                if per_pattern is not None and not (per_pattern >= 0).any():
                    continue
                o = out[arm]
                o["feasible"] += 1
                # coverage: each evaluation record under its own pattern
                if per_pattern is None:
                    cert, _ = rowwise(ev, M[ev], err_fn, grid[s_m])
                    o["cov"].append(float(cert.mean()))
                else:
                    g_ev = per_pattern[inv_ev]                    # grid index per record
                    c_tot = 0
                    for gi in np.unique(g_ev[g_ev >= 0]):
                        m_ = g_ev == gi
                        cert, _ = rowwise(ev[m_], M[ev[m_]], err_fn, grid[gi])
                        c_tot += int(cert.sum())
                    o["cov"].append(c_tot / len(ev))
                # per-pattern validity: every sampled pattern applied to every evaluation record
                risks, over, over_real = [], 0, 0
                for r in range(len(S)):
                    gi = s_m if per_pattern is None else per_pattern[inv_s[r]]
                    if gi is None or gi < 0:
                        risks.append(0.0); continue
                    _, w = err_fn(ev, S[r:r + 1], grid[gi])
                    e = int(w.sum()); risks.append(e / len(ev))
                    over += int(cp_lower(e, len(ev)) > alpha)
                    over_real += int(e / len(ev) > alpha)
                o["over"].append(over / len(S)); o["over_real"].append(over_real / len(S))
                o["maxr"].append(float(max(risks)))
    res = {}
    for a, o in out.items():
        res[a] = {"feasible_seeds": o["feasible"],
                  "cov": float(np.mean(o["cov"])) if o["cov"] else None,
                  "frac_patterns_demonstrably_over": float(np.mean(o["over"])) if o["over"] else None,
                  "frac_patterns_realised_over": float(np.mean(o["over_real"])) if o["over_real"] else None,
                  "worst_pattern_risk": float(np.max(o["maxr"])) if o["maxr"] else None}
    return res


def primary(res):
    # ---- the pre-registered primary: demonstrably-over-budget fraction, box_marg vs box_pc
    def per_ds(a, b, key):
        g = {}
        for name, cells in res["datasets"].items():
            diffs = [v[a][key] - v[b][key] for v in cells.values()
                     if v[a][key] is not None and v[b][key] is not None]
            if diffs:
                g[name] = float(np.mean(diffs))
        return g
    g = per_ds("box_marg", "box_pc", "frac_patterns_demonstrably_over")
    x = np.array(list(g.values())); nz = x[x != 0]
    p = binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else 1.0
    pooled = [v["box_pc"]["frac_patterns_demonstrably_over"] for c in res["datasets"].values()
              for v in c.values() if v["box_pc"]["frac_patterns_demonstrably_over"] is not None]
    pooled_pc = float(np.mean(pooled)) if pooled else None
    verdict = bool(len(nz) and (nz > 0).sum() > len(nz) / 2 and p < 0.05 and pooled_pc <= 0.05)
    res["_primary"] = {"per_dataset_marg_minus_pc": g, "wins_pc": int((x > 0).sum()),
                       "losses_pc": int((x < 0).sum()), "sign_p": float(p),
                       "pooled_pc_fraction": pooled_pc, "pattern_calibration_earns_its_place": verdict}
    print("\nPRIMARY (pre-registered): fraction of patterns demonstrably over budget, marginal - pattern-conditional")
    for n_, v in g.items():
        print(f"  {n_:15s} {100 * v:+6.2f} points")
    print(f"  pc lower on {res['_primary']['wins_pc']} datasets, higher on {res['_primary']['losses_pc']}, "
          f"sign p = {p:.4f}; pooled pc fraction {100 * pooled_pc:.2f}%\n"
          f"  -> {'PATTERN CALIBRATION EARNS ITS PLACE' if verdict else 'pattern calibration does NOT earn its place'}")


def natural_missing_test_mask(name: str) -> np.ndarray:
    """Held-out records whose original data had a missing categorical value.

    Rebuilds the loader's split (same frame, same stratified train_test_split) so the
    mask lines up with DatasetInfo.X_test row for row.
    """
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    from src.data import _prepare_mixed_dataframe
    assert name == "adult", "only adult has naturally missing categorical values here"
    df = fetch_openml(data_id=1590, as_frame=True, parser="auto").frame
    y_col = "class" if "class" in df.columns else ("income" if "income" in df.columns else df.columns[-1])
    X = df.drop(columns=[y_col])
    y = df[y_col].astype(str).str.replace(".", "", regex=False).str.contains(">50K", regex=False).astype(int).values
    Xc, _, cat_cols = _prepare_mixed_dataframe(X)
    _, Xte, _, _ = train_test_split(Xc, y, test_size=0.2, random_state=42, stratify=y)
    return (Xte[cat_cols] == "missing").any(axis=1).values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="models")
    ap.add_argument("--datasets", nargs="+", default=PROTO["datasets"])
    ap.add_argument("--out", default="results/confirmatory/u1_pattern.json")
    ap.add_argument("--merge", nargs="+", help="partial outputs to combine; recomputes the primary")
    ap.add_argument("--rates", type=float, nargs="+", default=None,
                    help="subset of the protocol missing rates (for splitting a slow dataset)")
    ap.add_argument("--exclude-natural-missing", action="store_true",
                    help="sensitivity analysis: drop held-out records whose original data had a missing "
                         "categorical value (the loader encodes it as its own category)")
    args = ap.parse_args()
    if args.merge:
        parts = [json.loads(Path(f).read_text()) for f in args.merge]
        res = {"_protocol": "results/protocol_pattern.json", "_ckpt_dir": parts[0]["_ckpt_dir"], "datasets": {}}
        for q in parts:
            assert q["_ckpt_dir"] == res["_ckpt_dir"], "partials from different models"
            for dname, cells in q["datasets"].items():
                res["datasets"].setdefault(dname, {}).update(cells)
        # protocol datasets first, then any others (e.g. the fresh datasets of protocol_mar part B)
        order = [d for d in PROTO["datasets"] if d in res["datasets"]] + \
                [d for d in res["datasets"] if d not in PROTO["datasets"]]
        res["datasets"] = {d: res["datasets"][d] for d in order}
        primary(res)
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
        print(f"merged {len(order)} datasets -> {args.out}")
        return 0
    dec.CKPT_DIR = args.ckpt_dir
    seeds, delta = PROTO["seeds"], PROTO["delta"]
    res = {"_protocol": "results/protocol_pattern.json", "_ckpt_dir": args.ckpt_dir, "datasets": {}}
    ck = Path(args.out + ".partial")
    if ck.exists():                      # resume: a killed run loses one cell, not all
        res = json.loads(ck.read_text())
        assert res["_ckpt_dir"] == args.ckpt_dir
    for name in args.datasets:
        P = None
        d = DATASET_LOADERS[name](test_size=0.2, random_state=42).num_features   # cheap
        seen = set()
        for rate in (args.rates or PROTO["missing_rates"]):
            assert rate in PROTO["missing_rates"]
            k = n_missing(d, rate)
            for alpha in PROTO["alphas"]:
                if (k, alpha) in seen:
                    continue
                seen.add((k, alpha))
                key = f"k{k}_a{alpha:.2f}"
                if key in res["datasets"].get(name, {}):
                    continue
                if P is None:
                    P = dec.prep(name)                  # expensive: only if a cell is missing
                    if args.exclude_natural_missing:
                        keep = ~natural_missing_test_mask(name)
                        assert len(keep) == len(P["Xte"])
                        P = {**P, "Xte": P["Xte"][keep], "c_te": P["c_te"][keep], "ref": P["ref"][keep]}
                        res.setdefault("_excluded", {})[name] = int((~keep).sum())
                r = run_cell(P, k, alpha, delta, seeds)
                res["datasets"].setdefault(name, {})[key] = {"d": P["d"], "k": k, **r}
                ck.write_text(json.dumps(res, indent=1) + "\n")
                f = lambda a, key: ("  -  " if r[a][key] is None else f"{100 * r[a][key]:5.1f}")
                print(f"{name:15s} k={k:2d} a={alpha:.2f} | cov " +
                      " ".join(f"{a}={f(a, 'cov')}" for a in ARMS) + " | over% " +
                      " ".join(f"{a}={f(a, 'frac_patterns_demonstrably_over')}" for a in ARMS), flush=True)

    primary(res)
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
