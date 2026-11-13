"""Is there information beyond the current model? Pre-registered checks E1 and E2
(outputs/experiments/resid/fable_memo.md, section 4). No test-window (2024+) data is used.

Periods: mining = 2021-2022 (2020 is warm-up: long-window inputs are still filling),
validation = 2023. Control model: data/factors/<pool>/control.pkl (scripts/control_scores.py).

Columns, each oriented so its mining-period IC is positive:
  features      the hand-coded inputs that vary across stocks. Redundant by construction:
                the control model is trained on them.
  noise         27 pure-noise columns
  random        unselected formulas from the random-formula miner (report_h2h_random)
  hand, fable, gp, phoenix, random_kept, all_candidates
                the 1,900 past candidates (outputs/experiments/expand/candidates.csv)
For each: S = standalone IC with r_res, R = IC beyond {F0099, control model}.

E1 (calibration). b = slope of R on S through the origin over the feature columns, per period;
the control's own IC, cross-fitted (2021-22) vs walk-forward (2023). Rules fixed in advance:
  * b_mining > 1.5 x b_2023, or cross-fitted control IC < 0.8 x 2023 walk-forward IC:
    the control is mismatched; rebuild it (quarterly folds, three models) before E2.
  * b_2023 >= 0.15: "beyond the control" is biased; rank by excess E = R - b_mining x S.
  The rebuild happens once (Nov 12: b_mining 0.244 vs b_2023 0.154 with one yearly-fold model
  fired it). Decided before rerunning: with --rebuilt, E2 runs whatever E1 shows; ranking by
  E absorbs a remaining mismatch, which is reported.
E2 (composite gate, the decisive check). Per group: the top 30 columns by mining E (or R),
combined with ridge weights fitted on the mining days; the composite's IC beyond
{F0099, control} on 2023, Newey-West t, and the paired daily difference with the feature
group's composite (same pipeline). Rule fixed in advance: a group carries new information
only if its composite's 2023 IC beyond the control is >= 0.03 with NW t >= 2.5 AND it beats
the feature composite with paired NW t >= 2. Otherwise: redundant with the model, and no fresh
mining on the residual target.

    python scripts/residual_check.py --pool report_resid
Output: outputs/experiments/resid/e1_columns.csv, e1.json, e2.csv
"""
import _setup  # noqa: F401

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.core import paths
from src.core.data import has_us_daily, load_info
from src.core.factors import ROOT as FACTORS, FactorStore, daily_corr, zrank
from src.core.panels import build_panel

OUT = paths.OUTPUTS / "experiments" / "resid"
CANDIDATES = paths.OUTPUTS / "experiments" / "expand" / "candidates.csv"
MINING, VALID = ("2021-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31")
TOP, MIN_N, ALPHA, N_RANDOM = 30, 15, 1e4, 150
RULES = dict(b_ratio=1.5, ctrl_ratio=0.8, b_biased=0.15, ic_min=0.03, t_min=2.5, paired_t_min=2.0)


def nw_t(x, lag=5):
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(v / n))


class Beyond:
    """Daily IC of a column standalone (S) and beyond the baselines (R), on the rows used here.
    Same construction as FactorStore.incremental with no pool members: per day, OLS of the
    column's standardized ranks on [1, F0099, control]; residual standardized; correlated
    with the target ranks."""

    def __init__(self, store, rows):
        self.rows = rows
        self.B = [(z[rows], v[rows]) for z, v in store.baselines()]
        self.tz, self.tv = store.tz[rows], store.tv[rows]

    def resid(self, z, v):
        V = v.copy()
        for _, bv in self.B:
            V &= bv
        X = np.stack([np.ones_like(z)] + [bz for bz, _ in self.B], axis=2) * V[..., None]
        y = z * V
        XtX = np.einsum("tnk,tnl->tkl", X, X)
        Xty = np.einsum("tnk,tn->tk", X, y)
        ok = V.sum(axis=1) >= MIN_N
        XtX[~ok] = np.eye(X.shape[2])
        Xty[~ok] = 0
        coef = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        e = (y - np.einsum("tnk,tk->tn", X, coef)) * V
        V[~ok] = False
        sd = np.sqrt((e ** 2).sum(axis=1) / np.maximum(V.sum(axis=1), 1))
        return np.nan_to_num(np.where(V, e / np.where(sd > 0, sd, np.nan)[:, None], 0)), V

    def __call__(self, frame):
        z, v = zrank(frame)
        z, v = z[self.rows], v[self.rows]
        s = daily_corr(z, v, self.tz, self.tv)
        rz, rv = self.resid(z, v)
        return z, v, s, daily_corr(rz, rv, self.tz, self.tv)


def wide(df, col, store):
    w = df.pivot(index="date", columns="sid", values=col)
    w.columns = w.columns.astype(str)
    w = w.reindex(index=store.r.index, columns=[str(c) for c in store.r.columns])
    w.columns = store.r.columns
    return w


def columns(store, data):
    """Yields (group, name, values) for every column checked."""
    all100 = load_info(data)["Top100@Y"]
    df, feats = build_panel("features", data, all100, fresh_us=has_us_daily(data))
    for c in feats:
        yield "features", c, wide(df, c, store)
    del df
    from src.methods.factor_lgbm.method import _noise_grid
    days, pos, z = _noise_grid([str(s) for s in store.r.columns], 27)
    for k in range(z.shape[2]):
        f = pd.DataFrame(z[:, :, k], index=days, columns=store.r.columns).reindex(store.r.index)
        yield "noise", f"NOISE{k:02d}", f
    log = pd.read_csv(FACTORS / "report_h2h_random" / "mining_log.csv", usecols=["name", "formula"]).dropna()
    log = log.drop_duplicates("formula")
    for r in log.sample(min(N_RANDOM, len(log)), random_state=0).itertuples():
        yield "random", r.name, r.formula
    for r in pd.read_csv(CANDIDATES).itertuples():
        yield ("random_kept" if r.miner == "random" else r.miner), r.name, r.formula


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="report_resid")
    ap.add_argument("--rebuilt", action="store_true", help="the control was rebuilt once: run E2 regardless")
    a = ap.parse_args()
    t0 = time.time()
    data = paths.data_dir()
    store = FactorStore(data, vintage=a.pool)
    if store.control is None:
        raise SystemExit(f"{a.pool} has no control.pkl; run scripts/control_scores.py first")
    idx = store.r.index
    rows = np.asarray((idx >= MINING[0]) & (idx <= VALID[1]))
    d = idx[rows]
    mine = np.asarray((d >= MINING[0]) & (d <= MINING[1]))
    val = np.asarray((d >= VALID[0]) & (d <= VALID[1]))
    ev = Beyond(store, rows)

    # ---- E1: every column, oriented on the mining days
    recs, keep = [], {}
    for i, (group, name, src) in enumerate(columns(store, data)):
        try:
            f = store.compute(src) if isinstance(src, str) else src
            z, v, s, r = ev(f)
            sign = 1
            if np.nanmean(s[mine]) < 0:
                f, sign = -f, -1
                z, v, s, r = ev(f)
        except Exception as e:  # a bad formula should not stop the check
            print(f"  skipped {group} {name}: {e}")
            continue
        if not np.isfinite(s[mine]).sum() > 100:
            continue
        recs.append(dict(group=group, name=name, formula=src if isinstance(src, str) else "",
                         S_mining=np.nanmean(s[mine]), R_mining=np.nanmean(r[mine]),
                         S_2023=np.nanmean(s[val]), R_2023=np.nanmean(r[val])))
        keep[(group, name)] = (src, sign) if isinstance(src, str) else (f, 1)   # formulas: recompute later
        if i % 100 == 0:
            print(f"  {i} columns ({time.time() - t0:.0f}s)", flush=True)
    col = pd.DataFrame(recs)
    feat = col[col["group"] == "features"]
    b_m = float((feat["R_mining"] * feat["S_mining"]).sum() / (feat["S_mining"] ** 2).sum())
    b_v = float((feat["R_2023"] * feat["S_2023"]).sum() / (feat["S_2023"] ** 2).sum())
    cz, cv = store.cz[rows], store.cv[rows]
    cic = daily_corr(cz, cv, ev.tz, ev.tv)
    ctrl_m, ctrl_v = float(np.nanmean(cic[mine])), float(np.nanmean(cic[val]))
    rebuild = b_m > RULES["b_ratio"] * b_v or ctrl_m < RULES["ctrl_ratio"] * ctrl_v
    use_e = b_v >= RULES["b_biased"]
    col["E_mining"] = col["R_mining"] - b_m * col["S_mining"]
    col["E_2023"] = col["R_2023"] - b_v * col["S_2023"]
    OUT.mkdir(parents=True, exist_ok=True)
    col.to_csv(OUT / "e1_columns.csv", index=False)
    e1 = dict(b_mining=b_m, b_2023=b_v, control_ic_crossfit_2021_22=ctrl_m, control_ic_walkforward_2023=ctrl_v,
              rebuild_control=bool(rebuild), rank_by="E" if use_e else "R", rules=RULES,
              n_columns=col.groupby("group").size().to_dict())
    (OUT / "e1.json").write_text(json.dumps(e1, indent=1))
    pd.set_option("display.width", 200)
    print("\nE1, mean over each group's columns:")
    print(col.groupby("group")[["S_mining", "R_mining", "E_mining", "S_2023", "R_2023", "E_2023"]]
          .mean().round(4).to_string())
    print(json.dumps(e1, indent=1))
    print(f"control models regressed out: {['F0099', 'control'] + list(store.extra_controls)}")
    if rebuild and not a.rebuilt:
        print("E1 rule: control mismatched -> rebuild it before E2 (stopping here)")
        return

    # ---- E2: composite of each group's top 30, weights from the mining days
    rank = "E_mining" if use_e else "R_mining"
    groups = list(col["group"].unique()) + ["all_candidates"]
    cand = {"hand", "fable", "gp", "phoenix", "random_kept"}
    out, series = [], {}
    for g in groups:
        sub = col[col["group"].isin(cand)] if g == "all_candidates" else col[col["group"] == g]
        top = sub.sort_values(rank, ascending=False).head(TOP)
        Z, frames = [], []
        for r in top.itertuples():
            src, sign = keep[(r.group, r.name)]
            f = sign * store.compute(src) if isinstance(src, str) else src
            z, v = zrank(f)
            rz, rv = ev.resid(z[rows], v[rows])
            Z.append(rz)
            frames.append(z)
        Z = np.stack(Z, axis=2)                                   # days x stocks x k (residualized)
        fit = mine[:, None] & ev.tv & (Z != 0).any(axis=2)
        w = Ridge(alpha=ALPHA, fit_intercept=False).fit(Z[fit], ev.tz[fit]).coef_
        raw = np.tensordot(np.stack(frames, axis=2), w, axes=([2], [0]))   # on the factors' own ranks
        comp = pd.DataFrame(raw, index=store.r.index, columns=store.r.columns).where(raw != 0)
        _, _, s, r = ev(comp)
        series[g] = r
        out.append(dict(group=g, n=len(top), S_2023=np.nanmean(s[val]), R_mining=np.nanmean(r[mine]),
                        R_2023=np.nanmean(r[val]), t_2023=nw_t(r[val])))
    res = pd.DataFrame(out).set_index("group")
    base = series["features"]
    res["vs_features_2023"] = [np.nanmean((series[g] - base)[val]) for g in res.index]
    res["paired_t"] = [nw_t((series[g] - base)[val]) if g != "features" else np.nan for g in res.index]
    res["new_information"] = ((res["R_2023"] >= RULES["ic_min"]) & (res["t_2023"] >= RULES["t_min"])
                              & (res["paired_t"] >= RULES["paired_t_min"]))
    res.to_csv(OUT / "e2.csv")
    print(f"\nE2 (top {TOP} by {rank}; composite IC beyond F0099 + control):")
    print(res.round(4).to_string())
    print(f"\nsaved {OUT.relative_to(paths.ROOT)}/e1_columns.csv, e1.json, e2.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
