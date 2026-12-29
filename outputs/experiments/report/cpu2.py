"""Second search, tree ideas (PLAN.md, amendment 4).   python cpu2.py <idea> [...]            explore, 2022-2024
                                                      python cpu2.py confirm <idea> lo hi     months lo..hi, full setup"""
import sys
import time
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import CACHE, KEEP, ROOT, daily, nw_t, panel
from explore import QUARTERS, add_columns, pivot
from src.core import paths
from src.core.data import load_stock
from src.core.features import GLOBAL_FEATS
from src.core.method import rank_features, training_target
from src.methods.lightgbm.method import PARAMS


def boost(df, feats, sids, periods, seeds, mirror=False, years=None, clf=False, top=None, similar=False, **params):
    rk = [c for c in feats if c.startswith("xs_")]
    out = []
    for q in periods:
        tr = df[df["date"] < q.start_time]
        if years:
            tr = tr[tr["date"] >= q.start_time - pd.DateOffset(years=years)]
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        d, y = training_target(tr, "r_res")
        X, Z, w = d[feats], te[feats], None
        flip = lambda x: x.assign(**{c: -x[c] for c in rk})
        if mirror:                                    # every row also as its mirror image; leaves need twice the rows
            X, y = pd.concat([X, flip(X)], ignore_index=True), np.r_[y, -y]
            params = {**params, "min_child_samples": 2000}
        if top:
            g = lgb.LGBMRegressor(**{**PARAMS, "random_state": 99}).fit(X, y).booster_.feature_importance("gain")
            use = list(np.array(feats)[np.argsort(-g)[:top]])
            X, Z = X[use], Z[use]
        if similar:                                   # which old days look like the last 120?  day-level odds from a small classifier
            new = d["date"] >= np.sort(d["date"].unique())[-120]
            a = lgb.LGBMClassifier(n_estimators=60, num_leaves=7, learning_rate=.05, min_child_samples=2000, colsample_bytree=.3, subsample=.5, subsample_freq=1, verbose=-1, random_state=99)
            pr = a.fit(X[[c for c in feats if c != "global_age"]], new).predict_proba(X[[c for c in feats if c != "global_age"]])[:, 1]
            w = np.clip(pr / (1 - pr) / np.mean(pr / (1 - pr)), .2, 5)
        s = 0
        for k in seeds:
            if clf:                                   # log-odds of "beats its beta", every row weighted by the size of the move
                m = lgb.LGBMClassifier(**{**PARAMS, **params, "objective": "binary", "random_state": k}).fit(X, y > 0, sample_weight=np.abs(y) / np.abs(y).mean())
                s = s + m.predict_proba(Z)[:, 1] / len(seeds)
                continue
            m = lgb.LGBMRegressor(**{**PARAMS, **params, "random_state": k}).fit(X, y, sample_weight=w)
            s = s + (m.predict(Z) - m.predict(flip(Z)) if mirror else m.predict(Z)) / len(seeds)
        out.append(te[KEEP].assign(s=s, month=str(q)))
    return pd.concat(out, ignore_index=True)


def kalman(df):
    """Local-level filter per stock: level_t = level_{t-1} + noise (sd = c x daily sd), seen through the daily return.
    The level's step variance is 1/memory^2 of the daily variance, so the steady gain is about 1/memory (30 or 250 days)."""
    new = {}
    m = df.groupby("date")
    for name, col in (("intra", "r_intra"), ("gap", "r_gap")):
        X = pivot(df.assign(z=df[col] - m[col].transform("mean")), "z")          # row t holds day t-1: already lagged
        V = X.rolling(60, min_periods=20).var().shift(1).ffill()
        for mem, q in (("fast", 1 / 30 ** 2), ("slow", 1 / 250 ** 2)):
            lvl, P = np.zeros(X.shape[1]), np.full(X.shape[1], .02)                # prior: level sd = 0.14 daily sd
            L, T = np.full(X.shape, np.nan), np.full(X.shape, np.nan)
            x, v = X.to_numpy(), V.to_numpy()
            for t in range(len(x)):
                ok = np.isfinite(x[t]) & np.isfinite(v[t]) & (v[t] > 0)
                sd = np.sqrt(np.where(ok, v[t], 1))
                P = P + q                                                         # variances in units of the daily variance
                K = np.where(ok, P / (P + 1), 0)
                obs = np.clip(np.where(ok, x[t], 0) / sd, -4, 4)                   # robust: at most 4 sd per day
                lvl = lvl + K * (obs - lvl)
                P = (1 - K) * P
                L[t], T[t] = lvl * sd, lvl / np.sqrt(P)
            new[f"kf_{name}_{mem}"] = pd.DataFrame(L, X.index, X.columns)
            new[f"kt_{name}_{mem}"] = pd.DataFrame(T, X.index, X.columns)
    return add_columns(df, new)


def extra8(df):
    """After-close data of day t-1 (data/live/extra), as 8 inputs and their ranks."""
    dates, new = pd.DatetimeIndex(np.sort(df["date"].unique())), {}
    for s in sorted(df["sid"].unique()):
        e = pd.read_csv(ROOT / f"data/live/extra/{s}.csv", parse_dates=["date"]).set_index("date")
        d = load_stock(paths.data_dir(), s).set_index("date").reindex(e.index)
        v, v20 = d["volume"].clip(lower=1), d["volume"].rolling(20, min_periods=10).mean().clip(lower=1)
        x = pd.DataFrame({"x_dt_share": (e["dt_shares"] / v).rolling(20, min_periods=10).mean(), "x_mg_chg5": e["mg_bal"].diff(5) / v20,
                          "x_ss_dtc": e["ss_bal"] / v20, "x_sbl_sell5": (e["sbl_sell"] / v).rolling(5, min_periods=3).mean(),
                          "x_sbl_dtc": e["sbl_bal"] / v20, "x_sbl_chg5": e["sbl_bal"].diff(5) / v20,
                          "x_book": (e["bid_sz"] - e["ask_sz"]) / (e["bid_sz"] + e["ask_sz"]).clip(lower=1),
                          "x_foreign_share": ((e["foreign_buy"] + e["foreign_sell"]) / v).pipe(lambda z: z - z.rolling(20, min_periods=10).mean())})
        x = x.replace([np.inf, -np.inf], np.nan).reindex(dates).shift(1)            # known before the open of day t
        for c in x:
            new.setdefault(c, {})[s] = x[c]
    return add_columns(df, {c: pd.DataFrame(v).rename_axis(columns="sid") for c, v in new.items()})


def make(name, df, feats, sids, periods, seeds):
    gl = [c for c in feats if c in GLOBAL_FEATS]
    if name == "stumps":
        return boost(df, feats, sids, periods, seeds, num_leaves=2, n_estimators=2000)
    if name == "pairs":
        return boost(df, feats, sids, periods, seeds, num_leaves=4, n_estimators=1000)
    if name == "ranks_lgbm":
        return boost(df, rank_features(feats) + gl, sids, periods, seeds)
    if name == "mirror_lgbm":
        return boost(df, rank_features(feats) + gl, sids, periods, seeds, mirror=True)
    if name == "kalman":
        x, new = kalman(df)
        return boost(x, feats + new, sids, periods, seeds)
    if name == "windows":
        ps = [boost(df, feats, sids, periods, seeds, years=y, min_child_samples=c) for y, c in ((1, 500), (2, 1000), (None, 1000))]
        return ps[0].assign(s=sum(p["s"] for p in ps) / 3)
    if name == "linear_tree":
        return boost(df, feats, sids, periods, seeds, linear_tree=True, linear_lambda=10.0)
    if name == "select40":
        return boost(df, feats, sids, periods, seeds, top=40)
    if name == "similar":
        return boost(df, feats, sids, periods, seeds, similar=True)
    if name == "extra_trees":
        return boost(df, feats, sids, periods, seeds, extra_trees=True)
    if name == "clfw":
        return boost(df, feats, sids, periods, seeds, clf=True)
    if name in ("extra8", "clfw_extra8"):
        x, new = extra8(df)
        return boost(x, feats + new, sids, periods, seeds, clf=name.startswith("clfw"))
    raise KeyError(name)


if __name__ == "__main__":
    df, feats, sids, _ = panel()
    if sys.argv[1] in ("confirm", "full"):            # full: the same setup on months of the exploration window
        n, lo, hi = sys.argv[2:]
        assert sys.argv[1] == "confirm" or hi <= "2024-12"
        p = make(n, df[df["date"] <= pd.Period(hi, "M").end_time], feats, sids, pd.period_range(lo, hi, freq="M"), (0, 1, 2, 3, 4))
        (CACHE / "preds" / sys.argv[1]).mkdir(exist_ok=True)
        p.to_pickle(CACHE / f"preds/{sys.argv[1]}/{n}_{lo}.pkl")
        print(sys.argv[1], n, lo, hi, "done", flush=True)
    elif sys.argv[1] == "contest":                    # one fit before each stage (needs REPORT_PANEL=_final), reported only, decides nothing
        for n in sys.argv[2:]:
            for tag, lo, hi in (("stage1", "2026-06-01", "2026-09-30"), ("stage2", "2026-11-16", "2026-12-24")):
                q = SimpleNamespace(start_time=pd.Timestamp(lo), end_time=pd.Timestamp(hi))
                p = make(n, df, feats, sids, [q], (0, 1, 2, 3, 4))
                p.to_pickle(CACHE / f"preds/contest/{n}_{lo}.pkl")
                print(tag, n, p["date"].nunique(), "days", flush=True)
    else:
        df = df[df["date"] < "2025-01-01"]
        for n in sys.argv[1:]:
            t0 = time.time()
            p = make(n, df, feats, sids, QUARTERS, (0, 1))
            p.to_pickle(CACHE / f"preds/explore/{n}.pkl")
            d = daily(p)
            print(f"{n}: {d.mean():.2f} bps/day over {len(d)} days, t {nw_t(d):.1f} ({time.time() - t0:.0f}s)", flush=True)
