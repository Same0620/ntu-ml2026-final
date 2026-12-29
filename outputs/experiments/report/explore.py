"""New ideas (PLAN.md, amendment 3).

    python explore.py <idea> [...]                       # explore, 2022-2024 -> cache/preds/explore/<idea>.pkl
    python explore.py confirm <idea> 2025-01 2025-08     # full setup, part of the confirmation period
    python explore.py contest|stage1 <idea>              # one fit before the stage
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import CACHE, KEEP, ROOT, daily, nw_t, panel
from src.core.features import (GLOBAL_FEATS, TARGETS, _rolling_beta, _stock_day_features)
from src.core.method import rank_features, training_target
from src.methods.lightgbm.method import PARAMS

OUT = CACHE / "preds" / "explore"
OUT.mkdir(parents=True, exist_ok=True)
QUARTERS = pd.period_range("2022Q1", "2024Q4", freq="Q")


def pivot(df, c):
    return df.pivot(index="date", columns="sid", values=c)


def month_starts(idx):
    return [(mo.start_time, idx[idx.to_period("M") == mo]) for mo in idx.to_period("M").unique()]


def add_columns(df, wide):
    """wide: {name: date x stock frame} -> df with the raw columns and their daily ranks, and the new names."""
    new = pd.concat({k: v.stack(future_stack=True) for k, v in wide.items()}, axis=1)
    new.index.names = ["date", "sid"]
    df = df.merge(new.reset_index(), on=["date", "sid"], how="left")
    rk = df.groupby("date")[list(wide)].rank(pct=True) - .5
    df = pd.concat([df, rk.add_prefix("xs_")], axis=1)
    return df, list(wide) + [f"xs_{k}" for k in wide]


# ---- targets -------------------------------------------------------------------------------------------------
def denoise(df, k=3):
    R = pivot(df, "r_res")
    out = []
    for start, days in month_starts(R.index):
        H = R[R.index < start].iloc[-250:]
        Y = R.loc[days]
        if len(H) >= 120:
            V = np.linalg.eigh(H.fillna(0).cov().to_numpy())[1][:, -k:]
            Y = Y - Y.fillna(0).to_numpy() @ V @ V.T
        out.append(Y)
    y = pd.concat(out).stack(future_stack=True).rename("r_den")
    return df.merge(y.reset_index(), on=["date", "sid"], how="left")


# ---- inputs --------------------------------------------------------------------------------------------------
def us_moves(dates):
    u = pd.read_csv(ROOT / "data/live/global/us_markets.csv", parse_dates=["us_date"]).set_index("us_date")
    x = u.ffill().pct_change().reset_index()
    return pd.merge_asof(pd.DataFrame({"date": dates}), x, left_on="date", right_on="us_date", direction="backward",
                         allow_exact_matches=False).set_index("date").drop(columns="us_date").clip(-.15, .15)


def us_spill(df):
    X = us_moves(np.sort(df["date"].unique()))
    gap, intra = pivot(df, "r_gap").shift(-1), pivot(df, "r")          # both on their own day
    out = {"us_gap": [], "us_intra": []}
    for start, days in month_starts(X.index):
        H = X.index[X.index < start][-250:]
        if len(H) < 120:
            continue
        mu, sd = X.loc[H].mean(), X.loc[H].std() + 1e-9
        A = ((X.loc[H] - mu) / sd).fillna(0).to_numpy()
        B = ((X.loc[days] - mu) / sd).fillna(0).to_numpy()
        for name, Y in (("us_gap", gap), ("us_intra", intra)):
            y = Y.loc[H].fillna(0).to_numpy()
            w = np.linalg.solve(A.T @ A + len(H) * np.eye(A.shape[1]), A.T @ (y - y.mean(0)))
            out[name].append(pd.DataFrame(B @ w, days, Y.columns))
    return add_columns(df, {k: pd.concat(v) for k, v in out.items()})


def peers(df, k=5, graph="corr"):
    L = {c: pivot(df, c) for c in ("r_intra", "r_gap", "r_cc", "mom_5")}
    X = L["r_cc"].sub(L["r_cc"].mean(axis=1), axis=0)
    out = {f"peer_{c}": [] for c in L} | {"peer_lead": []}
    for start, days in month_starts(X.index):
        H = X[X.index < start].iloc[-250:]
        if len(H) < 120:
            continue
        C = H.corr(min_periods=60).fillna(-1).to_numpy(copy=True)
        np.fill_diagonal(C, -9)
        if graph == "random":                             # control: as many neighbours, drawn at random each month
            C = np.random.default_rng(start.year * 100 + start.month).random(C.shape)
            np.fill_diagonal(C, -9)
        if graph == "industry":                           # control: every other stock of the same industry
            ind = pd.read_csv(ROOT / "data/live/meta/stocks.csv", dtype=str).set_index("sid")["industry_code"].reindex(X.columns.astype(str)).to_numpy()
            W = (ind[:, None] == ind[None, :]).astype(float)
            np.fill_diagonal(W, 0)
            W /= np.maximum(W.sum(1, keepdims=True), 1)
        W = np.zeros_like(C) if graph != "industry" else W
        if graph != "industry":
            np.put_along_axis(W, np.argsort(-C, axis=1)[:, :k], 1 / k, axis=1)
        for c in L:
            P = pd.DataFrame(L[c].loc[days].fillna(0).to_numpy() @ W.T, days, X.columns)
            out[f"peer_{c}"].append(P)
            if c == "r_cc":
                out["peer_lead"].append(P - L[c].loc[days])           # the neighbours moved and this stock did not
    return add_columns(df, {k: pd.concat(v) for k, v in out.items()})


# ---- ten more years ------------------------------------------------------------------------------------------
def old_panel():
    """Price-only inputs 2009-2019 from Yahoo, same definitions as the main panel. Market-wide inputs are left out."""
    frames = []
    for f in sorted((CACHE / "old").glob("*.csv")):
        d = pd.read_csv(f, parse_dates=["date"])
        d["sid"] = f.stem
        for c in ("n_trades", "foreign_net", "trust_net", "dealer_self_net", "dealer_hedge_net", "foreign_hold", "rsi", "macd",
                  "atr", "bb_mid", "bb_up", "bb_low", "sma"):
            d[c] = np.nan
        d["turnover"] = d["volume"] * d["close"]
        x = pd.concat([d[["date", "sid"]], _stock_day_features(d).shift(1)], axis=1)
        x["r"] = d["close"] / d["open"] - 1
        x = x[(d["high"] > d["low"]).shift(1, fill_value=False) | (d["volume"] > 0)]
        frames.append(x)
    x = pd.concat(frames, ignore_index=True)
    x = x[x["date"] < "2020-01-01"].sort_values(["sid", "date"]).reset_index(drop=True)
    x = x[x["r"].abs() < .12]
    x["mkt"] = x.groupby("date")["r_intra"].transform("mean")
    x["beta_mkt_250"] = pd.concat([_rolling_beta(g["r_intra"], g["mkt"], 250, 120) for _, g in x.groupby("sid", sort=False)])
    n = x.groupby("date")["sid"].transform("size")
    x = x[(x["date"] >= "2009-01-01") & (n >= 40)]
    x["r_res"] = x["r"] - x["beta_mkt_250"].fillna(1).clip(-1, 4) * x.groupby("date")["r"].transform("mean")
    cols = [c for c in _stock_day_features(pd.DataFrame({k: np.ones(3) for k in (
        "close open high low volume n_trades turnover foreign_net trust_net dealer_self_net dealer_hedge_net foreign_hold rsi macd atr bb_mid bb_up bb_low sma").split()})).columns
        if x[c].notna().mean() > .5 and not c.startswith(("foreign", "trust", "dealer"))] + ["beta_mkt_250"]
    rk = x.groupby("date")[cols].rank(pct=True) - .5
    return pd.concat([x[["date", "sid", "r", "r_res"]], rk.add_prefix("xs_")], axis=1), [f"xs_{c}" for c in cols]


def pretrained(seeds=(0, 1, 2)):
    old, cols = old_panel()
    d, y = training_target(old, "r_res")
    print(f"old panel {len(d)} rows, {d['sid'].nunique()} stocks, {d['date'].min().date()}..{d['date'].max().date()}, {len(cols)} inputs", flush=True)
    ms = [lgb.LGBMRegressor(**{**PARAMS, "random_state": s}).fit(d[cols], y) for s in seeds]
    return lambda x: sum(m.predict(x[cols]) for m in ms) / len(ms)


# ---- runs ----------------------------------------------------------------------------------------------------
def boost(df, feats, sids, target="r_res", smooth=False, init=None, periods=QUARTERS, seeds=(0, 1)):
    out = []
    for q in periods:
        tr = df[df["date"] < q.start_time]
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        if smooth:                                       # future days come from the training rows only
            R = pivot(tr, "r_res")
            nxt = R[::-1].shift(1).rolling(4, min_periods=1).mean()[::-1]
            y = (0.5 * R + 0.5 * nxt.fillna(R)).stack(future_stack=True).rename("r_smooth")
            tr = tr.merge(y.reset_index(), on=["date", "sid"], how="left")
            target = "r_smooth"
        d, y = training_target(tr, target)
        kw = {} if init is None else {"init_score": d[init].to_numpy()}
        s = sum(lgb.LGBMRegressor(**{**PARAMS, "random_state": k}).fit(d[feats], y, **kw).predict(te[feats]) for k in seeds) / len(seeds)
        out.append(te[KEEP].assign(s=s + (0 if init is None else te[init].to_numpy()), month=str(q)))
    return pd.concat(out, ignore_index=True)


STATE = ["vix", "vix_chg", "us_ndx_r1", "us_spx_r5", "twii_r5", "m_sd20", "m_mean5"]


def with_state(df, day):
    m = day["m"]
    z = day.assign(m_sd20=m.shift(1).rolling(20, min_periods=10).std(), m_mean5=m.shift(1).rolling(5, min_periods=3).mean())
    return z[STATE].ffill()


def grams(df, cols):
    """Per-day X'X and X'y of the clipped r_res target (days x p x p, days x p)."""
    d, y = training_target(df, "r_res")
    X = d[cols].fillna(0).to_numpy(np.float32)
    dates, G, g = [], [], []
    for t, i in d.groupby("date").indices.items():
        dates.append(t)
        G.append(X[i].T @ X[i])
        g.append(X[i].T @ y[i].astype(np.float32))
    return pd.DatetimeIndex(dates), np.array(G), np.array(g)


def regime(df, feats, sids, day, lo="2022-01-01", hi="2024-12-31", mix=.5, alpha=3e3):
    cols = rank_features(feats)
    dates, G, g = grams(df, cols)
    Z = with_state(df, day)
    te = df[df["date"].between(lo, hi) & df["sid"].isin(sids) & df["r"].notna()]
    out = []
    for t, x in te.groupby("date"):
        past = dates < t
        H = Z.loc[dates[past]]
        mu, sd = H.mean(), H.std() + 1e-9
        dist = np.sqrt(((((H - Z.loc[t]) / sd).clip(-5, 5).fillna(0)) ** 2).mean(axis=1).to_numpy())
        k = np.exp(-.5 * (dist / np.median(dist) * 1.5) ** 2)
        w = mix + (1 - mix) * k / k.mean()
        b = np.linalg.solve(np.tensordot(w, G[past], 1) + alpha * np.eye(len(cols)), w @ g[past])
        out.append(x[KEEP].assign(s=x[cols].fillna(0).to_numpy() @ b, month=str(t.to_period("M"))))
    return pd.concat(out, ignore_index=True)


def state(df, feats, sids, day, periods=QUARTERS, alpha=3e3, use=("vix", "us_ndx_r1", "m_sd20")):
    from sklearn.linear_model import Ridge
    cols, Z = rank_features(feats), with_state(df, day)[list(use)]
    out = []
    for q in periods:
        H = Z[Z.index < q.start_time]
        z = ((Z - H.mean()) / H.std()).clip(-3, 3).fillna(0)
        def f(x):
            X, S = x[cols].fillna(0).to_numpy(np.float32), z.loc[x["date"]].to_numpy(np.float32)
            return np.hstack([X] + [X * S[:, [j]] for j in range(S.shape[1])])
        d, y = training_target(df[df["date"] < q.start_time], "r_res")
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        out.append(te[KEEP].assign(s=Ridge(alpha=alpha).fit(f(d), y).predict(f(te)), month=str(q)))
    return pd.concat(out, ignore_index=True)


def boost_on_state(df, feats, sids, day, periods=QUARTERS, seeds=(0, 1), alpha=3e3, use=("vix", "us_ndx_r1", "m_sd20")):
    from sklearn.linear_model import Ridge
    cols, Z, out = rank_features(feats), with_state(df, day)[list(use)], []
    for q in periods:
        H = Z[Z.index < q.start_time]
        z = ((Z - H.mean()) / H.std()).clip(-3, 3).fillna(0)
        def f(x):
            X, S = x[cols].fillna(0).to_numpy(np.float32), z.loc[x["date"]].to_numpy(np.float32)
            return np.hstack([X] + [X * S[:, [j]] for j in range(S.shape[1])])
        d, y = training_target(df[df["date"] < q.start_time], "r_res")
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        m = Ridge(alpha=alpha).fit(f(d), y)
        i = m.predict(f(d))
        s = sum(lgb.LGBMRegressor(**{**PARAMS, "random_state": k}).fit(d[feats], y, init_score=i).predict(te[feats]) for k in seeds)
        out.append(te[KEEP].assign(s=m.predict(f(te)) + s / len(seeds), month=str(q)))
    return pd.concat(out, ignore_index=True)


def both(df):
    x, a = peers(df)
    x, b = us_spill(x)
    return x, a + b


class Span:
    """A test period: one fit before start_time, predictions from start_time to end_time."""
    def __init__(self, lo, hi):
        self.start_time, self.end_time = pd.Timestamp(lo), pd.Timestamp(hi)

    def __str__(self):
        return f"{self.start_time.date()}"


def full(mode, name, lo=None, hi=None):
    """confirm: monthly refits, 5 seeds, months lo..hi.  contest: one fit before Nov 16, 2026 (ridge ideas: refitted
    daily by construction).  stage1: one fit before Jun 1, 2026."""
    df, feats, sids, day = panel()
    periods = {"confirm": lambda: pd.period_range(lo, hi, freq="M"), "contest": lambda: [Span("2026-11-16", "2026-12-24")],
               "stage1": lambda: [Span("2026-06-01", "2026-09-30")]}[mode]()
    a, b = str(periods[0].start_time.date()), str(periods[-1].end_time.date())
    df = df[df["date"] <= periods[-1].end_time]
    five = (0, 1, 2, 3, 4)
    if name in ("us_spill", "peers"):
        x, new = dict(us_spill=us_spill, peers=peers)[name](df)
        p = boost(x, feats + new, sids, periods=periods, seeds=five)
    elif name == "peers_us":
        x, new = both(df)
        p = boost(x, feats + new, sids, periods=periods, seeds=five)
    elif name == "peers_us_state":
        x, new = both(df)
        p = boost_on_state(x, feats + new, sids, day, periods=periods, seeds=five)
    elif name in ("pretrain", "us_pre"):
        f = pretrained()
        x, new = us_spill(df) if name == "us_pre" else (df, [])
        p = boost(x.assign(old_score=f(x)), feats + new, sids, init="old_score", periods=periods, seeds=five)
    elif name == "old_only":
        f = pretrained()
        te = df[df["date"].between(a, b) & df["sid"].isin(sids) & df["r"].notna()]
        p = te[KEEP].assign(s=f(te), month="all")
    elif name == "on_state":
        p = boost_on_state(df, feats, sids, day, periods=periods, seeds=five)
    elif name == "smooth":
        p = boost(df, feats, sids, smooth=True, periods=periods, seeds=five)
    elif name in ("regime", "regime_flat"):
        p = regime(df, feats, sids, day, lo=a, hi=b, mix=.5 if name == "regime" else 1.0)
    elif name == "state":
        p = state(df, feats, sids, day, periods=periods)
    elif name == "regime_state":
        x, cols = with_products(df, feats, day)
        p = regime(x, cols, sids, day, lo=a, hi=b)
    assert np.isfinite(p["s"]).all()
    o = CACHE / "preds" / mode
    o.mkdir(exist_ok=True)
    p.to_pickle(o / f"{name}_{a}.pkl")
    print(f"{mode} {name} {a}..{b}: done, {p['date'].nunique()} days", flush=True)      # no score printed


def with_products(df, feats, day):
    z = with_state(df, day)[["vix", "us_ndx_r1", "m_sd20"]]
    H = z[z.index < "2022-01-01"]                         # one fixed scaling, from before the scored period
    z = ((z - H.mean()) / H.std()).clip(-3, 3).fillna(0)
    cols = rank_features(feats)
    add = {f"xs_{c[3:]}__{k}": (df[c].fillna(0).to_numpy(np.float32) * z.loc[df["date"], k].to_numpy(np.float32)) for c in cols for k in z}
    return pd.concat([df, pd.DataFrame(add, index=df.index)], axis=1), cols + list(add)


def main(names):
    df, feats, sids, day = panel()
    df = df[df["date"] < "2025-01-01"]
    for n in names:
        t0 = time.time()
        if n == "base":
            p = boost(df, feats, sids)
        elif n == "denoise":
            p = boost(denoise(df), feats, sids, target="r_den")
        elif n == "smooth":
            p = boost(df, feats, sids, smooth=True)
        elif n in ("us_spill", "peers"):
            x, new = dict(us_spill=us_spill, peers=peers)[n](df)
            p = boost(x, feats + new, sids)
        elif n == "pretrain":
            f = pretrained()
            x = df.assign(old_score=f(df))
            te = x[(x["date"] >= "2022-01-01") & x["sid"].isin(sids) & x["r"].notna()]
            te[KEEP].assign(s=te["old_score"], month="all").to_pickle(OUT / "old_only.pkl")
            p = boost(x, feats, sids, init="old_score")
        elif n == "regime":
            p = regime(df, feats, sids, day)
        elif n == "regime_flat":                          # the same daily refit without the similarity weights
            p = regime(df, feats, sids, day, mix=1.0)
        elif n == "state":
            p = state(df, feats, sids, day)
        elif n in ("peers_random", "peers_industry"):
            x, new = peers(df, graph=n.split("_")[1])
            p = boost(x, feats + new, sids)
        elif n in ("peers_us", "peers_us_state"):          # follow-up: the winners together
            x, new = both(df)
            p = boost(x, feats + new, sids) if n == "peers_us" else boost_on_state(x, feats + new, sids, day)
        elif n == "regime_state":                         # follow-up: E5 and E6 together
            x, cols = with_products(df, feats, day)
            p = regime(x, cols, sids, day)
        elif n == "on_state":                             # follow-up: boosting starts from the state-dependent ridge
            p = boost_on_state(df, feats, sids, day)
        assert np.isfinite(p["s"]).all()
        p.to_pickle(OUT / f"{n}.pkl")
        d = daily(p)
        print(f"{n}: {d.mean():.2f} bps/day over {len(d)} days, t {nw_t(d):.1f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    full(*sys.argv[1:]) if sys.argv[1] in ("confirm", "contest", "stage1") else main(sys.argv[1:])
