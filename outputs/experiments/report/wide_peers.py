"""Yesterday's moves of 600 stocks as inputs for our 100 (PLAN.md, amendment 4).   python wide_peers.py"""
import numpy as np
import pandas as pd

from common import CACHE, ROOT, daily, nw_t, panel
from cpu2 import boost
from explore import add_columns, month_starts
from src.core import paths
from src.core.data import load_stock
from src.core.evaluation import daily_ic

K = 20


def series(d):
    d = d.set_index("date")
    v = d["volume"].rolling(20, min_periods=10).mean().clip(lower=1)
    c = d["close"]
    return pd.DataFrame({"intra": c / d["open"] - 1, "gap": d["open"] / c.shift(1) - 1, "cc": c / c.shift(1) - 1, "mom5": c / c.shift(5) - 1,
                         "foreign": d["foreign_net"] / v, "value": d["turnover"].rolling(20, min_periods=10).mean()})


def wide_peers(df):
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    ours = sorted(df["sid"].unique())
    data = {str(s): series(load_stock(paths.data_dir(), s)) for s in ours}
    for f in sorted((paths.DATA / "wide/market").glob("*.csv")):
        if f.stem not in data:
            data[f.stem] = series(load_stock(paths.DATA / "wide", f.stem))
    L = {c: pd.DataFrame({s: x[c] for s, x in data.items()}).reindex(dates).replace([np.inf, -np.inf], np.nan).shift(1) for c in ("intra", "gap", "cc", "mom5", "foreign", "value")}
    X = L["cc"].sub(L["cc"].mean(axis=1), axis=0)
    me = [str(s) for s in ours]
    out = {f"w_{c}": [] for c in ("intra", "gap", "cc", "mom5", "foreign")} | {"w_lead": []}
    for start, days in month_starts(X.index):
        H = X[X.index < start].iloc[-250:]
        if len(H) < 120:
            continue
        Z = ((H - H.mean()) / H.std()).fillna(0)
        C = (Z[me].T.to_numpy() @ Z.to_numpy()) / len(H)
        for i, s in enumerate(me):
            C[i, Z.columns.get_loc(s)] = -9
        W = np.zeros_like(C)
        np.put_along_axis(W, np.argsort(-C, axis=1)[:, :K], 1 / K, axis=1)
        for c in ("intra", "gap", "cc", "mom5", "foreign"):
            out[f"w_{c}"].append(pd.DataFrame(L[c].loc[days].fillna(0).to_numpy() @ W.T, days, ours))
        out["w_lead"].append(out["w_cc"][-1] - L["cc"].loc[days, me].set_axis(ours, axis=1))
    x, new = add_columns(df, {k: pd.concat(v) for k, v in out.items()})
    big = L["value"].rank(axis=1, pct=True) > .8
    day = pd.DataFrame({"w_up": (L["cc"] > 0).sum(axis=1) / L["cc"].notna().sum(axis=1), "w_size": L["cc"].where(~big).mean(axis=1) - L["cc"].where(big).mean(axis=1),
                        "w_all_intra": L["intra"].mean(axis=1)})
    return x.merge(day.reset_index(names="date"), on="date", how="left"), new + list(day)


if __name__ == "__main__":
    df, feats, sids, _ = panel()
    df = df[df["date"] < "2024-01-01"]
    x, new = wide_peers(df)
    print(len(new), "new inputs; share filled from 2021:", x[x["date"] >= "2021-01-01"][new].notna().mean().round(2).min())
    p = boost(x, feats + new, sids, pd.period_range("2022Q1", "2023Q4", freq="Q"), (0, 1))
    p.to_pickle(CACHE / "preds/explore/wide_peers.pkl")
    b = pd.read_pickle(CACHE / "preds/explore/base.pkl")
    b = b[b["date"] < "2024-01-01"].reset_index(drop=True)
    d = daily(p) - daily(b)
    print(f"wide_peers {daily(p).mean():.2f} vs base {daily(b).mean():.2f}: {d.mean():+.2f} (t {nw_t(d):.2f}), IC {daily_ic(p):.3f} vs {daily_ic(b):.3f}", d.groupby(d.index.year).mean().round(2).to_dict())
