"""Factor library: builds the panel every method trains on.

build_dataset() returns one row per (date, stock) with
  - factors: per-stock factors, their per-day ranks (xs_*), betas, market-wide inputs
  - targets: r (open->close return), r_rel, r_res, y   (listed in TARGETS)

No-lookahead rule: the row for (stock, day t) only uses information known before
the 09:00 open on day t. Per-stock factors are computed from day-t data in
_stock_day_features() and then shifted by one trading day in build_stock_frame(),
so a new factor added to _stock_day_features() is lagged automatically.
"""
import numpy as np
import pandas as pd

from src.core.data import load_global, load_stock, load_us_daily


def _stock_day_features(d):
    """Factors from one stock's history up to and including day t (lagged later)."""
    eps = 1e-12
    c, o, h, l = d["close"], d["open"], d["high"], d["low"]
    pc = c.shift(1)
    f = pd.DataFrame(index=d.index)
    f["r_intra"] = c / o - 1
    f["r_gap"] = o / pc - 1
    f["r_cc"] = c / pc - 1
    f["range"] = (h - l) / o
    f["upper_shadow"] = (h - np.maximum(o, c)) / o
    f["lower_shadow"] = (np.minimum(o, c) - l) / o
    f["close_pos"] = ((c - l) / (h - l + eps)).where(h > l, 0.5)
    for w in (5, 10, 20, 60):
        f[f"mom_{w}"] = c / c.shift(w) - 1
    for w in (5, 20, 60, 250):
        f[f"intra_mean_{w}"] = f["r_intra"].rolling(w, min_periods=max(3, w // 2)).mean()
    f["intra_mean_500"] = f["r_intra"].rolling(500, min_periods=250).mean()
    for w in (5, 20, 60, 250):
        f[f"gap_mean_{w}"] = f["r_gap"].rolling(w, min_periods=max(3, w // 2)).mean()
    # "Tug of war" between overnight and intraday returns (Lou, Polk & Skouras 2019).
    f["intra_minus_gap_250"] = f["intra_mean_250"] - f["gap_mean_250"]
    f["up_rate_20"] = (c > o).astype(float).rolling(20, min_periods=10).mean()
    f["vol_20"] = f["r_cc"].rolling(20, min_periods=10).std()
    f["vol_60"] = f["r_cc"].rolling(60, min_periods=30).std()
    f["vol_ratio"] = f["vol_20"] / (f["vol_60"] + eps)
    v20 = d["volume"].rolling(20, min_periods=10).mean()
    f["log_vol_rel"] = np.log((d["volume"] + 1) / (v20 + 1))
    f["log_trades_rel"] = np.log((d["n_trades"] + 1) / (d["n_trades"].rolling(20, min_periods=10).mean() + 1))
    f["log_turnover"] = np.log1p(d["turnover"].rolling(20, min_periods=10).mean())
    for k in ("foreign_net", "trust_net", "dealer_self_net", "dealer_hedge_net"):
        x = d[k].fillna(0) / (v20 + 1)
        f[f"{k}_1"] = x
        f[f"{k}_5"] = x.rolling(5, min_periods=3).sum()
    f["foreign_hold"] = d["foreign_hold"]
    f["foreign_hold_chg_5"] = d["foreign_hold"].diff(5)
    f["rsi"] = d["rsi"]
    f["macd_n"] = d["macd"] / c
    f["atr_n"] = d["atr"] / c
    f["bb_pos"] = (c - d["bb_mid"]) / (d["bb_up"] - d["bb_low"] + eps)
    f["sma_dev"] = c / d["sma"] - 1
    return f


def build_stock_frame(data_dir, sids):
    """One row per (sid, date) in the data: lagged factors, label y, return r."""
    frames = []
    for sid in sids:
        d = load_stock(data_dir, sid)
        feats = _stock_day_features(d).shift(1)  # only info up to t-1
        out = pd.concat([d[["date", "sid"]], feats], axis=1)
        out["r"] = d["close"] / d["open"] - 1   # target-period return (never a feature)
        out["y"] = d["y"]
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def global_features(data_dir):
    g = load_global(data_dir)
    f = pd.DataFrame({"gdate": g["date"]})
    for col, name in [("^GSPC", "spx"), ("^IXIC", "ndx"), ("^TWII", "twii"), ("^KS11", "kospi")]:
        f[f"{name}_r1"] = g[col].pct_change()
        f[f"{name}_r5"] = g[col].pct_change(5)
    f["vix"] = g["^VIX"]
    f["vix_chg"] = g["^VIX"].pct_change()
    f["tx_oi"] = g["TX_OI"] / 1e5
    f["tx_oi_chg"] = g["TX_OI"].diff() / 1e5
    return f


def fresh_us_features(data_dir):
    """US index moves by US trading date (data/live/global/us_daily.csv). Unlike
    global_data.csv, whose US columns sit one row late, this gives the US session
    that ended a few hours before Taiwan's open."""
    u = load_us_daily(data_dir)
    return pd.DataFrame({"us_date": u["us_date"],
                         "us_spx_r1": u["^GSPC"].pct_change(), "us_ndx_r1": u["^IXIC"].pct_change(),
                         "us_spx_r5": u["^GSPC"].pct_change(5),
                         "us_vix": u["^VIX"], "us_vix_chg": u["^VIX"].pct_change()})


def add_market_features(df):
    """Cross-sectional context from the previous trading day (already lagged)."""
    grp = df.groupby("date")
    df["mkt_intra_1"] = grp["r_intra"].transform("mean")
    df["mkt_cc_1"] = grp["r_cc"].transform("mean")
    df["mkt_breadth_1"] = grp["r_intra"].transform(lambda s: (s > 0).mean())
    return df


def _rolling_beta(y, x, w, minp):
    mx, my = x.rolling(w, min_periods=minp).mean(), y.rolling(w, min_periods=minp).mean()
    cov = (x * y).rolling(w, min_periods=minp).mean() - mx * my
    var = (x * x).rolling(w, min_periods=minp).mean() - mx * mx
    return cov / (var + 1e-12)


def add_beta_features(df):
    """Per-stock sensitivities, estimated only from days before t.
    Row t holds day t-1 values in r_intra / mkt_intra_1, so rolling over rows <= t
    uses days <= t-1. ndx_r1 on row t is the US move *before* day t, so it is
    shifted one row to pair it with the stock's day t-1 intraday return."""
    df = df.sort_values(["sid", "date"])
    g = df.groupby("sid", sort=False)
    beta_mkt, beta_us = [], []
    for _, d in g:
        beta_mkt.append(pd.DataFrame({
            "beta_mkt_60": _rolling_beta(d["r_intra"], d["mkt_intra_1"], 60, 30),
            "beta_mkt_250": _rolling_beta(d["r_intra"], d["mkt_intra_1"], 250, 120)}))
        b = {"beta_us_250": _rolling_beta(d["r_intra"], d["ndx_r1"].shift(1), 250, 120)}
        if "us_ndx_r1" in d:
            b["beta_usf_250"] = _rolling_beta(d["r_intra"], d["us_ndx_r1"].shift(1), 250, 120)
        beta_us.append(pd.DataFrame(b))
    df = df.join(pd.concat(beta_mkt)).join(pd.concat(beta_us))
    df["us_exp"] = df["beta_us_250"] * df["ndx_r1"]   # expected reaction to the (lagged) US move
    if "us_ndx_r1" in df:
        df["us_exp_fresh"] = df["beta_usf_250"] * df["us_ndx_r1"]
    return df.sort_values(["date", "sid"]).reset_index(drop=True)


# Market-wide inputs: the same value for every stock on a day (not ranked).
GLOBAL_FEATS = [
    "mkt_intra_1", "mkt_cc_1", "mkt_breadth_1",
    "spx_r1", "spx_r5", "ndx_r1", "ndx_r5", "twii_r1", "twii_r5", "kospi_r1", "kospi_r5",
    "vix", "vix_chg", "tx_oi", "tx_oi_chg", "dow", "days_since_global",
    "us_spx_r1", "us_ndx_r1", "us_spx_r5", "us_vix", "us_vix_chg",   # only with fresh_us=True
]

# Columns that are targets/labels, never inputs.
TARGETS = {"date", "sid", "r", "y", "r_rel", "r_res"}
NON_FEATURES = TARGETS  # old name, kept for compatibility


def add_rank_features(df):
    """Per-date percentile rank (centered at 0) of every stock-level factor -> xs_<name>."""
    stock_feats = [c for c in df.columns
                   if c not in TARGETS and c not in GLOBAL_FEATS and not c.startswith("xs_")]
    ranks = df.groupby("date")[stock_feats].rank(pct=True) - 0.5
    ranks.columns = [f"xs_{c}" for c in stock_feats]
    return pd.concat([df, ranks], axis=1)


def build_dataset(data_dir, sids, pred_dates=None, fresh_us=False):
    """The panel. `pred_dates` adds rows for dates after the data ends (factors from
    the last known day; r and y are NaN). `fresh_us` adds the most recent US
    session's moves (needs data/live/global/us_daily.csv)."""
    df = build_stock_frame(data_dir, sids)
    if pred_dates is not None:
        extra = []
        for sid in sids:
            d = load_stock(data_dir, sid)
            last = _stock_day_features(d).iloc[[-1]]
            for t in pred_dates:
                if t > d["date"].max():
                    row = last.copy()
                    row.insert(0, "sid", sid)
                    row.insert(0, "date", t)
                    extra.append(row)
        if extra:
            df = pd.concat([df, pd.concat(extra, ignore_index=True)], ignore_index=True)
    df = df.sort_values(["date", "sid"]).reset_index(drop=True)
    df = add_market_features(df)
    gf = global_features(data_dir)
    # Latest global row strictly before t. Row t-1 has Taiwan/Korea/TX_OI of day t-1;
    # its US columns are one session older (the data stores US closes one row late).
    df = pd.merge_asof(df, gf, left_on="date", right_on="gdate",
                       direction="backward", allow_exact_matches=False)
    if fresh_us:  # US sessions dated before t all closed by ~05:00 Taiwan time on t
        df = pd.merge_asof(df, fresh_us_features(data_dir), left_on="date", right_on="us_date",
                           direction="backward", allow_exact_matches=False).drop(columns=["us_date"])
    df["dow"] = df["date"].dt.dayofweek
    df["days_since_global"] = (df["date"] - df["gdate"]).dt.days
    df = df.drop(columns=["gdate"])
    df = add_beta_features(df)
    df = add_rank_features(df)
    # Target: return relative to that day's average.
    m = df.groupby("date")["r"].transform("mean")
    df["r_rel"] = df["r"] - m
    # Target with the stock's expected reaction to the market removed (beta from
    # earlier days only): stock-specific moves, no implicit market bet.
    df["r_res"] = df["r"] - df["beta_mkt_250"].fillna(1.0) * m
    return df


def feature_columns(df):
    """Every column a method may use as input (everything except TARGETS)."""
    return [c for c in df.columns if c not in TARGETS]


def _rank_against(base, other, cols):
    """Per date, the percentile position of `other` rows' values within the `base` rows' values
    (base ranks are pandas' average-tie pct ranks, centered); -> DataFrame like other[cols]."""
    out = np.full((len(other), len(cols)), np.nan)
    bg = {d: g for d, g in base.groupby("date")}
    pos = {d: idx for d, idx in other.groupby("date").indices.items()}
    for d, rows in pos.items():
        if d not in bg:
            continue
        B = bg[d][cols].to_numpy(dtype=float)
        O = other[cols].to_numpy(dtype=float)[rows]
        for j in range(len(cols)):
            b = np.sort(B[:, j][np.isfinite(B[:, j])])
            if not len(b):
                continue
            lo = np.searchsorted(b, O[:, j], "left")
            hi = np.searchsorted(b, O[:, j], "right")
            pct = np.minimum((lo + (hi - lo + 1) / 2) / len(b), 1.0)
            out[rows, j] = np.where(np.isfinite(O[:, j]), pct - 0.5, np.nan)
    return pd.DataFrame(out, index=other.index, columns=[f"xs_{c}" for c in cols])


def build_wide_dataset(data_dir, sids, wide_dir, extra_sids, fresh_us=False, min_value=20e6):
    """The usual panel for `sids`, plus training rows for `extra_sids` (price files in
    wide_dir/market/, src/data_sources/wide.py). Everything defined across stocks stays defined
    on `sids`, so their rows are exactly build_dataset()'s: the market inputs (mkt_*) and the
    targets' market mean come from `sids`, and an extra stock's xs_* rank is its position
    within `sids`' values that day. Extra rows need the previous day's traded value >= min_value
    (TWD) and trades on each of the previous 5 days (Phoenix's liquidity rule)."""
    base = build_dataset(data_dir, sids, fresh_us=fresh_us)
    ext = build_stock_frame(wide_dir, extra_sids)
    vals = pd.concat([load_stock(wide_dir, s)[["date", "sid", "turnover", "volume"]] for s in extra_sids])
    vals = vals.sort_values(["sid", "date"])
    g = vals.groupby("sid", sort=False)
    vals["liquid"] = (g["turnover"].shift(1) >= min_value) & (g["volume"].transform(
        lambda v: (v.shift(1) > 0).astype(float).rolling(5, min_periods=5).sum()) == 5)
    ext = ext.merge(vals[["date", "sid", "liquid"]], on=["date", "sid"], how="left")
    ext = ext[ext["liquid"].fillna(False)].drop(columns="liquid")
    day = base.groupby("date")[["mkt_intra_1", "mkt_cc_1", "mkt_breadth_1"]].first()
    ext = ext.merge(day, left_on="date", right_index=True, how="inner")
    gf = global_features(data_dir)
    ext = ext.sort_values("date")
    ext = pd.merge_asof(ext, gf, left_on="date", right_on="gdate", direction="backward", allow_exact_matches=False)
    if fresh_us:
        ext = pd.merge_asof(ext, fresh_us_features(data_dir), left_on="date", right_on="us_date",
                            direction="backward", allow_exact_matches=False).drop(columns=["us_date"])
    ext["dow"] = ext["date"].dt.dayofweek
    ext["days_since_global"] = (ext["date"] - ext["gdate"]).dt.days
    ext = add_beta_features(ext.drop(columns=["gdate"]))
    stock_feats = [c[3:] for c in base.columns if c.startswith("xs_")]
    ext = pd.concat([ext.reset_index(drop=True),
                     _rank_against(base, ext.reset_index(drop=True), stock_feats)], axis=1)
    m = base.groupby("date")["r"].mean()
    mm = ext["date"].map(m)
    ext["r_rel"] = ext["r"] - mm
    ext["r_res"] = ext["r"] - ext["beta_mkt_250"].fillna(1.0) * mm
    ext = ext.reindex(columns=base.columns)
    return pd.concat([base, ext], ignore_index=True).sort_values(["date", "sid"]).reset_index(drop=True)
