"""Does betting on the market's direction pay? (market-timing test)

The day's score splits into a market bet and stock picking:
    score_t = m_t * (2 * frac_up_t - 1)  +  stock part,   m_t = average open->close return of the 50 stocks
Our methods keep the market bet near zero (rule beta_neutral). This script tests whether m_t can be
predicted from what is known before 09:00, and what adding a market bet would have done.

Market models (each predicts m_t; fixed in advance, nothing tuned on the test period):
  up         always up (= all 1s)                 drift   sign of the last 250 days' average m
  mom / rev  yesterday's market intraday move, continued / reversed
  us_rev     last night's Nasdaq move times a slope fitted on earlier days (the known partial reversal)
  ridge      core/market.py MarketRidge (overnight / global inputs)
  ridge_plus ridge + US semiconductor moves (SOX, TSM ADR, NVDA) and yesterday's average opening gap
  logit      logistic regression on the ridge_plus inputs, predicts P(m_t > 0)
  lgbm       small LightGBM regressor on the ridge_plus inputs
Strategies, each with every market model:
  all_in     all 1s if the model says up, else all 0s (pure market bet)
  tilt       stock picking with a lean: the top 75% of stock scores -> 1 on predicted-up days, top 25% otherwise
  ev         core/decisions.py rule ev: 1 iff beta * m_hat + stock score > 0
plus `neutral` (the current rule, beta_neutral). Stock scores: lgbm_res_bag.

Periods: monthly walk-forward Jan 2022 - Oct 2026 (stock scores from outputs/backtests/fresh_us/
lgbm_res_bag.pkl), and the 21 scored practice sessions Oct 12 - Nov 11 with daily retraining (stock
scores from outputs/phase2_replay/predictions.csv; run scripts/replay_phase2.py first).

Usage:  python scripts/market_timing.py
Writes outputs/market_timing/{timing.csv, gates.csv, strategies.csv, daily.csv}.
"""
import _setup  # noqa: F401

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core import paths
from src.core.data import load_info
from src.core.decisions import decide
from src.core.market import MarketDrift, MarketRidge, daily_market
from src.core.panels import build_panel

OUT = paths.OUTPUTS / "market_timing"
PRACTICE = ("2026-10-12", "2026-11-11")   # sessions scored on the site so far
SESSIONS = 29                              # graded sessions, Nov 16 - Dec 24


# ----------------------------------------------------------------------------- day-level inputs
def day_frame(data):
    info = load_info(data)
    df, _ = build_panel("features", data, info["Top100@Y"], fresh_us=True)
    sids = info["Top50@Y"]
    day = daily_market(df, sids)
    d50 = df[df["sid"].isin(sids)]
    day["mkt_gap_1"] = d50.groupby("date")["r_gap"].mean()            # yesterday's average opening gap
    u = pd.read_csv(data / "global" / "us_markets.csv", parse_dates=["us_date"]).sort_values("us_date")
    us = pd.DataFrame({"us_date": u["us_date"], "us_sox_r1": u["^SOX"].pct_change(fill_method=None),
                       "us_tsm_r1": u["TSM"].pct_change(fill_method=None), "us_nvda_r1": u["NVDA"].pct_change(fill_method=None)})
    day = pd.merge_asof(day.reset_index(), us, left_on="date", right_on="us_date",   # US sessions before t
                        direction="backward", allow_exact_matches=False).drop(columns="us_date")
    return df, day.set_index("date")


BASE = MarketRidge.num
PLUS = BASE + ["us_sox_r1", "us_tsm_r1", "us_nvda_r1", "mkt_gap_1"]


def _pre(cols):
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cols),
        ("dow", OneHotEncoder(handle_unknown="ignore"), ["dow"])])


class Up:
    def fit(self, day): return self
    def predict(self, day): return pd.Series(1e-4, index=day.index)


class Lag:
    """+/- yesterday's market intraday move."""
    def __init__(self, sign): self.sign = sign
    def fit(self, day): return self
    def predict(self, day): return self.sign * day["mkt_intra_1"].fillna(0)


class UsRev:
    def fit(self, day):
        d = day.dropna(subset=["m", "us_ndx_r1"]).iloc[-1000:]
        self.b = np.polyfit(d["us_ndx_r1"], d["m"].clip(*d["m"].quantile([0.01, 0.99])), 1)[0]
        return self
    def predict(self, day): return self.b * day["us_ndx_r1"].fillna(0)


class RidgePlus(MarketRidge):
    num = PLUS


class Logit:
    def fit(self, day):
        d = day.dropna(subset=["m"]).iloc[-1000:]
        self.m = make_pipeline(_pre(PLUS), LogisticRegression(C=0.05, max_iter=2000))
        self.m.fit(d[PLUS + ["dow"]], (d["m"] > 0).astype(int))
        self.scale = d["m"].abs().mean()
        return self
    def predict(self, day):
        return pd.Series((self.m.predict_proba(day[PLUS + ["dow"]])[:, 1] - 0.5) * self.scale, index=day.index)


class Lgbm:
    def fit(self, day):
        d = day.dropna(subset=["m"])
        self.m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=50,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10,
                                   verbose=-1, random_state=0, n_jobs=4)
        self.m.fit(d[PLUS + ["dow"]], d["m"].clip(*d["m"].quantile([0.01, 0.99])))
        return self
    def predict(self, day): return pd.Series(self.m.predict(day[PLUS + ["dow"]]), index=day.index)


MODELS = {"up": Up, "drift": MarketDrift, "mom": lambda: Lag(1), "rev": lambda: Lag(-1), "us_rev": UsRev,
          "ridge": MarketRidge, "ridge_plus": RidgePlus, "logit": Logit, "lgbm": Lgbm}


GATED = ["us_rev", "ridge", "ridge_plus", "logit", "lgbm"]   # models with a confidence (|m_hat|) to gate on
QS = (0.8, 0.9)                                                # gate: |m_hat| above this quantile of training days


def forecasts(day, dates, step):
    """m_hat for `dates`, refitted per month (step='M') or per day (step='D') on earlier days only.
    Also, for GATED models, the |m_hat| thresholds (quantiles QS of the fitted model's |m_hat| over its
    last 1000 training days) that define a 'confident' day."""
    out, thr = {}, {}
    groups = pd.Series(dates, index=dates).groupby(pd.DatetimeIndex(dates).to_period(step))
    for name, cls in MODELS.items():
        parts, tparts = [], []
        for per, ds in groups:
            train = day[day.index < per.start_time]
            mdl = cls().fit(train)
            parts.append(mdl.predict(day.loc[ds.to_numpy()]))
            if name in GATED:
                ins = mdl.predict(train.dropna(subset=["m"]).iloc[-1000:]).abs()
                tparts.append(pd.DataFrame({q: ins.quantile(q) for q in QS}, index=pd.DatetimeIndex(ds.to_numpy())))
        out[name] = pd.concat(parts)
        if tparts:
            thr[name] = pd.concat(tparts)
    return pd.DataFrame(out), thr


# ----------------------------------------------------------------------------- strategies
def tilt(p, frac):
    """Top `frac[date]` share of each day's stock scores -> 1."""
    f = p["date"].map(frac)
    rank = p.groupby("date")["s"].rank(ascending=False, method="first")
    n = p.groupby("date")["s"].transform("size")
    return (rank <= np.round(f * n)).astype(int).to_numpy()


def daily_scores(p, fc, thr):
    """p: stock rows with date, sid, r, s, beta_mkt_250. -> DataFrame date x strategy of daily scores."""
    res = {}

    def sc(yhat):
        return ((2 * np.asarray(yhat) - 1) * p["r"]).groupby(p["date"]).mean()

    neutral = decide(p, p["s"], None, "beta_neutral")
    res["neutral"] = sc(neutral)
    for name in fc:
        mh = fc[name]
        all_in = (p["date"].map(mh) > 0).astype(int).to_numpy()
        res[f"all_in|{name}"] = sc(all_in)
        res[f"tilt|{name}"] = sc(tilt(p, pd.Series(np.where(mh > 0, 0.75, 0.25), index=mh.index)))
        res[f"ev|{name}"] = sc(decide(p, p["s"], mh, "ev", "r_res"))
        for q in (thr[name].columns if name in thr else []):   # all-in on confident days, else neutral
            conf = p["date"].map(mh.abs() >= thr[name][q]).to_numpy(dtype=bool)
            res[f"gated{int(100 * q)}|{name}"] = sc(np.where(conf, all_in, neutral))
    return pd.DataFrame(res)


def gate_table(fc, thr, m):
    """How often each gate fires and how good the market call is on those days."""
    rows = {}
    for name in thr:
        for q in thr[name].columns:
            conf = fc[name].abs() >= thr[name][q]
            x = np.sign(fc[name][conf]) * m[conf]
            rows[f"gated{int(100 * q)}|{name}"] = dict(share_days=conf.mean(), hit=(x > 0).mean(),
                                                       timing_bps=1e4 * x.mean(), timing_t=x.mean() / x.std() * np.sqrt(len(x)))
    return pd.DataFrame(rows).T


def summary(d, practice):
    """d: date x strategy daily scores (backtest); practice: same for the practice sessions."""
    rows = {}
    for c in d:
        x, y = d[c].dropna(), practice[c].dropna()
        mo = x.groupby(x.index.to_period("M")).mean()
        rows[c] = dict(bps=1e4 * x.mean(), t=x.mean() / x.std() * np.sqrt(len(x)), sd_bps=1e4 * x.std(),
                       months_pos=(mo > 0).mean(),
                       **{f"y{yr}": 1e4 * v for yr, v in x.groupby(x.index.year).mean().items()},
                       practice_avg=y.mean(), practice_total=y.sum(),
                       total29_mean=SESSIONS * x.mean(), total29_sd=np.sqrt(SESSIONS) * x.std(),
                       p_total29_neg=(_roll(x, SESSIONS) < 0).mean(),
                       p_total29_ge_0p10=(_roll(x, SESSIONS) >= 0.10).mean())
    return pd.DataFrame(rows).T


def _roll(x, n):
    """Totals over every run of n consecutive sessions in the backtest (empirical, no normal approx)."""
    return x.rolling(n).sum().dropna()


def main():
    t0 = time.time()
    data = paths.data_dir()
    df, day = day_frame(data)

    # Backtest: monthly refits, stock scores from the cached walk-forward
    bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
    bt = bt[bt["month"] <= "2026-10"]
    dates = np.sort(bt["date"].unique())
    fc_bt, thr_bt = forecasts(day, dates, "M")
    d_bt = daily_scores(bt, fc_bt, thr_bt)

    # Practice sessions: daily refits, stock scores from the Phase 2 replay
    rp = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "predictions.csv", dtype={"sid": str}, parse_dates=["date"])
    rp = rp[(rp["method"] == "lgbm_res_bag") & rp["date"].between(*PRACTICE)].drop(columns=["method", "yhat"])
    rp = rp.merge(df[["date", "sid", "beta_mkt_250"]], on=["date", "sid"], how="left")
    pdates = np.sort(rp["date"].unique())
    fc_pr, thr_pr = forecasts(day, pdates, "D")
    d_pr = daily_scores(rp, fc_pr, thr_pr)

    m_bt, m_pr = day.loc[dates, "m"], day.loc[pdates, "m"]
    hit = pd.DataFrame({
        "hit_rate": (np.sign(fc_bt).eq(np.sign(m_bt), axis=0)).mean(),
        "timing_bps": 1e4 * np.sign(fc_bt).mul(m_bt, axis=0).mean(),
        "timing_t": np.sign(fc_bt).mul(m_bt, axis=0).pipe(lambda x: x.mean() / x.std() * np.sqrt(len(x))),
        "years_pos": np.sign(fc_bt).mul(m_bt, axis=0).groupby(m_bt.index.year).mean().gt(0).mean(),
        "practice_hit": (np.sign(fc_pr).eq(np.sign(m_pr), axis=0)).mean(),
        "practice_timing_avg": np.sign(fc_pr).mul(m_pr, axis=0).mean(),
    })

    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    print(f"{len(dates)} backtest days ({str(dates[0])[:10]} .. {str(dates[-1])[:10]}), "
          f"{len(pdates)} practice sessions; market sd {1e4 * m_bt.std():.0f} bps/day\n")
    print("Market direction (all 1s or all 0s on the model's sign): hit rate and score in bps/day")
    print(hit.round(3).to_string())
    hit.to_csv(OUT / "timing.csv")
    gt = gate_table(fc_bt, thr_bt, m_bt)
    print("\nConfident days only (backtest): share of days the gate fires, hit rate, market call in bps/day")
    print(gt.round(3).to_string())
    gt.to_csv(OUT / "gates.csv")

    s = summary(d_bt, d_pr)
    s.to_csv(OUT / "strategies.csv")
    cols = ["bps", "t", "sd_bps", "months_pos", "practice_avg", "practice_total",
            "total29_mean", "total29_sd", "p_total29_neg", "p_total29_ge_0p10"]
    print("\nStrategies (backtest in bps/day; practice and 29-session totals in leaderboard units):")
    print(s[cols].sort_values("bps", ascending=False).round(4).to_string())
    pd.concat({"backtest": d_bt, "practice": d_pr}).to_csv(OUT / "daily.csv")
    print(f"\nsaved {OUT.relative_to(paths.ROOT)}/timing.csv, strategies.csv, daily.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
