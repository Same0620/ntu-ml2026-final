"""Walk-forward evaluation and metrics.

walk_forward(): for each month, fit a fresh method on all rows before the month's
first day, predict that month. Nothing from the test month reaches training.
"""
import numpy as np
import pandas as pd

from src.core import registry

PHASE1_KNOWN = ("2026-06", "2026-07", "2026-08")
KEEP = ["date", "sid", "r", "y", "beta_mkt_250"]   # columns kept with predictions


def walk_forward(method_name, df, feats, sids, months):
    """-> rows of `sids` in `months` with columns KEEP + s (score) + month."""
    out = []
    for mo in months:
        train = df[df["date"] < mo.start_time]
        test = df[(df["date"] >= mo.start_time) & (df["date"] <= mo.end_time) & df["sid"].isin(sids)]
        m = registry.get(method_name).fit(train, feats)
        out.append(test[KEEP].assign(s=m.predict(test, feats), month=str(mo)))
    return pd.concat(out, ignore_index=True)


def walk_forward_market(day, model_cls, months):
    out = []
    for mo in months:
        train = day[day.index < mo.start_time]
        test = day[(day.index >= mo.start_time) & (day.index <= mo.end_time)]
        out.append(model_cls().fit(train).predict(test))
    return pd.concat(out)


def summarize(p):
    """p: rows with date, month, r, yhat. Returns metrics (scores in bps):
    bps          average daily score
    mkt_beta     sensitivity of the daily score to the market move (0 = no market bet)
    t_stat       mean / sd * sqrt(days) of the daily score
    daily_sd     day-to-day spread of the score
    months_pos   share of months with a positive score
    stock_part / mkt_part   the score split into stock picking and market bet
    frac_up      average share of 1s
    jun_aug26    score on the Phase 1 dates the zip has answers for
    y<year>      average score per year
    """
    p = p.assign(c=(2 * p["yhat"] - 1) * p["r"])
    g = p.groupby("date")
    score_t, m_t, f_t = g["c"].mean(), g["r"].mean(), g["yhat"].mean()
    mkt_t = m_t * (2 * f_t - 1)
    month_t = g["month"].first()
    monthly = score_t.groupby(month_t).mean()
    yearly = score_t.groupby(score_t.index.year).mean()
    known = month_t.isin(PHASE1_KNOWN)
    res = dict(
        bps=1e4 * score_t.mean(),
        mkt_beta=np.cov(score_t, m_t)[0, 1] / m_t.var(),
        t_stat=score_t.mean() / score_t.std() * np.sqrt(len(score_t)),
        daily_sd=1e4 * score_t.std(),
        months_pos=(monthly > 0).mean(),
        stock_part=1e4 * (score_t - mkt_t).mean(),
        mkt_part=1e4 * mkt_t.mean(),
        frac_up=f_t.mean(),
        jun_aug26=1e4 * score_t[known].mean(),
    )
    res.update({f"y{y}": 1e4 * v for y, v in yearly.items()})
    return res


def daily_ic(p, col="s"):
    """Average over days of the rank correlation between `col` and the return r."""
    rs = p.groupby("date")[col].rank()
    rr = p.groupby("date")["r"].rank()
    return pd.concat([rs, rr], axis=1).groupby(p["date"]).corr().iloc[0::2, 1].mean()


def score(yhat, r):
    """Competition score of 0/1 predictions against returns (raw units, not bps)."""
    return float(np.mean((2 * np.asarray(yhat) - 1) * np.asarray(r)))
