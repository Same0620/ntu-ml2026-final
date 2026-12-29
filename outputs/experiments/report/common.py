"""Shared pieces of the report experiments (plan: PLAN.md)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import _setup  # noqa: E402,F401

from src.core.decisions import decide  # noqa: E402
from src.core.market import MarketUsRevGated90  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"            # gitignored: panels and predictions
STAGE1 = ("2026-06-01", "2026-09-30")
STAGE2 = ("2026-11-16", "2026-12-24")
WF_MONTHS = pd.period_range("2022-01", "2026-10", freq="M")
KEEP = ["date", "sid", "r", "y", "beta_mkt_250"]


def panel(kind="features"):
    """-> (panel, input columns, scored stocks, daily market frame); built once by build_panels.py"""
    return pd.read_pickle(CACHE / f"panel_{kind}{os.environ.get('REPORT_PANEL', '')}.pkl")


def swan_days(m, k=4.0, window=250, min_periods=20):
    """Dates with |m_t| > k * 1.4826 * MAD of the previous `window` days (day t excluded)."""
    m = m.dropna()
    prev = m.shift(1).rolling(window, min_periods=min_periods)
    mad = prev.apply(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))), raw=True)   # row 0 of the shift is NaN
    return m.index[(m.abs() > k * 1.4826 * mad).to_numpy()]


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    n, e = len(x), x - x.mean()
    v = e @ e / n + 2 * sum((1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lag + 1))
    return x.mean() / np.sqrt(v / n)


def daily(p, rule="beta_neutral_cap", day=None, target="r_res", gate="month", parts=False):
    """Daily competition score (bps) of predictions p under a decision rule.
    gate: how the market gate is fitted, "month" (at the start of each month), "day" (every morning) or a
    date (once, on the days before it). parts=True also returns the market bet, stock picking and count of 1s."""
    m_hat = None
    if rule == "gated_up_cap":
        dates = pd.DatetimeIndex(sorted(p["date"].unique()))
        cuts = {"month": dates.to_period("M").start_time, "day": dates}.get(gate) if isinstance(gate, str) else None
        cuts = pd.DatetimeIndex([gate] * len(dates)) if cuts is None else cuts
        out = [MarketUsRevGated90().fit(day[day.index < c]).predict(day.loc[dates[cuts == c]]) for c in cuts.unique()]
        m_hat = pd.concat(out)
    yhat = pd.Series(decide(p, p["s"], m_hat, rule, target), index=p.index)
    score = 1e4 * ((2 * yhat - 1) * p["r"]).groupby(p["date"]).mean()
    if not parts:
        return score
    up, m = yhat.groupby(p["date"]).mean(), 1e4 * p.groupby("date")["r"].mean()
    market = (2 * up - 1) * m
    return pd.DataFrame(dict(score=score, market=market, picking=score - market, n_up=yhat.groupby(p["date"]).sum()))
