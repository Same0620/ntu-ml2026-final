"""Market models: predict the day's average move m_t of the 50 stocks.

Used by the decision rules "ev" (up iff beta * m_hat + predicted stock move > 0) and "gated"
(all 1s / all 0s on the days a gated model has a view, see core/decisions.py).
Interface: Model().fit(day) -> self, .predict(day) -> Series of m_hat by date,
where `day` comes from daily_market(): one row per date, global inputs + column m.
Evaluation of these models: scripts/market_timing.py.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.features import GLOBAL_FEATS


def daily_market(df, sids):
    """One row per date: global inputs and the average intraday return m of `sids`."""
    d = df[df["sid"].isin(sids)]
    day = d.groupby("date")[[f for f in GLOBAL_FEATS if f in d]].first()
    day["m"] = d.groupby("date")["r"].mean()
    return day


class MarketZero:
    """No market view."""
    name = "zero"

    def fit(self, day):
        return self

    def predict(self, day):
        return pd.Series(0.0, index=day.index)


class MarketDrift:
    """Average market intraday return over the last 250 training days."""
    name = "drift"

    def fit(self, day):
        self.mu = day["m"].dropna().iloc[-250:].mean()
        return self

    def predict(self, day):
        return pd.Series(self.mu, index=day.index)


class MarketRidge:
    """Ridge regression of the day's market move on overnight/global inputs
    (plus the latest US session's moves when the panel has them)."""
    name = "ridge"
    num = ["tx_oi_chg", "vix_chg", "ndx_r1", "spx_r1", "twii_r1", "kospi_r1",
           "mkt_cc_1", "mkt_intra_1", "vix", "us_spx_r1", "us_ndx_r1", "us_vix_chg"]

    def __init__(self, strength=1.0):
        self.strength = strength

    def fit(self, day):
        d = day.dropna(subset=["m"]).iloc[-1000:]
        self.cols = [c for c in self.num if c in d]
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), self.cols),
            ("dow", OneHotEncoder(handle_unknown="ignore"), ["dow"]),
        ])
        self.m = make_pipeline(pre, Ridge(alpha=self.strength * len(d)))
        self.m.fit(d[self.cols + ["dow"]], d["m"].clip(*d["m"].quantile([0.01, 0.99])))
        return self

    def predict(self, day):
        return pd.Series(self.m.predict(day[self.cols + ["dow"]]), index=day.index)


class MarketUsRev:
    """Last night's Nasdaq move times a slope fitted on the last 1000 days. Big US moves partly
    reverse during Taiwan's session (Taiwan opens on the news, then drifts back), so the slope is
    negative: after a US sell-off it predicts an up day."""
    name = "us_rev"

    def fit(self, day):
        self.col = "us_ndx_r1" if "us_ndx_r1" in day else "ndx_r1"   # latest US session if available
        d = day.dropna(subset=["m", self.col]).iloc[-1000:]
        self.b = np.polyfit(d[self.col], d["m"].clip(*d["m"].quantile([0.01, 0.99])), 1)[0]
        return self

    def predict(self, day):
        return self.b * day[self.col].fillna(0)


class Gated:
    """A market model's call on its most confident days only: m_hat where |m_hat| is at least the
    q-quantile of its own |m_hat| over its last 1000 training days, 0 (no view) elsewhere.
    With q = 0.9 it speaks on about 1 day in 10. Meant for decision rule "gated"."""
    gated = True

    def __init__(self, base, q=0.9):
        self.base_cls, self.q = base, q

    def fit(self, day):
        self.base = self.base_cls().fit(day)
        self.threshold = self.base.predict(day.dropna(subset=["m"]).iloc[-1000:]).abs().quantile(self.q)
        return self

    def predict(self, day):
        p = self.base.predict(day)
        return p.where(p.abs() >= self.threshold, 0.0)


class MarketUsRevGated90(Gated):
    """us_rev, only on the 10% of nights with the biggest US moves (Phase 2 default market model)."""
    name = "us_rev_g90"

    def __init__(self):
        super().__init__(MarketUsRev, 0.9)


MARKET_MODELS = {m.name: m for m in (MarketZero, MarketDrift, MarketRidge, MarketUsRev, MarketUsRevGated90)}
