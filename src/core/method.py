"""The contract every method in src/methods/ follows, plus small shared helpers.

A method is one complete pipeline: which inputs it uses, what it learns, and how its
scores become 0/1. It never loads data or writes files; scripts do that and call:

    m = registry.get("lgbm_res")      # a fresh, unfitted instance
    m.fit(train, feats)               # train: panel rows before the prediction date
    s = m.predict(test, feats)        # one number per test row (higher = more likely up)
    yhat = decisions.decide(test, s, m_hat, m.rule, m.target)

`train` / `test` are slices of the panel from core.features.build_dataset();
`feats` lists every usable input column. A method may use any subset.
"""
import numpy as np


class Method:
    name = None                # set by the registry from the VARIANTS key
    target = "r_res"           # what predict() estimates: "r", "r_rel" or "r_res" (see features.py)
    rule = "beta_neutral"      # how scores become 0/1 (see core/decisions.py)
    market = "drift"           # market model for rule "ev" (see core/market.py)
    inputs = "features"        # which panel it trains on: "features" (core/features.py)
                               # or "factors" (the factor pool, core/factors.py)
    vintage = "live"           # which factor pool, for inputs == "factors" (core/factors.py VINTAGES)

    def fit(self, train, feats):
        raise NotImplementedError

    def predict(self, test, feats):
        raise NotImplementedError

    def __repr__(self):
        return f"<method {self.name}: target={self.target}, rule={self.rule}>"


def rank_features(feats):
    """The per-day rank versions (xs_*) of the stock-level factors."""
    return [f for f in feats if f.startswith("xs_")]


def training_target(train, col="r_res", clip=0.005):
    """Rows with a known target, and the target clipped at the 0.5% / 99.5% quantiles."""
    d = train.dropna(subset=[col])
    lo, hi = d[col].quantile([clip, 1 - clip])
    return d, np.asarray(d[col].clip(lo, hi).to_numpy())
