"""LightGBM on the factor pool (data/factors/registry.csv) instead of the hand-coded panel.

Same model and settings as methods/lightgbm, so a comparison with lgbm_res isolates the
effect of the inputs (correlation-gated pool incl. cross-market factors vs ~120 features).
"""
from functools import partial

import lightgbm as lgb

from src.core.method import Method, training_target
from src.methods.lightgbm.method import PARAMS


class FactorLightGBM(Method):
    inputs = "factors"

    def __init__(self, target="r_res", seeds=(0,), **params):
        """seeds: one model per random seed, predictions averaged (as lgbm_res_bag)."""
        self.target, self.seeds, self.params = target, tuple(seeds), {**PARAMS, **params}

    def fit(self, train, feats):
        self.cols = feats
        d, y = training_target(train, self.target)
        self.ms = [lgb.LGBMRegressor(**{**self.params, "random_state": s}).fit(d[self.cols], y)
                   for s in self.seeds]
        return self

    def predict(self, test, feats):
        return sum(m.predict(test[self.cols]) for m in self.ms) / len(self.ms)


BAG = (0, 1, 2, 3, 4)
VARIANTS = {
    "flgbm_res": partial(FactorLightGBM, target="r_res"),               # live pool (Phase 1/2)
    "flgbm_res_bag": partial(FactorLightGBM, target="r_res", seeds=BAG),
}


def _pool_variant(pool, seeds=(0,)):
    cls = type(f"FactorLightGBM_{pool}", (FactorLightGBM,), {"vintage": pool})
    return partial(cls, target="r_res", seeds=seeds)


VARIANTS["flgbm_res_report"] = _pool_variant("report")   # report pool: 2024 onward is out of sample


def _plus_variant(pool, seeds=BAG):
    """lgbm_res_bag's ~120 hand-coded inputs plus the pool's columns."""
    cls = type(f"LightGBMPlus_{pool}", (FactorLightGBM,), {"vintage": pool, "inputs": "both"})
    return partial(cls, target="r_res", seeds=seeds)


VARIANTS["lgbm_plus_bag"] = _plus_variant("live")            # Phase 2 candidate
VARIANTS["lgbm_plus_report_bag"] = _plus_variant("report")   # its honest backtest (2024 onward)
VARIANTS["flgbm_res_report_bag"] = _pool_variant("report", BAG)
# Per experiment pool in data/factors/: flgbm_<pool> (seed 0) and flgbm_bag_<pool> (5 seeds).
# Compare pools with the bags: on one pool, seed 0 vs seed 1 alone differ by 1.8 bps/day (t 2.8).
from src.core.factors import ROOT as _FACTORS  # noqa: E402
for _d in sorted(_FACTORS.glob("*")) if _FACTORS.exists() else []:
    if (_d / "registry.csv").exists() and _d.name not in ("live", "report"):
        VARIANTS[f"flgbm_{_d.name}"] = _pool_variant(_d.name)
        VARIANTS[f"flgbm_bag_{_d.name}"] = _pool_variant(_d.name, BAG)
        VARIANTS[f"lgbm_plus_{_d.name}"] = _plus_variant(_d.name)      # 120 features + this pool, 5 seeds


# ---------------------------------------------------------------- diagnostics (Nov 12)
# Why did 27 extra Phoenix factors lower LightGBM's score while raising ridge's?
#   placebo: the official report pool + 27 columns of pure noise (each with its daily rank, as
#            real stock factors get). If LightGBM drops about as much, the loss is dilution /
#            noise fitting, not the factors themselves.
#   full:    every column in every tree (colsample_bytree 1.0) instead of a random half.
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_NOISE = {}


def _noise_grid(sids, n, seed=12345):
    """Fixed noise on a business-day calendar: half iid, half a 20-day moving average (persistent
    like a real factor). Depends only on the calendar, so train and test rows agree."""
    key = (tuple(sids), n, seed)
    if key not in _NOISE:
        days = pd.bdate_range("2019-01-01", "2027-12-31")
        z = np.random.default_rng(seed).standard_normal((len(days), len(sids), n))
        half = n // 2
        sm = pd.DataFrame(z[:, :, half:].reshape(len(days), -1)).rolling(20, min_periods=1).mean().to_numpy()
        z[:, :, half:] = sm.reshape(len(days), len(sids), n - half)
        _NOISE[key] = (days, {s: i for i, s in enumerate(sids)}, z)
    return _NOISE[key]


class PlaceboLightGBM(FactorLightGBM):
    vintage = "report"
    n_noise = 27

    def _augment(self, df, feats):
        sids = sorted(map(str, df["sid"].unique())) if not hasattr(self, "_sids") else self._sids
        self._sids = sids
        days, pos, z = _noise_grid(sids, self.n_noise)
        di = days.get_indexer(pd.to_datetime(df["date"]))
        si = np.array([pos.get(str(s), -1) for s in df["sid"]])
        ok = (di >= 0) & (si >= 0)
        vals = np.full((len(df), self.n_noise), np.nan)
        vals[ok] = z[di[ok], si[ok]]
        cols = {f"NOISE{k:02d}": vals[:, k] for k in range(self.n_noise)}
        out = df.assign(**cols)
        for k in range(self.n_noise):
            c = f"NOISE{k:02d}"
            out[f"xs_{c}"] = out.groupby("date")[c].rank(pct=True) - 0.5
        extra = [f"NOISE{k:02d}" for k in range(self.n_noise)] + [f"xs_NOISE{k:02d}" for k in range(self.n_noise)]
        return out, list(feats) + extra

    def fit(self, train, feats):
        train, feats = self._augment(train, feats)
        return super().fit(train, feats)

    def predict(self, test, feats):
        test, _ = self._augment(test, feats)
        return super().predict(test, feats)


VARIANTS["flgbm_placebo27_report_bag"] = partial(PlaceboLightGBM, target="r_res", seeds=BAG)
VARIANTS["flgbm_full_report_bag"] = partial(_pool_variant("report", BAG), colsample_bytree=1.0)
if (_FACTORS / "report_expand_internship" / "registry.csv").exists():
    VARIANTS["flgbm_full_bag_report_expand_internship"] = partial(
        _pool_variant("report_expand_internship", BAG), colsample_bytree=1.0)
