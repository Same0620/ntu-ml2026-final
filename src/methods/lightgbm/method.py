"""LightGBM regression on every input (raw factors, their ranks, market-wide inputs)."""
from functools import partial

import lightgbm as lgb

from src.core.method import Method, training_target

PARAMS = dict(
    objective="regression", learning_rate=0.03, n_estimators=300, num_leaves=15,
    min_child_samples=1000, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
    reg_lambda=10.0, verbose=-1, random_state=0, n_jobs=4,
)


class LightGBMMethod(Method):
    def __init__(self, target="r_res", seeds=(0,), **params):
        """seeds: one model per random seed, predictions averaged (seed bagging)."""
        self.target, self.seeds, self.params = target, tuple(seeds), {**PARAMS, **params}

    def fit(self, train, feats):
        self.cols = feats
        d, y = training_target(train, self.target)
        self.ms = [lgb.LGBMRegressor(**{**self.params, "random_state": s}).fit(d[self.cols], y)
                   for s in self.seeds]
        return self

    def predict(self, test, feats):
        return sum(m.predict(test[self.cols]) for m in self.ms) / len(self.ms)


class LightGBMCapped(LightGBMMethod):
    """Same model and scores; rule beta_neutral_cap (count of 1s kept within 18-34)."""
    rule = "beta_neutral_cap"


class LightGBMGated(LightGBMMethod):
    """Same model and scores; on the ~10% of nights with the biggest US moves, bet the whole market
    against the US move (all 1s after a US sell-off, all 0s after a US rally); otherwise beta_neutral.
    Evidence: scripts/market_timing.py (row gated90|us_rev)."""
    rule, market = "gated", "us_rev_g90"


class LightGBMCappedUp(LightGBMMethod):
    """Same model and scores; rule beta_neutral_cap, plus only the all-1s bet of LightGBMGated (after a big
    US sell-off). Evidence: outputs/experiments/cap_vs_g90/README.md."""
    rule, market = "gated_up_cap", "us_rev_g90"


VARIANTS = {
    "lgbm_res": partial(LightGBMMethod, target="r_res"),   # single seed (seed 0)
    "lgbm_xs": partial(LightGBMMethod, target="r_rel"),
    "lgbm_res_bag": partial(LightGBMMethod, target="r_res", seeds=(0, 1, 2, 3, 4)),
    "lgbm_res_bag_cap": partial(LightGBMCapped, target="r_res", seeds=(0, 1, 2, 3, 4)),   # no market bet
    "lgbm_res_bag_g90": partial(LightGBMGated, target="r_res", seeds=(0, 1, 2, 3, 4)),   # + market bet (not used)
    "lgbm_res_bag_cap_up": partial(LightGBMCappedUp, target="r_res", seeds=(0, 1, 2, 3, 4)),   # Phase 2 default (Nov 13)
}
