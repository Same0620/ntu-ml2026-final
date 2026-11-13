"""XGBoost regression on every input, capacity matched to methods/lightgbm (for comparison)."""
from functools import partial

import xgboost as xgb

from src.core.method import Method, training_target

PARAMS = dict(
    n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=1000,   # depth 4 ~ 15 leaves
    subsample=0.7, colsample_bytree=0.5, reg_lambda=10.0, tree_method="hist", device="cpu", n_jobs=8,
    verbosity=0,   # CPU: ~3.5 s per fit here (faster than the GPU for this size) and deterministic
)


class XGBoostMethod(Method):
    def __init__(self, target="r_res", seeds=(0,), **params):
        """seeds: one model per random seed, predictions averaged."""
        self.target, self.seeds = target, tuple(seeds)
        self.params = {**PARAMS, **params}

    def fit(self, train, feats):
        self.cols = feats
        d, y = training_target(train, self.target)
        X = d[self.cols].to_numpy(dtype="float32")
        self.ms = [xgb.XGBRegressor(**{**self.params, "random_state": s}).fit(X, y) for s in self.seeds]
        return self

    def predict(self, test, feats):
        X = test[self.cols].to_numpy(dtype="float32")
        return sum(m.predict(X) for m in self.ms) / len(self.ms)


VARIANTS = {
    "xgb_res": partial(XGBoostMethod, target="r_res"),
    "xgb_res_bag": partial(XGBoostMethod, target="r_res", seeds=(0, 1, 2, 3, 4)),
}
