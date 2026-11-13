"""CatBoost regression on every input (symmetric trees), capacity matched to methods/lightgbm."""
from functools import partial

from catboost import CatBoostRegressor

from src.core.method import Method, training_target

PARAMS = dict(
    iterations=300, learning_rate=0.03, depth=4, l2_leaf_reg=10.0, rsm=0.5,   # rsm = column sampling
    bootstrap_type="Bernoulli", subsample=0.7, loss_function="RMSE",
    thread_count=4, verbose=0, allow_writing_files=False,
)


class CatBoostMethod(Method):
    def __init__(self, target="r_res", seeds=(0,), **params):
        self.target, self.seeds, self.params = target, tuple(seeds), {**PARAMS, **params}

    def fit(self, train, feats):
        self.cols = feats
        d, y = training_target(train, self.target)
        X = d[self.cols].to_numpy(dtype="float32")
        self.ms = [CatBoostRegressor(**{**self.params, "random_seed": s}).fit(X, y) for s in self.seeds]
        return self

    def predict(self, test, feats):
        X = test[self.cols].to_numpy(dtype="float32")
        return sum(m.predict(X) for m in self.ms) / len(self.ms)


VARIANTS = {
    "cat_res": partial(CatBoostMethod, target="r_res"),
    "cat_res_bag": partial(CatBoostMethod, target="r_res", seeds=(0, 1, 2, 3, 4)),
}
