"""Ridge regression on the per-day ranks (xs_*) of every stock-level factor."""
from functools import partial

from sklearn.linear_model import Ridge

from src.core.method import Method, rank_features, training_target


class RidgeMethod(Method):
    def __init__(self, target="r_res", alpha=3e3):
        self.target, self.alpha = target, alpha

    def fit(self, train, feats):
        self.cols = rank_features(feats)
        d, y = training_target(train, self.target)
        self.m = Ridge(alpha=self.alpha).fit(d[self.cols].fillna(0), y)
        return self

    def predict(self, test, feats):
        return self.m.predict(test[self.cols].fillna(0))


VARIANTS = {
    "ridge_res": partial(RidgeMethod, target="r_res"),
    "ridge_xs": partial(RidgeMethod, target="r_rel"),
}
