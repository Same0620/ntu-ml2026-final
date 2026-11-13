"""Baseline with no learning: rank stocks by their trailing 250-day mean intraday return."""
from src.core.method import Method


class DriftRank(Method):
    target = "r_rel"
    rule = "balanced"

    def fit(self, train, feats):
        return self

    def predict(self, test, feats):
        return 1e-3 * test["xs_intra_mean_250"].fillna(0).to_numpy()


VARIANTS = {"drift_rank": DriftRank}
