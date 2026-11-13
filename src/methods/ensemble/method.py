"""Equal-weight blend of other methods (same target).

Each member's scores are standardized within each day, averaged, then rescaled to
the members' average spread on that day so the result stays in return units.
"""
from functools import partial

import numpy as np
import pandas as pd

from src.core.method import Method


def combine(df, outputs):
    zs, sds = [], []
    for s in outputs:
        s = pd.Series(np.asarray(s, dtype=float), index=df.index)
        g = s.groupby(df["date"])
        sd = g.transform("std")
        zs.append((s - g.transform("mean")) / (sd + 1e-12))
        sds.append(sd)
    # rescale by the members' average spread on the same day, so backtest and live agree
    return (sum(zs) / len(zs) * (sum(sds) / len(sds))).to_numpy()


class EnsembleMethod(Method):
    def __init__(self, members, target):
        self.members, self.target = list(members), target

    def fit(self, train, feats):
        from src.core import registry   # imported here to avoid a circular import
        self.fitted = [registry.get(m).fit(train, feats) for m in self.members]
        return self

    def predict(self, test, feats):
        return combine(test, [m.predict(test, feats) for m in self.fitted])


VARIANTS = {
    "ens_res": partial(EnsembleMethod, ["ridge_res", "lgbm_res", "mlp_res"], "r_res"),
    "ens_xs": partial(EnsembleMethod, ["ridge_xs", "lgbm_xs", "mlp_xs"], "r_rel"),
    "boost_ens": partial(EnsembleMethod, ["lgbm_res_bag", "xgb_res_bag", "cat_res_bag"], "r_res"),
}
