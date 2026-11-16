"""Walk-forward fits of raw-return models (target r, rule sign). Run from the repo root:
    python outputs/redteam/fable_2026-11-16/fit.py ridge      (R1, R2, R3; seconds)
    python outputs/redteam/fable_2026-11-16/fit.py lgbm       (L1; ~15-30 min)
Writes preds_<name>.pkl (backtest rows: date, sid, r, y, beta_mkt_250, s, month) and
nov16_<name>.csv (scores for the 2026-11-16 file, model trained on everything through Nov 13)."""
import sys, time
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from src.core import paths
from src.core.data import load_info
from src.core.panels import build_panel
from src.core.method import Method, training_target
from src.core.evaluation import KEEP
from src.methods.ridge.method import RidgeMethod
from src.methods.lightgbm.method import LightGBMMethod

OUT = Path(__file__).resolve().parent
NOV16 = pd.Timestamp("2026-11-16")


class RidgeAll(Method):
    """Ridge on raw r with every input, standardized on the training rows."""
    def __init__(self, alpha=3e3):
        self.alpha = alpha

    def _x(self, d):
        z = (d[self.cols] - self.mu) / self.sd
        return z.clip(-5, 5).fillna(0).to_numpy()

    def fit(self, train, feats):
        self.cols = list(feats)
        d, y = training_target(train, "r")
        self.mu, self.sd = d[self.cols].mean(), d[self.cols].std().replace(0, 1)
        self.m = Ridge(alpha=self.alpha).fit(self._x(d), y)
        return self

    def predict(self, test, feats):
        return self.m.predict(self._x(test))


MAKERS = {
    "ridge_r_xs": lambda: RidgeMethod(target="r"),
    "ridge_r_all": lambda: RidgeAll(3e3),
    "ridge_r_all_hi": lambda: RidgeAll(3e5),
    "lgbm_r_bag": lambda: LightGBMMethod(target="r", seeds=(0, 1, 2, 3, 4)),
}
GROUPS = {"ridge": ["ridge_r_xs", "ridge_r_all", "ridge_r_all_hi"], "lgbm": ["lgbm_r_bag"]}

if __name__ == "__main__":
    names = GROUPS[sys.argv[1]]
    data = paths.data_dir(); info = load_info(data)
    df, feats = build_panel("features", data, info["Top100@Y"], pred_dates=[NOV16], fresh_us=True)
    top50 = info["Top50@Y"]
    months = pd.period_range("2022-01", "2026-10", freq="M")
    for n in names:
        t0 = time.time(); out = []
        for mo in months:
            train = df[df["date"] < mo.start_time]
            test = df[(df["date"] >= mo.start_time) & (df["date"] <= mo.end_time) & df["sid"].isin(top50)]
            m = MAKERS[n]().fit(train, feats)
            out.append(test[KEEP].assign(s=m.predict(test, feats), month=str(mo)))
        pd.concat(out, ignore_index=True).to_pickle(OUT / f"preds_{n}.pkl")
        train = df[df["date"] < NOV16]
        test = df[(df["date"] == NOV16) & df["sid"].isin(top50)]
        m = MAKERS[n]().fit(train, feats)
        test[["date", "sid", "beta_mkt_250"]].assign(s=m.predict(test, feats)).to_csv(OUT / f"nov16_{n}.csv", index=False)
        print(f"{n}: done in {time.time() - t0:.0f}s", flush=True)
