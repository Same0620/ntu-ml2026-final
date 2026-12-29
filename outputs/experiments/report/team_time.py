"""Fit time of approaches G and H (amendment 7): the authors' estimators and settings, timed on our own inputs of the same shape.

    REPORT_PANEL=_final python -X utf8 -W ignore team_time.py      -> tables/team_time.csv

The authors stored no timing and their run script needs fork (Linux). We therefore time the same scikit-learn estimators with the same
hyperparameters on our panel: rows of the 100 stocks from 2020-06-01 to 2026-05-29 (the authors' training window), 41 rank inputs for G's stock layer,
35 for its market ridge (one row per day) and 54 for H. The targets are ours scaled as theirs. These are timings, not scores.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from common import HERE, panel

df, feats, sids, day = panel()
d = df[(df["date"] >= "2020-06-01") & (df["date"] < "2026-06-01") & df["r"].notna()]
ranks = [f for f in feats if f.endswith("_rk")] or feats
num = d[feats].select_dtypes("number")
X = num.to_numpy(np.float64)
rng = np.random.default_rng(0)
cols = rng.permutation(X.shape[1])
y = (d["r"] / d.groupby("sid")["r"].transform(lambda s: s.rolling(20, min_periods=10).std().shift(1)).clip(lower=1e-3)).clip(-5, 5).fillna(0).to_numpy()
rows = []


def clock(name, fn, rep=1):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    rows.append(dict(part=name, seconds=float(np.median(t)), rows=len(X)))
    print(f"{name:42s} {np.median(t):8.2f} s")


Xg, Xh = X[:, cols[:41]], np.nan_to_num(X[:, cols[:54]])
Xg0 = np.nan_to_num(Xg)
clock("G stock layer: boosted trees, 3 seeds", lambda: [HistGradientBoostingRegressor(max_leaf_nodes=4, min_samples_leaf=10000, max_iter=720, learning_rate=.05, max_features=.5,
                                                                                    l2_regularization=1.0, early_stopping=False, random_state=s).fit(Xg, y) for s in range(3)])
clock("G stock layer: extra trees", lambda: ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2000, max_features=.3, random_state=0).fit(Xg0, y))
clock("G stock layer: MLP", lambda: MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True, validation_fraction=.15, max_iter=200, random_state=0).fit(Xg0, 100 * y))
nd = d["date"].nunique()
clock("G market layer: ridge", lambda: Ridge(alpha=100, fit_intercept=False).fit(rng.normal(size=(nd, 35)), rng.normal(size=nd)), rep=5)
days = d["date"].to_numpy()
ud = np.unique(days)


def bag():
    for k in range(10):
        keep = np.isin(days, np.random.default_rng(1000 + k).choice(ud, int(.7 * len(ud)), replace=False))
        MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", alpha=30, batch_size=1024, learning_rate_init=1e-3, max_iter=12, tol=0, random_state=k).fit(Xh[keep], y[keep])


clock("H: 10 MLPs, 12 epochs, 70% of days each", bag)
t = pd.DataFrame(rows)
t.loc[len(t)] = dict(part="G total", seconds=t["seconds"].iloc[:4].sum(), rows=len(X))
t.to_csv(HERE / "tables" / "team_time.csv", index=False)
print(t.to_string(index=False), "\ncolumns available:", X.shape[1], "days:", nd)
