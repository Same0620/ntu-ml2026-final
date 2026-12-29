"""Ridge in which every stock has its own weights, pulled toward common ones. 2022-2024, quarterly refits.   python hier.py"""
import numpy as np
import pandas as pd

from common import CACHE, KEEP, daily, nw_t, panel
from explore import QUARTERS
from src.core.evaluation import daily_ic
from src.core.method import rank_features, training_target

A, GRID = 3e3, (1e2, 3e2, 1e3, 3e3, 1e4, 1e5)


def design(d, cols):
    return np.c_[d[cols].fillna(0).to_numpy(float), np.ones(len(d)) * .3]      # last column: the stock's own level


def fit(d, y, cols, bs):
    """min sum_s |y_s - X_s (w0 + v_s)|^2 + A |w0|^2 + b sum_s |v_s|^2, solved exactly -> {b: (w0, {stock: v_s})}"""
    X, mu, I = design(d, cols), y.mean(), np.eye(len(cols) + 1)
    G = {s: (X[i].T @ X[i], X[i].T @ (y[i] - mu)) for s, i in d.reset_index(drop=True).groupby("sid").indices.items()}
    out = {}
    for b in bs:
        inv = {s: np.linalg.inv(g + b * I) for s, (g, _) in G.items()}
        w0 = np.linalg.solve(sum(b * g @ inv[s] for s, (g, _) in G.items()) + A * I, sum(b * inv[s] @ h for s, (_, h) in G.items()))
        out[b] = (mu, w0, {s: inv[s] @ (h - g @ w0) for s, (g, h) in G.items()})
    return out


def predict(m, d, cols):
    mu, w0, v = m
    W = np.stack([w0 + v.get(s, 0) for s in d["sid"]])
    return mu + (design(d, cols) * W).sum(1)


if __name__ == "__main__":
    df, feats, sids, _ = panel()
    df, cols, out, used = df[df["date"] < "2025-01-01"], rank_features(feats), [], []
    for q in QUARTERS:
        d, y = training_target(df[df["date"] < q.start_time], "r_res")
        d, y = d.reset_index(drop=True), np.asarray(y, float)
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        new = (d["date"] >= np.sort(d["date"].unique())[-250]).to_numpy()
        ms = fit(d[~new], y[~new], cols, GRID)
        c = {b: np.corrcoef(predict(m, d[new], cols), y[new])[0, 1] for b, m in ms.items()}
        b = max(c, key=c.get)
        used.append(b)
        out.append(te[KEEP].assign(s=predict(fit(d, y, cols, (b,))[b], te, cols), month=str(q)))
    p = pd.concat(out, ignore_index=True)
    p.to_pickle(CACHE / "preds/explore/hier.pkl")
    x = daily(p) - daily(pd.read_pickle(CACHE / "preds/explore/ridge_q.pkl"))
    print("penalties used:", pd.Series(used).value_counts().to_dict())
    print(f"hierarchical ridge {daily(p).mean():.2f}, IC {daily_ic(p):.3f}; minus ridge {x.mean():+.2f} (t {nw_t(x):.2f})", x.groupby(x.index.year).mean().round(2).to_dict())
