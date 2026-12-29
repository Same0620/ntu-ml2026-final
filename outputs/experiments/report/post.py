"""Output corrections (PLAN.md, amendment 4): cs, online, memory.   python post.py [confirm]"""
import sys

import numpy as np
import pandas as pd

from common import CACHE, daily, nw_t, panel

df, feats, sids, _ = panel()
LO, HI = ("2025-01-01", "2026-10-31") if sys.argv[1:] == ["confirm"] else ("2022-01-01", "2024-12-31")
X = df.pivot(index="date", columns="sid", values="r_cc")
X = X.sub(X.mean(axis=1), axis=0)                                  # row t holds day t-1
RES = df.pivot(index="date", columns="sid", values="r_res")


def back(p, S):
    return p[["date", "sid"]].merge(S.stack().rename("n").reset_index(), how="left")["n"].fillna(p["s"]).to_numpy()


def cs(S):
    out = []
    for mo in S.index.to_period("M").unique():
        C = X.loc[X.index < mo.start_time, S.columns].iloc[-250:].corr(min_periods=60).fillna(-1).to_numpy(copy=True)
        np.fill_diagonal(C, -9)
        W = np.zeros_like(C)
        np.put_along_axis(W, np.argsort(-C, axis=1)[:, :5], .2, axis=1)
        T = S[S.index.to_period("M") == mo]
        out.append(.7 * T + .3 * T.fillna(0).to_numpy() @ W.T)
    return pd.concat(out)


def online(S):
    E = (RES.reindex(index=S.index, columns=S.columns) - S).ewm(halflife=60, min_periods=20).mean().shift(1)     # errors up to day t-1
    E = E.sub(E.mean(axis=1), axis=0)
    out, ks = [], []
    for mo in S.index.to_period("M").unique():
        a = S.index < mo.start_time
        y, e = (RES.reindex(index=S.index, columns=S.columns) - S)[a].to_numpy().ravel(), E[a].to_numpy().ravel()
        ok = np.isfinite(y) & np.isfinite(e)
        k = (e[ok] @ y[ok]) / (e[ok] @ e[ok]) if len(np.unique(S.index[a].to_period("M"))) >= 3 else 0
        T = S.index.to_period("M") == mo
        out.append(S[T] + k * E[T].fillna(0))
        ks.append(k)
    print(f"   online: k mean {np.mean(ks):+.2f}, last {ks[-1]:+.2f}")
    return pd.concat(out)


def memory(S):
    Z = S.sub(S.mean(axis=1), axis=0).div(S.std(axis=1), axis=0)
    return (Z + .5 * Z.shift(1).fillna(Z) + .25 * Z.shift(2).fillna(Z)) / 1.75


for n in ("lgbm_bag", "ridge_res", "mlp_mse"):
    p = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob(f"{n}_20??-??_20??-??.pkl"))]).sort_values(["date", "sid"]).reset_index(drop=True)
    S = p.pivot(index="date", columns="sid", values="s")
    d = daily(p).loc[LO:HI]
    for f in (cs, online, memory):
        q = p.assign(s=back(p, f(S)))
        x = daily(q[q["date"].between(LO, HI)].reset_index(drop=True)) - d
        print(f"{n:10s} {f.__name__:7s} {d.mean() + x.mean():6.2f} vs {d.mean():6.2f}: {x.mean():+.2f} (t {nw_t(x):.2f})", x.groupby(x.index.year).mean().round(1).to_dict(), flush=True)
