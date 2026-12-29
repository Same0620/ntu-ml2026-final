"""Ridge on P random Fourier features (PLAN.md, amendment 4).
python rff.py explore 8192 [...]              2022-2024, quarterly refits -> preds/explore/rff_<P>.pkl
python rff.py confirm 2025-01 2025-11         months, monthly refits -> preds/confirm/rff_<lo>.pkl
REPORT_PANEL=_final python rff.py contest     one fit before each stage -> preds/contest/rff_<lo>.pkl"""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from common import CACHE, KEEP, daily, nw_t, panel
from explore import QUARTERS
from src.core.evaluation import daily_ic
from src.core.features import GLOBAL_FEATS
from src.core.method import rank_features, training_target

DEV, P, LAM = "cuda", 8192, (1e3, 1e4, 1e5, 1e6, 1e7)
torch.cuda.set_per_process_memory_fraction(.5)


def features(X, W):
    Z = X @ W
    return torch.cat([Z.sin(), Z.cos()], 1) * (2 / P) ** .5 * 30


def gram(X, y, W):
    G, g = torch.zeros(P, P, dtype=torch.float64, device=DEV), torch.zeros(P, dtype=torch.float64, device=DEV)
    for i in range(0, len(X), 8192):
        F = features(X[i:i + 8192], W)                  # products in single, sums and solves in double precision
        G += (F.T @ F).double()
        g += (F.T @ y[i:i + 8192]).double()
    return G, g


def solve(G, g, lam):
    return torch.cholesky_solve(g[:, None], torch.linalg.cholesky(G + lam * torch.eye(P, dtype=torch.float64, device=DEV)))[:, 0].float()


def run(df, feats, sids, periods, draws=(0, 1, 2)):
    rk, gl, out, used = rank_features(feats), [c for c in feats if c in GLOBAL_FEATS], [], []
    for q in periods:
        tr, te = df[df["date"] < q.start_time], df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        d, y = training_target(tr, "r_res")
        mu, sd = d[gl].mean(), d[gl].std()
        prep = lambda x: torch.tensor(np.c_[x[rk].fillna(0) * 12 ** .5, ((x[gl] - mu) / sd).clip(-5, 5).fillna(0)], dtype=torch.float32, device=DEV)
        X, Z, y = prep(d), prep(te), torch.tensor(np.asarray(y) * 1e2, dtype=torch.float32, device=DEV)
        day = d["date"].to_numpy()
        cut = np.sort(np.unique(day))[int(.9 * len(np.unique(day)))]
        old = torch.tensor(day < cut, device=DEV)
        s, val = 0, d.loc[day >= cut, ["date"]].assign(y=y[~old].cpu().numpy())
        for k in draws:
            g_ = torch.Generator(DEV).manual_seed(k)
            band = torch.tensor([.5, 1., 2.], device=DEV).repeat_interleave(P // 6 + 1)[:P // 2]
            W = torch.randn(X.shape[1], P // 2, generator=g_, device=DEV) * band / X.shape[1] ** .5
            A, a = gram(X[old], y[old], W)
            B, b = gram(X[~old], y[~old], W)
            V = features(X[~old], W)
            ic = [val.assign(s=(V @ solve(A, a, l)).cpu().numpy()).groupby("date").apply(lambda v: v["s"].rank().corr(v["y"].rank())).mean() for l in LAM]
            l = LAM[int(np.argmax(ic))]
            used.append(l)
            s = s + (features(Z, W) @ solve(A + B, a + b, l)).cpu().numpy() / len(draws)
        out.append(te[KEEP].assign(s=s, month=str(q)))
    print("penalties used:", pd.Series(used).value_counts().to_dict())
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    df, feats, sids, _ = panel()
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "explore":
        r = daily(pd.read_pickle(CACHE / "preds/explore/ridge_q.pkl"))
        for P in map(int, args):
            p = run(df[df["date"] < "2025-01-01"], feats, sids, QUARTERS)
            p.to_pickle(CACHE / f"preds/explore/rff_{P}.pkl")
            d = daily(p)
            x = d - r
            print(f"{P} features: {d.mean():.2f} (t {nw_t(d):.1f}), IC {daily_ic(p):.3f}; minus ridge {x.mean():+.2f} (t {nw_t(x):.2f})", x.groupby(x.index.year).mean().round(2).to_dict(), flush=True)
    elif mode == "confirm":
        lo, hi = args
        run(df[df["date"] <= pd.Period(hi, "M").end_time], feats, sids, pd.period_range(lo, hi, freq="M")).to_pickle(CACHE / f"preds/confirm/rff_{lo}.pkl")
        print("confirm", lo, hi, "done", flush=True)
    else:
        for lo, hi in (("2026-06-01", "2026-09-30"), ("2026-11-16", "2026-12-24")):
            p = run(df, feats, sids, [SimpleNamespace(start_time=pd.Timestamp(lo), end_time=pd.Timestamp(hi))])
            p.to_pickle(CACHE / f"preds/contest/rff_{lo}.pkl")
            print("contest", lo, p["date"].nunique(), "days", flush=True)
