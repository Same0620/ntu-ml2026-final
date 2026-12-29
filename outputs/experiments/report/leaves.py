"""C's trees with leaf values relearned by a ridge. 2022-2024, quarterly refits, seeds 0-1.   python leaves.py run 2022 | more 2022 | score | ten"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from common import CACHE, KEEP, daily, nw_t, panel
from explore import QUARTERS
from src.core.evaluation import daily_ic
from src.core.method import training_target
from src.methods.lightgbm.method import PARAMS

GRID, E = (1e2, 1e3, 1e4, 1e5, 1e6), CACHE / "preds/explore"


class Leaves:
    def __init__(self, X, y, seed):
        self.b = lgb.LGBMRegressor(**{**PARAMS, "random_state": seed}).fit(X, y).booster_
        self.X, self.y, self.L = X, y, self.leaf(X)
        self.off = np.r_[0, np.cumsum(self.L.max(0) + 1)][:-1]
        self.k = int((self.L.max(0) + 1).sum())

    def leaf(self, X):
        return self.b.predict(X, pred_leaf=True).astype(np.int64)

    def blocks(self, L):
        for part in np.array_split(L + self.off, max(1, len(L) // 20000)):
            Z = torch.zeros(len(part), self.k, device="cuda")
            yield Z.scatter_(1, torch.tensor(part, device="cuda"), 1.0)

    def shift(self, rows, grid):
        """min |res - Z d|^2 + b |d|^2 on the chosen rows -> {b: d}, the change of every leaf value"""
        res = torch.tensor(1e4 * (self.y - self.b.predict(self.X))[rows], dtype=torch.float32, device="cuda")
        G, h, i = torch.zeros(self.k, self.k, dtype=torch.float64, device="cuda"), torch.zeros(self.k, dtype=torch.float64, device="cuda"), 0
        for Z in self.blocks(self.L[rows]):
            G += (Z.T @ Z).double()
            h += (Z.T @ res[i:i + len(Z)]).double()
            i += len(Z)
        I = torch.eye(self.k, dtype=torch.float64, device="cuda")
        return {b: torch.linalg.solve(G + b * I, h).float() for b in grid}

    def predict(self, X, d=None):
        s = 1e4 * self.b.predict(X)
        return s if d is None else s + torch.cat([Z @ d for Z in self.blocks(self.leaf(X))]).cpu().numpy()


def run(year, seeds=(0, 1), tag=""):
    df, feats, sids, _ = panel()
    df, out = df[df["date"] < "2025-01-01"], []
    for q in [q for q in QUARTERS if q.year == year]:
        d, y = training_target(df[df["date"] < q.start_time], "r_res")
        X, y, day = d[feats], np.asarray(y, float), d["date"].to_numpy()
        days = np.sort(np.unique(day))
        te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
        new = day >= days[-120]
        m = Leaves(X[~new], y[~new], 0)
        S, pick = {"plain": 0, "all": 0, "recent": 0}, {}
        for n, rows in (("all", day[~new] >= days[0]), ("recent", day[~new] >= days[-370])):
            c = {b: np.corrcoef(m.predict(X[new], v), y[new])[0, 1] for b, v in m.shift(rows, GRID).items()}
            pick[n] = max(c, key=c.get)
        for k in seeds:
            m = Leaves(X, y, k)
            S["plain"] = S["plain"] + m.predict(te[feats])
            for n, rows in (("all", day >= days[0]), ("recent", day >= days[-250])):
                S[n] = S[n] + m.predict(te[feats], m.shift(rows, (pick[n],))[pick[n]])
        out.append(te[KEEP].assign(month=str(q), **S))
        print(q, pick, flush=True)
    pd.concat(out, ignore_index=True).to_pickle(E / f"leaves_{year}{tag}.part")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]))
    elif sys.argv[1] == "more":                       # eight more seeds, same penalties
        run(int(sys.argv[2]), tuple(range(2, 10)), "_more")
    elif sys.argv[1] == "ten":
        rd = lambda tag: pd.concat([pd.read_pickle(E / f"leaves_{y}{tag}.part") for y in (2022, 2023, 2024)], ignore_index=True)
        a, b = rd(""), rd("_more")
        assert (a[["date", "sid"]] == b[["date", "sid"]]).all().all()
        for lab, z in (("seeds 2-9", b), ("ten seeds", a.assign(**{n: a[n] + b[n] for n in ("plain", "all", "recent")}))):
            D = {n: daily(z[KEEP + ["month"]].assign(s=z[n])) for n in ("plain", "all", "recent")}
            for n in ("all", "recent"):
                x = D[n] - D["plain"]
                print(f"{lab}, {n}: {D['plain'].mean():.2f} -> {D[n].mean():.2f}, {x.mean():+.2f} (t {nw_t(x):.2f}) {x.groupby(x.index.year).mean().round(2).to_dict()}")
    else:
        p, base = pd.concat([pd.read_pickle(E / f"leaves_{y}.part") for y in (2022, 2023, 2024)], ignore_index=True), daily(pd.read_pickle(E / "base.pkl"))
        for n in ("plain", "all", "recent"):
            z = p[KEEP + ["month"]].assign(s=p[n])
            z.to_pickle(E / f"leaves_{n}.pkl")
            x = daily(z) - base
            print(f"{n}: {daily(z).mean():.2f}, IC {daily_ic(z):.3f}; minus base {x.mean():+.2f}" + ("" if n == "plain" else f" (t {nw_t(x):.2f}) {x.groupby(x.index.year).mean().round(2).to_dict()}"))
