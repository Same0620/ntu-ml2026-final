"""Scoreboard of the second search (PLAN.md, amendment 4): alone against its base, and averaged half and half with lgbm_bag."""
import sys

import pandas as pd

from common import CACHE, HERE, daily, nw_t
from src.core.evaluation import daily_ic

E = CACHE / "preds/explore"
SOLO = {"hier": "ridge_q", "mlp_pre": "mlp_scratch", "dro_soft": "mlp_soft", "fusion_soft": "mlp_soft", "mlp_soft": "mlp", "mirror": "mlp", "mirror_soft": "mlp_soft", "sharpe": "mlp_soft", "multitask": "mlp", "chart_pre": "chart", "gru_pre": "gru",
        "mirror_lgbm": "ranks_lgbm", "ranks_lgbm": "base", "kalman": "base", "windows": "base", "stumps": "base", "pairs": "base", "linear_tree": "base", "extra_trees": "base",
        "clfw": "base", "select40": "base", "similar": "base", "clfw_extra8": "base", "rff": "ridge_q", "rff_8192": "ridge_q", "experts": "base", "logit": "ridge_q", "mlp_clfw": "mlp", "fusion_clfw": "fusion_soft", "extra8": "base"}
C = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob("lgbm_bag_20??-??_20??-??.pkl"))])
C = C[C["date"].between("2022-01-01", "2024-12-31")].sort_values(["date", "sid"]).reset_index(drop=True)


def z(p):
    s = C[["date", "sid"]].merge(p[["date", "sid", "s"]], how="left")
    g = s.groupby("date")["s"]
    return ((s["s"] - g.transform("mean")) / g.transform("std")).fillna(0)


c, zc = daily(C), z(C)
P = {n: pd.read_pickle(E / f"{n}.pkl") for n in ("mlp", "mlp_soft", "mirror", "mirror_soft", "sharpe", "multitask", "gru", "gru_pre", "dro_soft", "fusion_soft", "chart", "chart_pre", "base",
                                                 "kalman", "ranks_lgbm", "mirror_lgbm", "windows", "stumps", "pairs", "linear_tree", "extra_trees", "clfw", "extra8", "clfw_extra8", "select40", "similar", "rff", "rff_8192", "experts", "ridge_q", "logit", "mlp_clfw", "fusion_clfw", "old_only", "hier", "mlp_scratch", "mlp_pre", "mlp_oldonly") if (E / f"{n}.pkl").exists()}
D, rows = {n: daily(p) for n, p in P.items()}, []
for n, p in P.items():
    b = SOLO.get(n)
    x = D[n] - D[b] if b in D else None
    y = daily(C.assign(s=.5 * zc + .5 * z(p))) - c
    rows.append(dict(idea=n, bps=D[n].mean(), t=nw_t(D[n]), sd=D[n].std(), ic=daily_ic(p), base=b, solo=x.mean() if b in D else None,
                     solo_t=nw_t(x) if b in D else None, corr_C=zc.corr(z(p)), with_C=y.mean(), with_C_t=nw_t(y),
                     **{f"y{k}": v for k, v in y.groupby(y.index.year).mean().items()}))
t = pd.DataFrame(rows)
t["go"] = (t["with_C_t"] >= 2) & (t[["y2022", "y2023", "y2024"]] > 0).all(axis=1) & ~t["idea"].isin(["stumps", "pairs"])
t.to_csv(HERE / "tables/round2.csv", index=False)
print(f"lgbm_bag 2022-2024: {c.mean():.2f} bps/day")
print(t.sort_values("with_C_t", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
