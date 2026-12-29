"""Average of different models against average of seeds (PLAN.md, amendment 4)."""
import pandas as pd

from common import CACHE, daily, nw_t
from src.core.evaluation import daily_ic

E = CACHE / "preds/explore"
C = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob("lgbm_bag_20??-??_20??-??.pkl"))])
C = C[C["date"].between("2022-01-01", "2024-12-31")].sort_values(["date", "sid"]).reset_index(drop=True)
T = ["base", "kalman", "ranks_lgbm", "mirror_lgbm", "windows", "extra8", "clfw", "extra_trees", "linear_tree"]
N = ["mlp", "mlp_soft", "mirror", "mirror_soft", "sharpe", "multitask", "gru", "dro_soft"]


def z(n):
    s = C[["date", "sid"]].merge(pd.read_pickle(E / f"{n}.pkl")[["date", "sid", "s"]], how="left")
    g = s.groupby("date")["s"]
    return ((s["s"] - g.transform("mean")) / g.transform("std")).fillna(0)


Z = pd.DataFrame({n: z(n) for n in T + N})
c = daily(C)
for lab, cols in (("committee", T), ("committee_all", T + N)):
    p = C.assign(s=Z[cols].mean(axis=1))
    x = daily(p) - c
    print(f"{lab:14s} {len(cols)} models: {daily(p).mean():.2f} vs lgbm_bag {c.mean():.2f}: {x.mean():+.2f} (t {nw_t(x):.2f}), IC {daily_ic(p):.3f} vs {daily_ic(C):.3f}, sd {daily(p).std():.1f} vs {c.std():.1f}",
          x.groupby(x.index.year).mean().round(2).to_dict())
print("average correlation between two of the tree models", round((Z[T].corr().sum().sum() - len(T)) / (len(T) * (len(T) - 1)), 2), "; networks", round((Z[N].corr().sum().sum() - len(N)) / (len(N) * (len(N) - 1)), 2))
