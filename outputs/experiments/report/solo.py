"""Ideas that change LightGBM against the quick baseline (explore/base), with yearly gains."""
import pandas as pd

from common import CACHE, daily, nw_t
from src.core.evaluation import daily_ic

E = CACHE / "preds/explore"
b = daily(pd.read_pickle(E / "base.pkl"))
for n in ("kalman", "ranks_lgbm", "mirror_lgbm", "windows", "stumps", "pairs", "extra8", "clfw", "extra_trees", "linear_tree", "clfw_extra8", "select40", "similar"):
    if (E / f"{n}.pkl").exists():
        p = pd.read_pickle(E / f"{n}.pkl")
        x = daily(p) - b
        print(f"{n:12s} {x.mean():+.2f} (t {nw_t(x):.2f}), IC {daily_ic(p):.3f}, sd {daily(p).std():.1f}", x.groupby(x.index.year).mean().round(2).to_dict())
