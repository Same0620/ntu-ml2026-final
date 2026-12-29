"""Amendment 4, second route: ideas that change LightGBM, in the full setup (monthly refits, 5 seeds), against lgbm_bag.
python full.py            2022-2024, decides who goes on
python full.py confirm    2025-01 .. 2026-10, one look, needs t >= 2.33"""
import sys

import pandas as pd

from common import CACHE, daily, nw_t
from src.core.evaluation import daily_ic

mode, lo, hi, bar = ("confirm", "2025-01-01", "2026-10-31", 2.33) if sys.argv[1:] == ["confirm"] else ("full", "2022-01-01", "2024-12-31", 2.0)
C = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob("lgbm_bag_20??-??_20??-??.pkl"))])
for n in ("extra8", "clfw", "clfw_extra8", "extra_trees", "linear_tree", "windows", "kalman"):
    fs = sorted((CACHE / "preds" / mode).glob(f"{n}_20*.pkl"))
    if not fs:
        continue
    p = pd.concat([pd.read_pickle(f) for f in fs]).sort_values(["date", "sid"]).reset_index(drop=True)
    p = p[p["date"].between(lo, hi)].reset_index(drop=True)
    c = C[C["date"].isin(p["date"].unique())].sort_values(["date", "sid"]).reset_index(drop=True)
    assert len(c) == len(p)
    d, b = daily(p), daily(c)
    x = d - b
    print(f"{n:12s} {len(d)} days: {d.mean():.2f} vs lgbm_bag {b.mean():.2f}: {x.mean():+.2f} (t {nw_t(x):.2f}, bar {bar}); IC {daily_ic(p):.3f} vs {daily_ic(c):.3f};",
          x.groupby(x.index.year).mean().round(2).to_dict())
