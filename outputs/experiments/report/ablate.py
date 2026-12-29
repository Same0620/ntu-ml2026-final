"""Leave one input family out of LightGBM, 2022-2024, quarterly refits, 4 seeds.   python ablate.py 0 3 6   (family numbers) | python ablate.py table"""
import sys

import pandas as pd

from common import CACHE, HERE, daily, nw_t, panel
from cpu2 import boost
from explain import FAMILY, family
from explore import QUARTERS
from src.core.evaluation import daily_ic

E, NAMES = CACHE / "preds/explore", [f for f, _ in FAMILY] + ["Market-wide inputs"]
if sys.argv[1] != "table":
    df, feats, sids, _ = panel()
    df = df[df["date"] < "2025-01-01"]
    for i in map(int, sys.argv[1:]):
        keep = [c for c in feats if family(c) != NAMES[i]]
        boost(df, keep, sids, QUARTERS, (0, 1, 2, 3)).to_pickle(E / f"without_{i}.pkl")
        print(NAMES[i], len(feats) - len(keep), "inputs left out", flush=True)
else:
    a, b = pd.read_pickle(E / "base.pkl"), pd.read_pickle(E / "base_23.pkl")
    b = a.assign(s=(a["s"] + b["s"]) / 2)
    rows = [dict(family="nothing", bps=daily(b).mean(), ic=daily_ic(b))]
    for i, n in enumerate(NAMES):
        if (E / f"without_{i}.pkl").exists():
            p = pd.read_pickle(E / f"without_{i}.pkl")
            x = daily(p) - daily(b)
            rows.append(dict(family=n, bps=daily(p).mean(), diff=x.mean(), t=nw_t(x), ic=daily_ic(p), dic=daily_ic(p) - daily_ic(b)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "tables/ablation.csv", index=False)
    print(t.round(4).to_string(index=False))
