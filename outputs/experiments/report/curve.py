"""Score against the amount of training data (random days). 2022-2024, quarterly refits.   python curve.py ridge|mlp|lgbm"""
import sys

import numpy as np
import pandas as pd

from common import CACHE, HERE, KEEP, daily, nw_t, panel
from explore import QUARTERS
from src.core import registry
from src.core.evaluation import daily_ic
from src.methods.lightgbm.method import LightGBMMethod

MAKE = {"ridge": lambda: registry.get("ridge_res"), "mlp": lambda: registry.get("mlp_res"), "lgbm": lambda: LightGBMMethod(target="r_res", seeds=(0, 1))}
name = sys.argv[1]
df, feats, sids, _ = panel()
df, rows, full = df[df["date"] < "2025-01-01"], [], None
for share, draws in ((1, 1), (.5, 2), (.25, 3), (.125, 3)):
    D, ic = [], []
    for k in range(draws if name != "ridge" else 5 * (share < 1) + (share == 1)):
        out = []
        for i, q in enumerate(QUARTERS):
            tr = df[df["date"] < q.start_time]
            days = np.sort(tr["date"].unique())
            pick = np.random.default_rng(1000 * k + i).choice(days, int(share * len(days)), replace=False)
            te = df[(df["date"] >= q.start_time) & (df["date"] <= q.end_time) & df["sid"].isin(sids) & df["r"].notna()]
            out.append(te[KEEP].assign(s=MAKE[name]().fit(tr[tr["date"].isin(pick)], feats).predict(te, feats)))
        p = pd.concat(out, ignore_index=True)
        D.append(daily(p))
        ic.append(daily_ic(p))
    d = sum(D) / len(D)
    full = d if full is None else full
    rows.append(dict(model=name, share=share, draws=len(D), bps=d.mean(), ic=np.mean(ic), diff=(d - full).mean(), t=nw_t(d - full) if share < 1 else np.nan))
    print({a: round(b, 3) if isinstance(b, float) else b for a, b in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(HERE / f"tables/curve_{name}.csv", index=False)
