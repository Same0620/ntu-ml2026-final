"""Exploration scoreboard, 2022-2024 -> tables/explore.csv"""
import pandas as pd
from common import CACHE, HERE, daily, nw_t
from src.core.evaluation import daily_ic
E = {f.stem: pd.read_pickle(f) for f in (CACHE / "preds/explore").glob("*.pkl")}
D = {n: daily(p) for n, p in E.items()}
REF = dict(regime="regime_flat", state="regime_flat", regime_state="regime_flat")
rows = []
for n, d in D.items():
    r = REF.get(n, "base"); x = (d - D[r]).dropna() if r in D else d * 0
    rows.append(dict(idea=n, bps=d.mean(), sd=d.std(), worst=d.min(), ic=daily_ic(E[n]), base=r, diff=x.mean(), t=nw_t(x) if x.abs().max() > 0 else 0, **{f"d{y}": v for y, v in x.groupby(x.index.year).mean().items()}))
t = pd.DataFrame(rows).sort_values("bps", ascending=False); t.to_csv(HERE / "tables/explore.csv", index=False)
print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < .2 else f"{v:.2f}"))
