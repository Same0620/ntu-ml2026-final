"""Rethink S1 (descriptive, same look as T1): does stacking the frozen composite on the model help?
Run from the repo root: python outputs/experiments/newdata/rethink_stack.py

score = zrank(CTRL) + gamma x zrank(composite) per day over the 50 scored stocks; CTRL = the
walk-forward lgbm_res_bag scores (outputs/backtests/fresh_us/lgbm_res_bag.pkl). Deviation from the
memo: 5 seeds, not 20 (the cached walk-forward; a 20-seed refit did not fit in memory tonight).
gamma from {0.125, 0.25, 0.5} chosen on 2023 by the stack's mean daily IC (tie: smaller).
Test 2024-01..2026-10: paired daily IC vs CTRL (NW t), by year, and points with the same 0/1 rule
in both arms (beta_neutral_cap). The memo's null arm A (feature-rank composite) is not computed.
Writes rethink_stack.json.
"""
import json
import sys

sys.path.insert(0, "scripts")
import _setup  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.core import paths  # noqa: E402
from src.core.decisions import decide  # noqa: E402
from src.core.factors import FactorStore, zrank  # noqa: E402
from residual_check import nw_t  # noqa: E402
from newdata_check import OUT  # noqa: E402

lib = pd.read_csv(OUT / "hypotheses.csv")
store = FactorStore(vintage="report_resid")
items = [(r.name, r.formula, int(r.sign)) for r in lib.itertuples() if r.family != "control"]
Z = np.stack([zrank(store.compute(f) * sg)[0] for _, f, sg in items], axis=2).mean(axis=2)
comp = pd.DataFrame(Z, index=store.r.index, columns=[str(c) for c in store.r.columns]).where(Z != 0)
comp_long = comp.stack().rename("comp")
comp_long.index.names = ["date", "sid"]

p = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
p["sid"] = p["sid"].astype(str)
p = p[(p["date"] >= "2023-01-01") & (p["date"] <= "2026-10-31")].join(comp_long, on=["date", "sid"]).reset_index(drop=True)
print(f"rows {len(p)}, composite missing on {p['comp'].isna().mean():.1%} (set to the day's middle rank)")
zr = lambda x: (x.rank() - x.rank().mean()) / x.rank().std()
p["zs"] = p.groupby("date")["s"].transform(zr)
p["zc"] = p.groupby("date")["comp"].transform(zr).fillna(0.0)
ic = lambda col, q: q.groupby("date").apply(lambda d: d[col].corr(d["r"], method="spearman"))
tr = p[p["date"] < "2024-01-01"]
grid = {}
for g in (0.125, 0.25, 0.5):
    tr = tr.assign(st=tr["zs"] + g * tr["zc"])
    grid[g] = float(ic("st", tr).mean())
best = max(grid.values())
gamma = min(g for g, v in grid.items() if v == best)
te = p[p["date"] >= "2024-01-01"].copy()
te["st"] = te["zs"] + gamma * te["zc"]
ic_c, ic_s = ic("zs", te), ic("st", te)
d_ic = ic_s - ic_c
pts = {}
for k in ("zs", "st"):
    y = decide(te, te[k], None, "beta_neutral_cap", "r_res")
    pts[k] = ((2 * y - 1) * te["r"]).groupby(te["date"]).mean()
d_pts = pts["st"] - pts["zs"]
res = {"gamma_grid_2023_ic": grid, "gamma": gamma,
       "test_ic_ctrl": float(ic_c.mean()), "test_ic_stack": float(ic_s.mean()),
       "ic_diff": float(d_ic.mean()), "ic_diff_t": nw_t(d_ic.to_numpy()),
       "ic_diff_by_year": {int(y): float(d_ic[d_ic.index.year == y].mean()) for y in (2024, 2025, 2026)},
       "bps_ctrl": 1e4 * float(pts["zs"].mean()), "bps_stack": 1e4 * float(pts["st"].mean()),
       "bps_diff": 1e4 * float(d_pts.mean()), "bps_diff_t": nw_t(d_pts.to_numpy()),
       "bps_diff_by_year": {int(y): 1e4 * float(d_pts[d_pts.index.year == y].mean()) for y in (2024, 2025, 2026)}}
res["S1_pass"] = bool(res["ic_diff_t"] >= 2.5 and all(v > 0 for v in res["ic_diff_by_year"].values()) and res["bps_diff"] >= 0)
print(json.dumps(res, indent=1, default=float))
(OUT / "rethink_stack.json").write_text(json.dumps(res, indent=1, default=float))
