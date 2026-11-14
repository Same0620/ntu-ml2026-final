"""Fable's rethink (rethink_memo.md section 2), as pre-registered there. Run from the repo root:

    python outputs/experiments/newdata/rethink_run.py step0     # trial 5, 2021-2023
    python outputs/experiments/newdata/rethink_run.py t1        # the one test-window look, 2024-01..2026-10

Control set C2 = per-day residualization on {F0099, the control models lgbm_res_bag / ridge_res /
mlp_res} + daily ranks of PB, PE, a PE-missing dummy, dividend yield, ts_mean(F0007, 60) (size /
liquidity) and F0079 (price level). Control models are not retrained.
Frozen object: mean of sign x daily z-rank over the library's non-control formulas (signs from
hypotheses.csv), exactly as in newdata_check.test P2.
E = R - b_year x S per day, b_year = redundancy slope of the 120 feature columns under C2, each
feature oriented by its standalone IC sign on 2021-22 (as in newdata_check.test; no test-window input).
Rules: step0 continues iff pooled E >= 0.0075, NW t >= 2.5, E > 0 every year.
       t1 passes iff pooled E >= 0.0075, NW t >= 2.5, E > 0 in each of 2024, 2025, 2026.
Writes rethink_<cmd>.json.
"""
import json
import sys

sys.path.insert(0, "scripts")
import _setup  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.core import paths  # noqa: E402
from src.core.data import has_us_daily, load_info  # noqa: E402
from src.core.factors import FactorStore, zrank  # noqa: E402
from src.core.panels import build_panel  # noqa: E402
from residual_check import Beyond, nw_t, wide  # noqa: E402
from newdata_check import OUT  # noqa: E402

CMD = sys.argv[1] if len(sys.argv) > 1 else "step0"
lo, hi, years = {"step0": ("2021-01-01", "2023-12-31", (2021, 2022, 2023)),
                 "t1": ("2024-01-01", "2026-10-31", (2024, 2025, 2026))}[CMD]
lib = pd.read_csv(OUT / "hypotheses.csv")
store = FactorStore(vintage="report_resid")
idx = store.r.index
rows = np.asarray((idx >= lo) & (idx <= hi))
yr = np.asarray(idx[rows].year)
orient_rows = np.asarray((idx >= "2021-01-01") & (idx <= "2022-12-31"))

# ---- C2: the old baselines + six slow characteristics, residualized per day
ev = Beyond(store, rows)
ctl = {r.name: store.compute(r.formula) * int(r.sign) for r in lib.itertuples() if r.family == "control"}
slow = {"pb": ctl["ctl_pb"], "pe": ctl["ctl_pe"],
        "pe_missing": ctl["ctl_pe"].isna().astype(float).where(store.r.notna()),
        "div_yield": ctl["ctl_div_yield"], "size_liquidity": store.compute("ts_mean(F0007, 60)"),
        "price_level": store.compute("F0079")}
for name, f in slow.items():
    z, _ = zrank(f)
    ev.B.append((np.nan_to_num(z[rows]), np.ones_like(z[rows], dtype=bool)))   # missing -> 0, keeps the sample
orient = Beyond(store, orient_rows)        # only its standalone IC is used (baselines do not enter S)

# ---- redundancy slope per year from the 120 feature columns under C2
data = paths.data_dir()
df, feats = build_panel("features", data, load_info(data)["Top100@Y"], fresh_us=has_us_daily(data))
S, R = {y: [] for y in years}, {y: [] for y in years}
for c in feats:
    w_ = wide(df, c, store)
    _, _, s0, _ = orient(w_)
    if not np.isfinite(s0).sum() > 100:
        continue
    if np.nanmean(s0) < 0:
        w_ = -w_
    _, _, s, r = ev(w_)
    for y in years:
        S[y].append(np.nanmean(s[yr == y]))
        R[y].append(np.nanmean(r[yr == y]))
del df
b = {}
for y in years:
    sv, rv = np.asarray(S[y]), np.asarray(R[y])
    ok = np.isfinite(sv) & np.isfinite(rv)
    b[y] = float(np.dot(rv[ok], sv[ok]) / np.dot(sv[ok], sv[ok]))
print(f"{CMD}: redundancy slope b under C2: {b}", flush=True)

# ---- the frozen composite
items = [(r.name, r.formula, int(r.sign)) for r in lib.itertuples() if r.family != "control"]
Z = np.stack([zrank(store.compute(f) * sg)[0] for _, f, sg in items], axis=2).mean(axis=2)
comp = pd.DataFrame(Z, index=idx, columns=store.r.columns).where(Z != 0)
_, _, s, r = ev(comp)
E = np.array([r[i] - b[yr[i]] * s[i] for i in range(len(r))])
res = {"span": [lo, hi], "b": b, "E_pooled": float(np.nanmean(E)), "E_t": nw_t(E),
       "E_by_year": {int(y): float(np.nanmean(E[yr == y])) for y in years},
       "E_t_by_year": {int(y): nw_t(E[yr == y]) for y in years},
       "R_pooled": float(np.nanmean(r)), "S_pooled": float(np.nanmean(s))}
res["pass"] = bool(res["E_pooled"] >= 0.0075 and res["E_t"] >= 2.5 and all(v > 0 for v in res["E_by_year"].values()))
print(json.dumps(res, indent=1, default=float))
(OUT / f"rethink_{CMD}.json").write_text(json.dumps(res, indent=1, default=float))
