"""Post hoc robustness checks (after the look; not tests). Run from the repo root."""
import sys
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from pathlib import Path
from src.core import paths
from src.core.market import MarketRidge, daily_market
from src.core.evaluation import walk_forward_market
from src.core.data import load_info
from src.core.panels import build_panel
from residual_check import nw_t
OUT = Path(__file__).resolve().parent
S = pd.read_csv(OUT / "daily.csv", index_col=0, parse_dates=True)
F = pd.read_csv(OUT / "counts.csv", index_col=0, parse_dates=True)
data = paths.data_dir(); info = load_info(data)
df, feats = build_panel("features", data, info["Top100@Y"], fresh_us=True)
day = daily_market(df, info["Top50@Y"])
m = day["m"].reindex(S.index)
mr = walk_forward_market(day, MarketRidge, pd.period_range("2022-01", "2026-10", freq="M")).reindex(S.index)
print("1. MarketRidge m_hat vs m")
big = m.abs().nlargest(10).index
for lab, k in (("all days", m.index), ("without the 10 biggest |m| days", m.index.difference(big)),
               ("2022-23", m.index[m.index.year <= 2023]), ("2024-26", m.index[m.index.year >= 2024])):
    z = (np.sign(mr) * m).loc[k]
    print(f"  {lab:34s} n {len(k)}  corr {np.corrcoef(mr.loc[k], m.loc[k])[0,1]:+.3f}  rank corr {mr.loc[k].rank().corr(m.loc[k].rank()):+.3f}  all-in {1e4*z.mean():+.1f} bps/day (NW t {nw_t(z.to_numpy()):+.2f})")
print("  the 10 biggest |m| days: m, m_hat (bps):"); print((pd.DataFrame({"m": m.loc[big], "m_hat": mr.loc[big]}) * 1e4).round(0).sort_index().T.to_string())
print("\n2. Market part of each sign file = drift part (average tilt x average m) + timing part")
for k in [c for c in F if "sign" in c or c.startswith("H")]:
    tilt = 2 * F[k] - 1
    mk = tilt * m; tim = (tilt - tilt.mean()) * m
    wo = tim.drop(big)
    print(f"  {k:38s} market part {1e4*mk.mean():+.2f} = drift {1e4*tilt.mean()*m.mean():+.2f} + timing {1e4*tim.mean():+.2f} (NW t {nw_t(tim.to_numpy()):+.2f}); "
          f"timing without the 10 biggest days {1e4*wo.mean():+.2f} (t {nw_t(wo.to_numpy()):+.2f}); by year " + " ".join(f"{1e4*tim[tim.index.year==y].mean():+.1f}" for y in range(2022, 2027)))
print("\n3. Count of 1s of the raw models: how often lopsided")
for k in [c for c in F if "sign" in c] + ["default"]:
    n1 = 50 * F[k]
    print(f"  {k:28s} <=10 ones on {(n1<=10).mean():.1%} of days, >=40 on {(n1>=40).mean():.1%}; when <=10: mean m {1e4*m[n1<=10].mean():+.0f} bps, score {1e4*S[k][n1<=10].mean():+.0f} vs default {1e4*S['default'][n1<=10].mean():+.0f} (n {(n1<=10).sum()})")

# 4. POST HOC variants 8 and 9 (designed after the look): shift the default's cut by a calibrated market forecast.
#    y = 1 iff s - cut_t + beta * m_hat_t > 0, cut_t = midpoint between the last 1 and the first 0 of the cap file,
#    lambda = 1 (no tuning); the default's all-1s gate days are kept. m_hat = MarketRidge (P1) or the daily mean
#    prediction of ridge_r_all (P2).
from src.core.decisions import decide
from src.core.market import MarketUsRevGated90
bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
bt = bt[bt.month <= "2026-10"].sort_values(["date", "sid"]).reset_index(drop=True)
months = pd.period_range("2022-01", "2026-10", freq="M")
gate = bt.date.map(walk_forward_market(day, MarketUsRevGated90, months)).fillna(0).to_numpy() > 0
cap = decide(bt, bt.s, None, "beta_neutral_cap")
lo1 = bt.s.where(cap == 1).groupby(bt.date).transform("min"); hi0 = bt.s.where(cap == 0).groupby(bt.date).transform("max")
cut = (lo1 + hi0) / 2
beta = bt.beta_mkt_250.fillna(1.0).clip(0.2, 3.0)
pr = pd.read_pickle(OUT / "preds_ridge_r_all.pkl").sort_values(["date", "sid"]).reset_index(drop=True)
fc = {"P1 cut shift, MarketRidge": mr, "P2 cut shift, ridge_r_all mean": pr.groupby("date")["s"].mean()}
print("\n4. POST HOC: default with the cut shifted by beta x m_hat (lambda 1)")
print(f"  sd across stocks of s within a day: {1e4*bt.groupby('date')['s'].std().mean():.1f} bps; sd of m_hat: " + ", ".join(f"{k} {1e4*v.std():.1f}" for k, v in fc.items()))
for k, v in fc.items():
    y = ((bt.s - cut + beta * bt.date.map(v)) > 0).astype(int).to_numpy()
    y = np.where(gate, 1, y)
    x = pd.Series((2 * y - 1) * bt.r.to_numpy()).groupby(bt.date.values).mean()
    n1 = pd.Series(y).groupby(bt.date.values).sum()
    d = x - S["default"].to_numpy()
    t28 = x.rolling(28).sum().dropna()
    print(f"  {k:32s} {1e4*x.mean():.2f} bps/day, sd {1e4*x.std():.1f}; vs default {1e4*d.mean():+.2f} (NW t {nw_t(d.to_numpy()):+.2f}); ones mean {n1.mean():.1f} sd {n1.std():.1f}; "
          f"P(28tot<0) {(t28<0).mean():.3f}; worst10 {1e4*x.nsmallest(10).sum():.0f}; by year " + " ".join(f"{1e4*d[d.index.year==yy].mean():+.1f}" for yy in range(2022, 2027)))
