"""Overlay a market call on the model's file on signal days. Test 2025-01..2026-11-12; thresholds from 2024."""
import sys
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.data import load_info
from src.core.decisions import decide
from residual_check import nw_t
AH = "outputs/experiments/after_hours/data/"
T = pd.read_csv(AH + "ah_table.csv", parse_dates=["date"]).set_index("date")
info = load_info(paths.LIVE); top50 = [str(x) for x in info["Top50@Y"]]
R = {}
for s in [str(x) for x in info["Top100@Y"]]:
    f = pd.read_csv(paths.LIVE / "market" / f"{s}.csv", parse_dates=["date"]).set_index("date")
    R[s] = f.iloc[:, 0] / f.iloc[:, 1] - 1
R = pd.DataFrame(R); mk = R.mean(1)
beta = {}
for d in T.index:
    i = R.index.get_loc(d); w, mw = R.iloc[i - 120:i], mk.iloc[i - 120:i]
    beta[d] = w.apply(lambda x: x.cov(mw) / mw.var())[top50]
# model picks: walk-forward backtest through Oct 2026, replay for Nov 2026
p = pd.read_pickle(paths.OUTPUTS / "backtests" / "fresh_us" / "lgbm_res_bag.pkl"); p["sid"] = p["sid"].astype(str)
p["yhat"] = decide(p, p["s"], None, "beta_neutral", "r_res")
q = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "predictions.csv", dtype={"date": str, "sid": str})
q = q[(q["method"] == "lgbm_res_bag") & (q["date"] >= "2026-11-01")].assign(date=lambda x: pd.to_datetime(x["date"]))
P = pd.concat([p[["date", "sid", "r", "yhat"]], q[["date", "sid", "r", "yhat"]]])
Y = P.pivot(index="date", columns="sid", values="yhat"); Rr = P.pivot(index="date", columns="sid", values="r")
days = [d for d in T.index if d >= pd.Timestamp("2025-01-01") and d in Y.index]
k_tsm = np.polyfit(T.loc[T.index < "2025-01-01", "TSM"].dropna(), T.loc[T.index < "2025-01-01"].dropna(subset=["TSM"])["gap"], 1)[0]
sigs = {"gap fade": -T["gap"], "US close reversal (~g90)": -T["us_cash"], "TSM unpriced": k_tsm * T["TSM"] - T["gap"]}
calls = {}
for name, s in sigs.items():
    thr = s[s.index < "2025-01-01"].abs().quantile(0.9)
    calls[name] = np.sign(s.where(s.abs() >= thr, 0)).fillna(0)
calls["g90 then TSM unpriced"] = calls["US close reversal (~g90)"].where(calls["US close reversal (~g90)"] != 0, calls["TSM unpriced"])
def score(d, y): return ((2 * y - 1) * Rr.loc[d, y.index]).mean()
base = pd.Series({d: score(d, Y.loc[d].dropna().astype(int)) for d in days})
print(f"model alone (lgbm_res_bag, beta_neutral): {1e4 * base.mean():+.1f} bps/day over {len(days)} days\n")
print(f"{'signal':26s} {'mode':8s} bet days  bps/day  gain   NW t   gain w/o Nov 2026")
for name, c in calls.items():
    for mode in ("all-in", "partial"):
        out = {}
        for d in days:
            y = Y.loc[d].dropna().astype(int); cd = c.get(d, 0)
            if cd != 0:
                if mode == "all-in":
                    y = pd.Series(int(cd > 0), index=y.index)
                else:          # exposed half (higher beta) follows the call, the rest keeps the model's picks
                    b = beta[d].reindex(y.index)
                    y = y.copy(); y[b >= b.median()] = int(cd > 0)
            out[d] = score(d, y)
        out = pd.Series(out); g = out - base
        gx = g[g.index < "2026-11-01"]
        nb = int((c.reindex(days).fillna(0) != 0).sum())
        print(f"{name:26s} {mode:8s} {nb:5d}   {1e4 * out.mean():+6.1f}  {1e4 * g.mean():+5.1f}  {nw_t(g.to_numpy()):+5.2f}   {1e4 * gx.mean():+5.1f} (t {nw_t(gx.to_numpy()):+.2f})")
print("\nNov 6 and Nov 12 under 'g90 then TSM unpriced':")
c = calls["g90 then TSM unpriced"]
for d in ("2026-11-06", "2026-11-12"):
    d = pd.Timestamp(d); print(f"  {d.date()}: call {'UP' if c[d] > 0 else 'DOWN' if c[d] < 0 else 'none'}; market {T.loc[d, 'm']:+.2%}; model alone {1e4 * base[d]:+.0f} bps")
