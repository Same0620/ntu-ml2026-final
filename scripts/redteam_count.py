"""Red-team: beta_neutral's count of 1s. Are extreme counts (far from 25) a hidden market bet?"""
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.decisions import decide

p = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
p = p[p.month <= "2026-10"].reset_index(drop=True)
g = p.groupby("date")
m = g["r"].mean()
tstat = lambda x: x.mean() / x.std() * np.sqrt(len(x))
sc = lambda y: ((2 * np.asarray(y) - 1) * p.r).groupby(p.date).mean()
yn = decide(p, p.s, None, "beta_neutral")
N = sc(yn)
k = pd.Series(yn).groupby(p.date.values).sum()
print("score by count of 1s (beta_neutral):")
for lo, hi in [(0, 20), (20, 25), (25, 30), (30, 34), (34, 51)]:
    q = (k >= lo) & (k < hi)
    x = N[q]
    print(f"  n_up in [{lo},{hi}): days {q.sum():4d} mean {1e4*x.mean():5.1f} bps sd {1e4*x.std():4.0f} slope on m {np.polyfit(m[q], x, 1)[0]:+.3f} worst {1e4*x.min():.0f}")
rk = g["s"].rank(ascending=False, method="first")
for lo, hi in [(20, 30), (22, 32), (18, 34), (25, 25)]:
    kk = p.date.map(k.clip(lo, hi))
    y = (rk <= kk).astype(int).to_numpy()
    x = sc(y)
    print(f"count clipped to [{lo},{hi}]: {1e4*x.mean():.2f} bps sd {1e4*x.std():.1f} t {tstat(x):.1f} mkt_beta {np.cov(x, m)[0,1]/m.var():+.3f} worst day {1e4*x.min():.0f} p1 {1e4*x.quantile(.01):.0f} | vs beta_neutral paired t {tstat(x-N):+.2f}")
print(f"beta_neutral: {1e4*N.mean():.2f} bps sd {1e4*N.std():.1f} worst day {1e4*N.min():.0f} p1 {1e4*N.quantile(.01):.0f}")
# practice sessions
rp = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "predictions.csv", dtype={"sid": str}, parse_dates=["date"])
rp = rp[(rp.method == "lgbm_res_bag") & (rp.date >= "2026-10-12")]
gg = rp.groupby("date")
kk = gg["yhat"].sum()
r2 = gg["s"].rank(ascending=False, method="first")
for lo, hi in [(0, 50), (20, 30), (25, 25)]:
    y = (r2 <= rp.date.map(kk.clip(lo, hi))).astype(int)
    x = ((2 * y - 1) * rp.r).groupby(rp.date).mean()
    print(f"practice 21 sessions, count clipped [{lo},{hi}]: total {x.sum():.4f}, 11/06 {x[pd.Timestamp('2026-11-06')]:+.4f}, min {x.min():+.4f}")
print("practice counts:", kk.astype(int).tolist())
