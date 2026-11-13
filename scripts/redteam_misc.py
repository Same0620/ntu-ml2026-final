"""Red-team odds and ends: up/down asymmetry of the 'neutral' score, one-sided gate (post hoc), leaderboard spread."""
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.decisions import decide
pd.set_option("display.width", 250)


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan


p = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
p = p[p.month <= "2026-10"].reset_index(drop=True)
g = p.groupby("date")
m = g["r"].mean()
sc = lambda y: ((2 * np.asarray(y) - 1) * p.r).groupby(p.date).mean()
N = sc(decide(p, p.s, None, "beta_neutral"))
B = sc(decide(p, p.s, None, "balanced"))
print("== asymmetry of 'market-neutral' scores: slope of daily score on m, separately for up and down days ==")
for nm, x in {"beta_neutral": N, "balanced": B}.items():
    up, dn = m > 0, m < 0
    X = np.column_stack([np.ones(len(m)), np.clip(m, 0, None), np.clip(m, None, 0)])
    co = np.linalg.lstsq(X, x.to_numpy(), rcond=None)[0]
    print(f"{nm}: intercept {1e4*co[0]:.1f} bps, slope on up-moves {co[1]:+.3f}, slope on down-moves {co[2]:+.3f}")
    for lo, hi in [(-1, -0.02), (-0.02, -0.01), (-0.01, 0), (0, 0.01), (0.01, 0.02), (0.02, 1)]:
        k = (m >= lo) & (m < hi)
        print(f"    m in [{lo:+.2f},{hi:+.2f}): n={k.sum():4d} mean score {1e4*x[k].mean():6.1f} bps (t {tstat(x[k]):+.1f})")
# stock part only (r - m), to see if it is picking or exposure
p["m"] = g["r"].transform("mean")
yn = decide(p, p.s, None, "beta_neutral")
stock = ((2 * yn - 1) * (p.r - p.m)).groupby(p.date).mean()
f = pd.Series(yn).groupby(p.date.values).mean()
print("beta_neutral on m>=2pct days: frac of 1s %.2f, market part %.1f bps, stock part %.1f bps ; on m<=-2pct: frac %.2f, market %.1f, stock %.1f" % (
    f[m >= .02].mean(), 1e4 * (m * (2 * f - 1))[m >= .02].mean(), 1e4 * stock[m >= .02].mean(),
    f[m <= -.02].mean(), 1e4 * (m * (2 * f - 1))[m <= -.02].mean(), 1e4 * stock[m <= -.02].mean()))
# realised beta of longs vs shorts on big days
b = p.beta_mkt_250.fillna(1).clip(0.2, 3)
big = p.m.abs() >= 0.015
for side, k in {"1s": yn == 1, "0s": yn == 0}.items():
    q = p[big & k]
    print(f"  big days, {side}: mean est beta {b[big & k].mean():.2f}, realised slope of r on m {np.polyfit(q.m, q.r, 1)[0]:.2f}; up-big only {np.polyfit(q.m[q.m>0], q.r[q.m>0], 1)[0]:.2f}, mean r/m up-big {(q.r[q.m>0].mean()/q.m[q.m>0].mean()):.2f}, down-big {(q.r[q.m<0].mean()/q.m[q.m<0].mean()):.2f}")

# gate variants (POST HOC - for sizing only)
d = pd.read_csv(paths.OUTPUTS / "market_timing" / "daily.csv", index_col=[0, 1], parse_dates=[1])
bt = d.loc["backtest"]
neu, gat, allin = bt["neutral"], bt["gated90|us_rev"], bt["all_in|us_rev"]
fire = (gat - neu).abs() > 1e-12
mm = m.reindex(bt.index)
long_leg = fire & (np.isclose(gat, mm))      # all 1s
short_leg = fire & ~long_leg
print("\n== gate legs in the 2022-2026 walk-forward (from outputs/market_timing/daily.csv) ==")
print("fires %d: all-1s %d, all-0s %d" % (fire.sum(), long_leg.sum(), short_leg.sum()))
for nm, k in {"all-1s leg (after US drop)": long_leg, "all-0s leg (after US rally)": short_leg}.items():
    dd = (gat - neu)[k]
    print(f"  {nm}: bet {1e4*gat[k].mean():+.0f} bps, neutral {1e4*neu[k].mean():+.0f} bps, diff {1e4*dd.mean():+.0f} bps (paired t {tstat(dd):+.2f}), per-year diff {(1e4*dd.groupby(dd.index.year).mean()).round(0).to_dict()}")
one = neu.where(~long_leg, gat)
print("  one-sided gate (all 1s after US drop only): %.2f bps/day sd %.1f (neutral %.2f sd %.1f; two-sided %.2f sd %.1f), paired t vs neutral %.2f" % (
    1e4 * one.mean(), 1e4 * one.std(), 1e4 * neu.mean(), 1e4 * neu.std(), 1e4 * gat.mean(), 1e4 * gat.std(), tstat(one - neu)))
# all gated configs: incremental gain over neutral, t
print("\n== every gated config the authors tried: gain over neutral (bps/day) and paired t, backtest | practice total gain ==")
pr = d.loc["practice"]
rows = {c: dict(gain_bps=1e4 * (bt[c] - neu).mean(), paired_t=tstat(bt[c] - neu), sd_bps=1e4 * bt[c].std(),
                practice_gain_total=(pr[c] - pr["neutral"]).sum()) for c in bt.columns if c.startswith(("gated", "ev|", "tilt|"))}
T = pd.DataFrame(rows).T
print(T.round(3).to_string())
print("corr across configs between backtest gain and practice gain: %.2f (n=%d)" % (np.corrcoef(T.gain_bps, T.practice_gain_total)[0, 1], len(T)))
print("practice m: 11/06 = %.4f; practice-gain of gated configs without 11/06:" % pr["all_in|up"].get(pd.Timestamp("2026-11-06")))
pr2 = pr.drop(pd.Timestamp("2026-11-06"))
print({c: round((pr2[c] - pr2["neutral"]).sum(), 4) for c in T.index if c.startswith("gated")})

# leaderboard spread
t = pd.read_csv(paths.OUTPUTS / "leaderboard" / "teams.csv")
print("\n== leaderboard (practice sessions) ==")
print("teams %d; with >=15 days: %d" % (len(t), (t.days >= 15).sum()))
t15 = t[t.days >= 15].sort_values("total", ascending=False)
print(t15[["team", "days", "avg", "total", "ours_same_days", "market_beta", "all_in_share"]].head(12).round(4).to_string())
print("quantiles of avg among teams with >=15 days:", t15.avg.quantile([.1, .25, .5, .75, .9]).round(4).to_dict())
print("sd across those teams of avg: %.4f ; |market_beta| median %.2f ; share with |beta|>0.2: %.2f" % (t15.avg.std(), t15.market_beta.abs().median(), (t15.market_beta.abs() > 0.2).mean()))
