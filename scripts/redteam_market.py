"""Red-team the gated US-reversal market bet. Read-only: uses the panel + cached predictions."""
import _setup  # noqa
import time
import numpy as np, pandas as pd
from src.core import paths
from src.core.decisions import decide
from src.core.market import MarketUsRev, MarketUsRevGated90, Gated, daily_market
from src.core.data import load_info, load_us_daily
from src.core.panels import build_panel
pd.set_option("display.width", 250)
t0 = time.time()
data = paths.data_dir()
info = load_info(data)
df, feats = build_panel("features", data, info["Top100@Y"], fresh_us=True)
sids = info["Top50@Y"]
day = daily_market(df, sids)
print("panel", df.shape, "built in %.0fs; days %d %s..%s" % (time.time() - t0, len(day), day.index.min().date(), day.index.max().date()))


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan


# which US date feeds each Taiwan date (staleness / double use)
u = load_us_daily(data)
tw = pd.DataFrame({"date": day.index})
tw = pd.merge_asof(tw, u[["us_date"]].assign(us=u["us_date"]), left_on="date", right_on="us_date", direction="backward", allow_exact_matches=False).set_index("date")
day["us_src"] = tw["us"]
day["us_dup"] = day["us_src"].eq(day["us_src"].shift(1))
day["us_lag_days"] = (day.index.to_series() - day["us_src"]).dt.days
print("Taiwan days whose 'last night US' is the same US session as the previous Taiwan day: %d of %d; lag>3d: %d" % (day.us_dup.sum(), len(day), (day.us_lag_days > 3).sum()))
print("Taiwan days with >1 US session since previous Taiwan day (only last one used):", int((day["us_src"].diff().dt.days > 1).sum() - 0))

d = day.dropna(subset=["m", "us_ndx_r1"])
# --- 1. is the reversal real? slope by period, full / tails
print("\n== slope of m (Taiwan 50 intraday) on last night's Nasdaq return ==")
for nm, x in {"2020-2021": d[:"2021"], "2022-2023": d["2022":"2023"], "2024-2025": d["2024":"2025"], "2026": d["2026":], "all": d,
              "all, excl. dup-US days": d[~d.us_dup]}.items():
    b, a = np.polyfit(x.us_ndx_r1, x.m, 1)
    res = x.m - a - b * x.us_ndx_r1
    se = res.std() / (x.us_ndx_r1.std() * np.sqrt(len(x)))
    big = x[x.us_ndx_r1.abs() >= 0.02]
    z = -np.sign(big.us_ndx_r1) * big.m
    print(f"{nm:24s} n={len(x):4d} slope {b:+.3f} (t {b/se:+.2f}) corr {np.corrcoef(x.us_ndx_r1, x.m)[0,1]:+.3f} | |ndx|>=2%: n={len(big):3d} hit {(z>0).mean():.2f} rev-bet {1e4*z.mean():+.0f} bps t {tstat(z):+.2f}")
print("by |ndx| threshold, all days: (bet = -sign(ndx)*m)")
for th in (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03):
    big = d[d.us_ndx_r1.abs() >= th]
    z = -np.sign(big.us_ndx_r1) * big.m
    print(f"  |ndx|>={th:.3f}: n={len(big):4d} hit {(z>0).mean():.3f} mean {1e4*z.mean():+6.1f} bps t {tstat(z):+.2f}")
big = d[d.us_ndx_r1.abs() >= 0.02]
for nm, x in {"after US drop (all 1s)": big[big.us_ndx_r1 < 0], "after US rally (all 0s)": big[big.us_ndx_r1 > 0]}.items():
    z = -np.sign(x.us_ndx_r1) * x.m
    print(f"  {nm}: n={len(x)} hit {(z>0).mean():.2f} mean {1e4*z.mean():+.0f} bps t {tstat(z):+.2f}")
# gap vs intraday: does Taiwan gap on US news then revert?
d50 = df[df.sid.isin(sids)]
gap_t = d50.groupby("date")["r_gap"].mean().shift(-1)   # r_gap on row t is day t-1's gap -> shift back
day["gap_same_day"] = gap_t
x = day.dropna(subset=["gap_same_day", "us_ndx_r1", "m"])
print("corr(US ndx, same-day Taiwan open gap) %.3f ; corr(gap, m) %.3f ; slope m on gap %.3f" % (
    np.corrcoef(x.us_ndx_r1, x.gap_same_day)[0, 1], np.corrcoef(x.gap_same_day, x.m)[0, 1], np.polyfit(x.gap_same_day, x.m, 1)[0]))

# --- 2. walk-forward replicate of gated90 us_rev, Jan 2022 - Oct 2026, + early period 2021
bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
bt = bt[bt.month <= "2026-10"].reset_index(drop=True)
dates = pd.DatetimeIndex(np.sort(bt.date.unique()))


def wf(model_factory, dates_):
    out, thr, slope = [], [], []
    for per, ds in pd.Series(dates_, index=dates_).groupby(dates_.to_period("M")):
        mdl = model_factory().fit(day[day.index < per.start_time])
        out.append(mdl.predict(day.loc[ds.index]))
        slope.append(pd.Series(mdl.base.b, index=ds.index))
        thr.append(pd.Series(mdl.threshold / abs(mdl.base.b), index=ds.index))
    return pd.concat(out), pd.concat(slope), pd.concat(thr)


mh, slope, thr = wf(MarketUsRevGated90, dates)
print("\nfitted slope b over time (monthly refits): min %.3f max %.3f; trigger |ndx| threshold: min %.4f median %.4f max %.4f" % (slope.min(), slope.max(), thr.min(), thr.median(), thr.max()))
neutral_y = decide(bt, bt.s, None, "beta_neutral")
gated_y = decide(bt, bt.s, mh, "gated", "r_res")
sc = lambda y: ((2 * np.asarray(y) - 1) * bt.r).groupby(bt.date).mean()
N, G = sc(neutral_y), sc(gated_y)
m = day.loc[dates, "m"]
fire = mh != 0
print("gate fired on %d of %d days (%.1f%%); of which dup-US days: %d" % (fire.sum(), len(fire), 100 * fire.mean(), day.loc[dates, "us_dup"][fire].sum()))
z = np.sign(mh[fire]) * m[fire]
print("on fired days: bet %.1f bps (t %.2f, hit %.2f) vs neutral %.1f bps (sd %.0f) -> diff %.1f bps, paired t %.2f" % (
    1e4 * z.mean(), tstat(z), (z > 0).mean(), 1e4 * N[fire].mean(), 1e4 * N[fire].std(), 1e4 * (G - N)[fire].mean(), tstat((G - N)[fire])))
print("all days: neutral %.2f bps sd %.1f | gated %.2f bps sd %.1f | diff %.2f bps/day, paired t %.2f" % (1e4 * N.mean(), 1e4 * N.std(), 1e4 * G.mean(), 1e4 * G.std(), 1e4 * (G - N).mean(), tstat(G - N)))
dd = (G - N)[fire]
print("fired days by year: n / bet bps / neutral bps / diff:", {yr: (len(v), round(1e4 * z[v.index].mean()), round(1e4 * N[v.index].mean()), round(1e4 * v.mean())) for yr, v in dd.groupby(dd.index.year)})
for nm, msk in {"all 1s (after US drop)": fire & (mh > 0), "all 0s (after US rally)": fire & (mh < 0)}.items():
    print(f"  {nm}: n={msk.sum()} bet {1e4*(np.sign(mh)*m)[msk].mean():+.0f} bps hit {((np.sign(mh)*m)[msk]>0).mean():.2f} t {tstat((np.sign(mh)*m)[msk]):+.2f} | neutral {1e4*N[msk].mean():+.0f} | diff t {tstat((G-N)[msk]):+.2f}")
# excluding dup-US days
msk = fire & ~day.loc[dates, "us_dup"]
print("  fired, excl. dup-US days: n=%d bet %.0f bps" % (msk.sum(), 1e4 * (np.sign(mh) * m)[msk].mean()))
# sensitivity: remove top-k best bet days
zs = z.sort_values(ascending=False)
print("  bet bps on fired days after dropping best 1/3/5 days: %.1f / %.1f / %.1f ; top-5 days share of total: %.2f" % (
    1e4 * zs[1:].mean(), 1e4 * zs[3:].mean(), 1e4 * zs[5:].mean(), zs[:5].sum() / zs.sum()))
# bootstrap of difference in 29-session totals
rng = np.random.default_rng(0)
diff = (G - N).to_numpy()
Nn, Gn = N.to_numpy(), G.to_numpy()
tot = []
for _ in range(20000):
    st = rng.integers(0, len(diff) - 29)
    tot.append((Nn[st:st + 29].sum(), Gn[st:st + 29].sum()))
tot = np.array(tot)
print("29-session windows (random contiguous): neutral total mean %.4f sd %.4f p5 %.4f | gated mean %.4f sd %.4f p5 %.4f | P(gated>neutral) %.2f P(equal) %.2f | P(neutral<0) %.3f P(gated<0) %.3f" % (
    tot[:, 0].mean(), tot[:, 0].std(), np.quantile(tot[:, 0], .05), tot[:, 1].mean(), tot[:, 1].std(), np.quantile(tot[:, 1], .05),
    (tot[:, 1] > tot[:, 0]).mean(), (tot[:, 1] == tot[:, 0]).mean(), (tot[:, 0] < 0).mean(), (tot[:, 1] < 0).mean()))
print("expected number of fires in 29 sessions: %.1f; P(no fire) ~ %.2f" % (29 * fire.mean(), (1 - fire.mean()) ** 29))

# 2021 holdout (never looked at by the authors: their study starts 2022). fit windows are short (data starts 2020).
d21 = day.index[(day.index >= "2020-10-01") & (day.index < "2022-01-01")]
d21 = pd.DatetimeIndex([x for x in d21 if day.loc[:x].m.notna().sum() > 150])
mh21, s21, th21 = wf(MarketUsRevGated90, d21)
f21 = mh21 != 0
z21 = np.sign(mh21[f21]) * day.loc[d21, "m"][f21]
print("\nHOLDOUT %s..%s (pre-study period, short fit window): slope range %.3f..%.3f, fired %d of %d, hit %.2f, bet %.1f bps, t %.2f" % (
    d21.min().date(), d21.max().date(), s21.min(), s21.max(), f21.sum(), len(f21), (z21 > 0).mean(), 1e4 * z21.mean(), tstat(z21)))
# fixed-threshold version over the entire data: |ndx|>=2% and reversal sign (no fitting)
x = d[d.us_ndx_r1.abs() >= 0.02]
z = -np.sign(x.us_ndx_r1) * x.m
print("fixed rule (|ndx|>=2%, bet reversal) by year: ", {yr: (len(v), round(1e4 * v.mean()), round((v > 0).mean(), 2)) for yr, v in z.groupby(z.index.year)})

# --- 3. practice sessions
rp = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "scores.csv", parse_dates=["date"]).set_index("date")
pr = rp.loc["2026-10-12":"2026-11-11"]
dg = pr["lgbm_res_bag_g90"] - pr["lgbm_res_bag"]
print("\npractice 21 sessions: neutral total %.4f, g90 total %.4f; diff by fired day:" % (pr.lgbm_res_bag.sum(), pr.lgbm_res_bag_g90.sum()))
print(pd.DataFrame({"m": pr.all_1, "neutral": pr.lgbm_res_bag, "g90": pr.lgbm_res_bag_g90, "diff": dg, "us_ndx": day.loc[pr.index, "us_ndx_r1"], "us_src": day.loc[pr.index, "us_src"], "dup": day.loc[pr.index, "us_dup"]})[dg != 0].round(4))
print("diff excluding 11/06: %.4f total" % dg.drop(pd.Timestamp("2026-11-06")).sum())
# also 27-session replay from 10/01
print("neutral score vs m on practice: slope %.3f ; avg n_up %.1f" % (np.polyfit(pr.all_1, pr.lgbm_res_bag, 1)[0], pr.lgbm_res_bag_n_up.mean()))
print("market recently: sd of m last 60 days %.0f bps, last 250 %.0f, 2022-2025 %.0f ; mean m last 60 %.1f bps" % (
    1e4 * day.m.dropna()[-60:].std(), 1e4 * day.m.dropna()[-250:].std(), 1e4 * day.m["2022":"2025"].std(), 1e4 * day.m.dropna()[-60:].mean()))
print("done in %.0fs" % (time.time() - t0))
