"""cap vs g90 (and two hybrids) on the same days: walk-forward 2022-01..2026-10, the Phase 2 replay
(Oct 1 - Nov 12, 2026), random 29-session windows, and rank against the real teams in practice.

  cap        lgbm_res_bag, rule beta_neutral_cap (count of 1s within 18-34), never a market bet
  g90        lgbm_res_bag, rule gated: all 1s / all 0s on the ~10% biggest Nasdaq nights, else beta_neutral
  g90+cap    g90's bets, cap on the other days
  ones-only  cap, plus only the all-1s bet (after a big US sell-off), as the red-team suggested

Run from the repo root: python outputs/experiments/cap_vs_g90/evaluate.py
"""
import sys
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.decisions import decide
from src.core.market import MarketUsRevGated90, daily_market
from src.core.data import load_info
from src.core.panels import build_panel
from compare_leaderboard import load_state
from residual_check import nw_t
OUT = paths.OUTPUTS / "experiments" / "cap_vs_g90"
pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
data = paths.data_dir(); info = load_info(data)
df, feats = build_panel("features", data, info["Top100@Y"], fresh_us=True)
day = daily_market(df, info["Top50@Y"])
bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
bt = bt[bt.month <= "2026-10"].reset_index(drop=True)
dates = pd.DatetimeIndex(np.sort(bt.date.unique()))
mh = []
for per, ds in pd.Series(dates, index=dates).groupby(dates.to_period("M")):
    mh.append(MarketUsRevGated90().fit(day[day.index < per.start_time]).predict(day.loc[ds.index]))
mh = pd.concat(mh)
sc = lambda y: ((2 * np.asarray(y) - 1) * bt.r).groupby(bt.date).mean()
cap_y = decide(bt, bt.s, None, "beta_neutral_cap")
bet = bt.date.map(mh).to_numpy()
rules = {"cap": cap_y,
         "g90": decide(bt, bt.s, mh, "gated", "r_res"),
         "g90+cap": np.where(bet > 0, 1, np.where(bet < 0, 0, cap_y)),
         "ones-only": np.where(bet > 0, 1, cap_y)}
B = pd.DataFrame({k: sc(v) for k, v in rules.items()})
# replay: real daily-retrained files; hybrids from the cap file + g90's bet days
s = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "scores.csv", dtype={"date": str}).set_index("date")
s = s[s.index >= "2026-10-01"]
g_up, g_dn = s["lgbm_res_bag_g90_n_up"] == 50, s["lgbm_res_bag_g90_n_up"] == 0
Rp = pd.DataFrame({"cap": s["lgbm_res_bag_cap"], "g90": s["lgbm_res_bag_g90"]})
Rp["g90+cap"] = np.where(g_up, s["all_1"], np.where(g_dn, s["all_0"], s["lgbm_res_bag_cap"]))
Rp["ones-only"] = np.where(g_up, s["all_1"], s["lgbm_res_bag_cap"])
Rp = Rp.dropna()

def table(X, name):
    rows = {}
    for k in X:
        x, dlt = X[k], X[k] - X["cap"]
        rows[k] = {"bps/day": 1e4 * x.mean(), "t": nw_t(x.to_numpy()), "sd": 1e4 * x.std(), "worst": 1e4 * x.min(),
                   "best": 1e4 * x.max(), "vs cap": 1e4 * dlt.mean(), "vs cap t": nw_t(dlt.to_numpy()) if dlt.abs().sum() else 0,
                   "days differ": int((dlt.abs() > 1e-12).sum())}
        if name == "backtest":
            rows[k].update({str(y): 1e4 * x[x.index.year == y].mean() for y in sorted(set(x.index.year))})
    print(f"\n{name}: {len(X)} days ({X.index[0]}..{X.index[-1]})"); t = pd.DataFrame(rows).T
    print(t.round(2).to_string()); return t
tb = table(B, "backtest")
tr = table(Rp, "Phase 2 replay")
fired = mh != 0
print(f"\ng90 bet days in the backtest: {int(fired.sum())} of {len(mh)} ({fired.mean():.1%}); all 1s {int((mh > 0).sum())}, all 0s {int((mh < 0).sum())}")
for side, k in (("all-1s bets", mh > 0), ("all-0s bets", mh < 0)):
    z = np.sign(mh[k]) * day.loc[mh.index[k], "m"]
    print(f"  {side}: {int(k.sum())} days, right {(z > 0).mean():.0%}, {1e4 * z.mean():+.0f} bps per bet day vs cap on those days {1e4 * B.loc[k[k].index, 'cap'].mean():+.0f}")
# 29-session windows (contiguous), all of 2022-26 and the more volatile 2025-26 only
def windows(X, n=29):
    tot = X.rolling(n).sum().dropna()
    out = {}
    for k in X:
        out[k] = {"mean total": tot[k].mean(), "sd": tot[k].std(), "5th pct": tot[k].quantile(0.05), "95th pct": tot[k].quantile(0.95),
                  "P(total<0)": (tot[k] < 0).mean(), "P(beats cap)": (tot[k] > tot["cap"] + 1e-12).mean(),
                  "P(loses to cap)": (tot[k] < tot["cap"] - 1e-12).mean()}
    return pd.DataFrame(out).T
w_all, w_new = windows(B), windows(B[B.index >= "2025-01-01"])
print("\n29-session totals (score units, as the leaderboard), all windows 2022-01..2026-10:"); print(w_all.round(4).to_string())
print("\nsame, windows inside 2025-01..2026-10 only:"); print(w_new.round(4).to_string())
# rank against the real teams over the practice sessions
st, lb = load_state(sorted((paths.DATA / "leaderboard").glob("state_*.json"))[-1])
d12 = pd.read_csv(paths.DATA / "leaderboard" / "day_2026-11-12.csv").assign(date="2026-11-12")
lb = pd.concat([lb[["date", "team", "score"]], d12[["date", "team", "score"]]])
lb = lb[lb["date"].isin(Rp.index)]
P = lb.pivot_table(index="team", columns="date", values="score")
P = P.drop(index=[t for t in P.index if t == st.get("myTeam")], errors="ignore")
days_ = sorted(lb["date"].unique()); n = len(days_)
filled = P.reindex(columns=days_).fillna(Rp["cap"].reindex(days_) * 0 + s.loc[days_, "all_0"])    # missing day = all 0s (competition rule)
regular = P.notna().sum(1) >= 0.8 * n
print(f"\npractice sessions {days_[0]}..{days_[-1]} ({n}); teams {len(P)}, of which {int(regular.sum())} submitted on 80%+ of them")
for k in Rp:
    ours = Rp.loc[days_, k]
    tot_rank = 1 + int((filled.sum(1) > ours.sum()).sum())
    reg_rank = 1 + int((filled[regular].sum(1) > ours.sum()).sum())
    print(f"  {k:10s} total {ours.sum():+.4f}: rank {tot_rank} of {len(P) + 1} (missing days = all 0s); "
          f"{reg_rank} of {int(regular.sum()) + 1} among regular teams")
top = filled.sum(1).sort_values(ascending=False)
print("  all teams' totals (missing = all 0s): " + ", ".join(f"#{i + 1} {top.iloc[i]:+.4f}" for i in (0, 1, 2, 4, 9) if i < len(top))
      + f", median {top.median():+.4f}")
# holdout for the all-1s / all-0s asymmetry: 2020-21, used by no earlier market study.
# Fixed rule (no fitting): bet against last night's Nasdaq when |move| >= 2%.
h = day[day.index < "2022-01-01"].dropna(subset=["us_ndx_r1", "m"])
print(f"\nholdout {h.index[0].date()}..{h.index[-1].date()}, fixed rule |Nasdaq| >= 2%:")
for side, k in (("after a US drop -> all 1s", h["us_ndx_r1"] <= -0.02), ("after a US rally -> all 0s", h["us_ndx_r1"] >= 0.02)):
    z = -np.sign(h.loc[k, "us_ndx_r1"]) * h.loc[k, "m"]
    print(f"  {side}: {int(k.sum())} days, right {(z > 0).mean():.0%}, {1e4 * z.mean():+.0f} bps per bet day (t {z.mean() / z.std() * np.sqrt(len(z)):+.2f})")
a = day.dropna(subset=["us_ndx_r1", "m"])
print("all years 2020-2026, same fixed rule:")
for side, k in (("after a US drop -> all 1s", a["us_ndx_r1"] <= -0.02), ("after a US rally -> all 0s", a["us_ndx_r1"] >= 0.02)):
    z = -np.sign(a.loc[k, "us_ndx_r1"]) * a.loc[k, "m"]
    print(f"  {side}: {int(k.sum())} days, right {(z > 0).mean():.0%}, {1e4 * z.mean():+.0f} bps per bet day (t {z.mean() / z.std() * np.sqrt(len(z)):+.2f})")
B.to_csv(OUT / "backtest_daily.csv"); Rp.to_csv(OUT / "replay_daily.csv")
pd.concat({"backtest": tb, "replay": tr}).to_csv(OUT / "summary.csv")
pd.concat({"all": w_all, "2025-26": w_new}).to_csv(OUT / "windows29.csv")
