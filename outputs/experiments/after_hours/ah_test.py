"""Do US after-hours moves (US cash close -> 08:50 Taiwan) predict Taiwan's open -> close,
beyond what the 09:00 open already prices?"""
import sys, json
sys.path.insert(0, "scripts")
import _setup  # noqa
import numpy as np, pandas as pd
from src.core import paths
from src.core.data import load_info
from residual_check import nw_t
AH = "outputs/experiments/after_hours/data/"
info = load_info(paths.LIVE)
top50 = [str(x) for x in info["Top50@Y"]]
O, C = {}, {}
for s in top50:
    f = pd.read_csv(paths.LIVE / "market" / f"{s}.csv", parse_dates=["date"]).set_index("date")
    C[s], O[s] = f.iloc[:, 0], f.iloc[:, 1]
O, C = pd.DataFrame(O), pd.DataFrame(C)
m = (C / O - 1).mean(1); gap = (O / C.shift() - 1).mean(1)
us = pd.read_csv(paths.LIVE / "global" / "us_daily.csv", parse_dates=["us_date"]).set_index("us_date")["^IXIC"]
us_ret = us.pct_change()
def bars(t):
    d = json.load(open(AH + t.replace("=", "_") + ".json"))
    x = pd.Series(d["close"], index=pd.to_datetime(d["t"], unit="s", utc=True), dtype=float).dropna()
    return x
rows = []
series = {t: bars(t) for t in ("NQ=F", "TSM", "NVDA")}
first = {t: x.index[0] for t, x in series.items()}
for day in m.index[m.index >= "2024-01-01"]:
    u_dates = us_ret.index[us_ret.index < day]
    if not len(u_dates): continue
    u = u_dates[-1]
    close_et = pd.Timestamp(u.date()).tz_localize("America/New_York") + pd.Timedelta(hours=16)
    cutoff = pd.Timestamp(day.date()).tz_localize("Asia/Taipei") + pd.Timedelta(hours=8, minutes=50)
    row = dict(date=day, m=m[day], gap=gap[day], us_cash=us_ret[u])
    for t, x in series.items():
        if close_et < first[t] + pd.Timedelta(days=1): continue
        end = x.index + pd.Timedelta(hours=1)          # bar end
        ref = x[end <= close_et]
        late = x[end <= cutoff]
        if len(ref) and len(late) and (close_et - ref.index[-1]) < pd.Timedelta(hours=3):
            row[t] = late.iloc[-1] / ref.iloc[-1] - 1
    rows.append(row)
T = pd.DataFrame(rows).set_index("date")
pd.set_option("display.width", 200)
for t in ("NQ=F", "TSM", "NVDA"):
    D = T.dropna(subset=[t, "m", "gap"])
    X = np.column_stack([np.ones(len(D)), D[t], D["gap"]])
    b = np.linalg.lstsq(X, D["m"], rcond=None)[0]
    k = np.polyfit(D[t], D["gap"], 1)[0]
    print(f"{t:5s} {len(D)} days ({D.index[0].date()}..{D.index[-1].date()}): sd of after-hours move {D[t].std():.2%}")
    print(f"   corr(after-hours, Taiwan opening gap) {D[t].corr(D['gap']):+.2f}  -> the open prices it (gap moves {k:.2f}x the after-hours move)")
    print(f"   corr(after-hours, Taiwan open->close) {D[t].corr(D['m']):+.2f};  m ~ after-hours + gap: slopes {b[1]:+.3f}, {b[2]:+.3f}")
    big = D[D[t].abs() >= D[t].abs().quantile(0.9)]
    pay = np.sign(big[t]) * big["m"]
    print(f"   biggest 10% after-hours moves ({len(big)} days, |move| >= {D[t].abs().quantile(0.9):.2%}): Taiwan went the same way "
          f"open->close on {(pay > 0).mean():.0%}; all-in bet that way {1e4 * pay.mean():+.0f} bps/bet day (t {pay.mean() / pay.std() * np.sqrt(len(pay)):+.2f})")
    # unpriced part: after-hours move minus what the open usually prices
    D = D.assign(unpriced=D[t] - D["gap"] / k if k else np.nan)
    bu = D[D["unpriced"].abs() >= D["unpriced"].abs().quantile(0.9)]
    pu = np.sign(bu["unpriced"]) * bu["m"]
    print(f"   biggest 10% 'unpriced' moves (after-hours not matched by the open): same way {(pu > 0).mean():.0%}, "
          f"{1e4 * pu.mean():+.0f} bps/bet day (t {pu.mean() / pu.std() * np.sqrt(len(pu)):+.2f})")
print("\nrecent days:")
print((T.tail(8)[["us_cash", "NQ=F", "TSM", "NVDA", "gap", "m"]] * 100).round(2).to_string())
T.to_csv(AH + "ah_table.csv")
