"""How did our 50 stocks trade (open->close) in the Taiwan session right after each Broadcom report?

Run from the repo root:
    python outputs/experiments/avgo_dec10/analyze.py          # downloads to data/, writes results.txt
Sources: SEC EDGAR (Broadcom's 8-K item 2.02 = results release, filed the day of the release, after
the US close) and Yahoo daily AVGO prices; Taiwan prices from data/live/market.

Definitions, fixed before looking at the open->close results:
- bad report: AVGO opened >= 3% below its report-day close the next US day (the market's verdict);
- Broadcom chain among our 50, by supply-chain role: 2330 TSMC (makes its chips), 3711 ASE
  (packaging), 2345 Accton (switches on Broadcom silicon), 2383 Elite Material (switch board laminate);
- the affected Taiwan session: the first Taiwan trading day after the US report date.
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, "scripts")
import _setup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.core import paths  # noqa: E402
from src.core.data import load_info, load_stock  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = OUT / "data"
BAD = -0.03
CHAIN = ["2330", "3711", "2345", "2383"]
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def fetch():
    DATA.mkdir(exist_ok=True)
    req = urllib.request.Request("https://data.sec.gov/submissions/CIK0001730168.json",
                                 headers={"User-Agent": "course-research-script research@example.org"})
    f = json.load(urllib.request.urlopen(req, timeout=30))["filings"]["recent"]
    dates = sorted(f["filingDate"][i] for i in range(len(f["form"])) if f["form"][i] == "8-K" and "2.02" in f["items"][i])
    json.dump(dates, open(DATA / "avgo_report_dates.json", "w"))
    u = "https://query1.finance.yahoo.com/v8/finance/chart/AVGO?range=10y&interval=1d"
    j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))
    j = j["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    idx = pd.to_datetime(j["timestamp"], unit="s").tz_localize("UTC").tz_convert("America/New_York").normalize().tz_localize(None)
    pd.DataFrame({"open": q["open"], "close": q["close"]}, index=idx).dropna().to_csv(DATA / "avgo_daily.csv")


def stats(x, label):
    x = np.asarray(x, float)
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
    say(f"  {label:44s} n {len(x):4d}  mean {100 * x.mean():+.2f}%  median {100 * np.median(x):+.2f}%  "
        f"up {np.mean(x > 0):.0%}  t {t:+.2f}")


def main():
    if "--no-fetch" not in sys.argv:
        fetch()
    a = pd.read_csv(DATA / "avgo_daily.csv", index_col=0, parse_dates=True)
    dates = pd.to_datetime(json.load(open(DATA / "avgo_report_dates.json")))
    sids = load_info(paths.LIVE)["Top50@Y"]
    O, C = {}, {}
    for s in sids:
        d = load_stock(paths.LIVE, s).set_index("date")
        O[s], C[s] = d.open, d.close
    O, C = pd.DataFrame(O), pd.DataFrame(C)
    O.index = C.index = pd.to_datetime(O.index)
    OC, GAP = C / O - 1, O / C.shift(1) - 1
    tw = OC.index

    rows = []
    for d in dates:
        if d not in a.index or d < tw.min():
            continue
        i = a.index.get_loc(d)
        nxt = tw[tw > d]
        if i + 1 >= len(a) or not len(nxt) or nxt[0] > tw.max():
            continue
        rows.append({"report": d.date(), "avgo_gap": a.open.iloc[i + 1] / a.close.iloc[i] - 1,
                     "avgo_next_cc": a.close.iloc[i + 1] / a.close.iloc[i] - 1, "session": nxt[0]})
    R = pd.DataFrame(rows)
    R["bad"] = R.avgo_gap <= BAD
    ev, nb = pd.DatetimeIndex(R.session), ~R.bad.to_numpy()
    say(f"Broadcom reports {len(dates)} ({dates.min().date()}..{dates.max().date()}); with Taiwan data "
        f"({tw.min().date()}..{tw.max().date()}): {len(R)}, of which clearly bad (AVGO opened <= -3%): {int(R.bad.sum())}")

    link = GAP.loc[ev].apply(lambda g: np.corrcoef(R.avgo_gap.to_numpy(), g.to_numpy())[0, 1])
    say(f"\nDoes the news reach a stock's Taiwan open? corr(AVGO's verdict, the stock's opening gap) over the "
        f"{len(R)} sessions: max {link.max():+.2f} ({link.idxmax()}), median {link.median():+.2f}. "
        f"Chain: " + ", ".join(f"{s} {link[s]:+.2f}" for s in CHAIN))

    B, M = OC.loc[ev, CHAIN].mean(1).to_numpy(), OC.loc[ev].mean(1).to_numpy()
    say("\nOpen->close in the Taiwan session after a report that was NOT clearly bad:")
    stats(B[nb], "4-stock Broadcom chain")
    stats(M[nb], "all 50 stocks")
    stats((B - M)[nb], "chain minus the 50-stock average")
    keep = nb & (R.session != pd.Timestamp("2020-03-13")).to_numpy()
    stats(B[keep], "chain, without 2020-03-13 (COVID rebound)")
    stats(M[keep], "all 50, without 2020-03-13")
    say("After a clearly bad report:")
    stats(B[~nb], "chain")
    stats(M[~nb], "all 50")
    big = (R.avgo_gap >= 0.05).to_numpy()
    say("After a big beat (AVGO opened >= +5%):")
    stats(B[big], "chain")
    stats(M[big], "all 50")
    say("Every other day:")
    stats(OC.drop(index=ev)[CHAIN].mean(1).dropna(), "chain")
    stats(OC.drop(index=ev).mean(1).dropna(), "all 50")

    say("\nPer stock in the chain, sessions after a not-bad report:")
    for s in CHAIN:
        x = OC.loc[ev[nb], s]
        say(f"  {s}: mean {100 * x.mean():+.2f}%, up {np.mean(x > 0):.0%} of {len(x)}; opening gap {100 * GAP.loc[ev[nb], s].mean():+.2f}%; "
            f"after bad reports {100 * OC.loc[ev[~nb], s].mean():+.2f}%")
    T = R.assign(chain_oc=100 * B, all50_oc=100 * M, avgo_gap=100 * R.avgo_gap, avgo_next_cc=100 * R.avgo_next_cc)
    say("\nPer report (%):")
    say(T.round(2).to_string(index=False))
    T.to_csv(OUT / "by_report.csv", index=False)
    (OUT / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
