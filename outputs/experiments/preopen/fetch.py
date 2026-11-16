"""Daily Yahoo history (open, close) for the pre-open signals, 2004-01-01 .. today, and hourly bars
(last ~730 days) for the Asian first-hour fade. Saves data/daily_<ticker>.csv, data/hourly_<ticker>.csv.
Run from the repo root: python outputs/experiments/preopen/fetch.py
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "data"
DAILY = ["^TWII", "^N225", "^KS11", "^SOX", "^IXIC", "^GSPC", "^VIX", "TSM", "2330.TW", "TWD=X"]
HOURLY = ["^N225", "^KS11", "^TWII"]


def chart(t, **q):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(t)}?" + urllib.parse.urlencode(q)
    j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))
    r = j["chart"]["result"][0]
    tz = r["meta"]["exchangeTimezoneName"]
    qd = r["indicators"]["quote"][0]
    ts = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(tz)
    return pd.DataFrame({"open": qd["open"], "high": qd["high"], "low": qd["low"], "close": qd["close"],
                         "volume": qd.get("volume")}, index=ts), tz


def main():
    OUT.mkdir(exist_ok=True)
    p1, p2 = int(pd.Timestamp("2004-01-01", tz="UTC").timestamp()), int(time.time())
    for t in DAILY:
        d, tz = chart(t, period1=p1, period2=p2, interval="1d")
        d.index = pd.to_datetime(d.index.date)          # the exchange's local calendar date
        d = d[~d.index.duplicated(keep="last")].dropna(subset=["close"])
        d.index.name = "date"
        d.to_csv(OUT / f"daily_{t.replace('^', '')}.csv")
        print(f"{t:8s} {tz:20s} {d.index[0].date()}..{d.index[-1].date()} {len(d)} days")
    for t in HOURLY:
        d, tz = chart(t, range="730d", interval="1h")
        d.index = d.index.tz_convert("Asia/Taipei").tz_localize(None)
        d.index.name = "start_taipei"
        d.dropna(subset=["close"]).to_csv(OUT / f"hourly_{t.replace('^', '')}.csv")
        print(f"{t:8s} hourly {d.index[0]}..{d.index[-1]} {len(d)} bars (bar start, Taiwan time)")




def stocks():
    """Yahoo daily open/close for today's 50 scored stocks (the pre-2020 proxy for the target):
    python outputs/experiments/preopen/fetch.py stocks"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.core import paths
    from src.core.data import load_info
    otc = {"8069", "3293", "6223", "3529", "6488", "5347", "5274", "8299", "6274"}
    p1, p2 = int(pd.Timestamp("2004-01-01", tz="UTC").timestamp()), int(time.time())
    for s in [str(x) for x in load_info(paths.LIVE)["Top50@Y"]]:
        t = f"{s}.TWO" if s in otc else f"{s}.TW"
        d, _ = chart(t, period1=p1, period2=p2, interval="1d")
        d.index = pd.to_datetime(d.index.date)
        d = d[~d.index.duplicated(keep="last")].dropna(subset=["open", "close"])
        d = d[(d.open > 0) & (d.volume.fillna(0) > 0)]
        d.index.name = "date"
        d.to_csv(OUT / f"stock_{s}.csv")
        print(f"{t:8s} {d.index[0].date()}..{d.index[-1].date()} {len(d)} days")


if __name__ == "__main__":
    import sys
    stocks() if sys.argv[1:] == ["stocks"] else main()
