"""Daily prices of the 100 stocks before the course data starts (Yahoo chart API, 2008 .. 2020-03) -> cache/old/<sid>.csv.
Prices are multiplied by adjclose / close, so overnight returns are right across ex-dividend days."""
import json, time, urllib.request
import pandas as pd
from common import CACHE, ROOT
from src.core import paths
from src.core.data import load_info
out = CACHE / "old"; out.mkdir(parents=True, exist_ok=True)
meta = pd.read_csv(ROOT / "data/live/meta/stocks.csv", dtype=str).set_index("sid")["exchange"]
p1, p2 = (int(pd.Timestamp(x, tz="UTC").timestamp()) for x in ("2008-01-01", "2020-04-01"))
bad = []
for s in map(str, load_info(paths.LIVE)["Top100@Y"]):
    f = out / f"{s}.csv"
    if f.exists():
        continue
    order = [".TWO", ".TW"] if "TPEX" in str(meta.get(s, "")).upper() else [".TW", ".TWO"]
    for sfx in order:
        try:
            u = f"https://query1.finance.yahoo.com/v8/finance/chart/{s}{sfx}?period1={p1}&period2={p2}&interval=1d"
            j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))
            r = j["chart"]["result"][0]; q = r["indicators"]["quote"][0]
            d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")})
            d["adj"] = r["indicators"]["adjclose"][0]["adjclose"]
            d.insert(0, "date", pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("Asia/Taipei").strftime("%Y-%m-%d"))
            d = d.dropna().drop_duplicates("date"); d = d[d["volume"] > 0]
            k = d["adj"] / d["close"]
            for c in ("open", "high", "low", "close"):
                d[c] *= k
            d.drop(columns="adj").to_csv(f, index=False); break
        except Exception as e:
            err = f"{type(e).__name__} {e}"
        time.sleep(.5)
    else:
        bad.append((s, err))
    time.sleep(.3)
print("files", len(list(out.glob("*.csv"))), "missing", bad)
