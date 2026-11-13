"""Hourly bars incl. pre/post market (Yahoo, last 730 days) -> data/<ticker>.json. Run from the repo root."""
import json, time, requests
OUT = "outputs/experiments/after_hours/data/"
s = requests.Session(); s.headers.update({"User-Agent": "Mozilla/5.0"})
for t in ("NQ=F", "TSM", "NVDA", "ES=F"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(t)}?range=730d&interval=60m&includePrePost=true"
    p = s.get(url, timeout=30).json()["chart"]["result"][0]
    q = p["indicators"]["quote"][0]
    json.dump({"t": p["timestamp"], "close": q["close"], "volume": q["volume"]}, open(OUT + t.replace("=", "_") + ".json", "w"))
    time.sleep(1)
