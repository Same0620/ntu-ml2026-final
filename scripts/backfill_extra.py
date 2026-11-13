"""Backfill the extra exchange datasets (src/data_sources/extra.py) from 2020, politely.

One process per exchange (they are different servers, so the two can run side by side):
    python scripts/backfill_extra.py twse
    python scripts/backfill_extra.py tpex --datasets daytrade margin
    python scripts/backfill_extra.py parse     # cached responses -> data/live/extra/<sid>.csv (offline)

- Dataset by dataset (most promising first), day by day over the trading days in
  data/live/market/2330.csv; days already cached are skipped, so it resumes where it stopped.
- Pacing: TWSE 3 s, TPEx 2 s between requests (exchanges.py's limits; TWSE bans fast clients).
- Pauses 05:00-09:30 local time, when the Phase 2 file is made and the daily update needs TWSE.
- A failed request (network error or a ban page) waits 10 minutes; three failures in a row
  wait an hour. A day the exchange answers without data is logged and skipped (not cached).
Log: outputs/logs/backfill_<host>.log
"""
import _setup  # noqa: F401

import argparse
import datetime as dt
import time

import pandas as pd

from src.core import paths
from src.data_sources.exchanges import Source
from src.data_sources.extra import FETCH, ORDER

PAUSE = (dt.time(5, 0), dt.time(9, 30))


def log(host, msg):
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    out = paths.OUTPUTS / "logs"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"backfill_{host}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host", choices=sorted(FETCH) + ["parse"])
    ap.add_argument("--datasets", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default=None, help="default: last day in data/live/market/2330.csv")
    a = ap.parse_args()
    days = pd.to_datetime(pd.read_csv(paths.LIVE / "market" / "2330.csv", usecols=["date"])["date"])
    days = sorted(d for d in days if d >= pd.Timestamp(a.start) and (a.end is None or d <= pd.Timestamp(a.end)))
    if a.host == "parse":
        from src.core.data import load_info
        from src.data_sources.extra import build
        meta = pd.read_csv(paths.LIVE / "meta" / "stocks.csv", dtype=str)
        otc = set(meta.loc[meta["exchange"].str.lower().str.contains("tpex|otc"), "sid"])
        out = build(days, [str(s) for s in load_info(paths.LIVE)["Top100@Y"]], otc)
        print(f"wrote {out} ({len(otc)} TPEx stocks)")
        return
    src = Source(verbose=False)
    log(a.host, f"start: {a.datasets}, {len(days)} trading days {days[0].date()}..{days[-1].date()}")
    for name in a.datasets:
        if name == "exrights":                   # monthly ranges, not days
            from src.data_sources.extra import exrights_month
            t0 = time.time()
            for m in pd.period_range(days[0], days[-1], freq="M"):
                if m.end_time.date() >= dt.date.today():
                    continue                     # an unfinished month is not cached
                while True:
                    try:
                        exrights_month(a.host, src, m)
                        break
                    except Exception as e:
                        log(a.host, f"exrights {m}: {str(e)[:160]}; waiting 10 min")
                        time.sleep(600)
            log(a.host, f"exrights done ({time.time() - t0:.0f}s)")
            continue
        fetch, t0, got, empty, layout = FETCH[a.host][name], time.time(), 0, [], []
        for i, d in enumerate(days):
            while PAUSE[0] <= dt.datetime.now().time() < PAUSE[1]:
                time.sleep(300)
            fails = 0
            while True:
                try:
                    p = fetch(src, d)
                    break
                except (AssertionError, KeyError, IndexError, StopIteration) as e:
                    # flows / quotes: the daily-update parser expects today's table layout; the raw
                    # response is already cached, the extra parser handles older layouts
                    layout.append(str(d.date()))
                    p = True
                    break
                except Exception as e:   # network error / ban page (after exchanges.py's own 3 retries)
                    fails += 1
                    wait = 3600 if fails % 3 == 0 else 600
                    log(a.host, f"{name} {d.date()}: {str(e)[:160]}; failure {fails}, waiting {wait // 60} min")
                    time.sleep(wait)
            if p is None or (hasattr(p, "empty") and p.empty):
                empty.append(str(d.date()))
            else:
                got += 1
            if (i + 1) % 100 == 0:
                log(a.host, f"{name}: {i + 1}/{len(days)} days ({time.time() - t0:.0f}s)")
        log(a.host, f"{name} done: {got} days with data, {len(empty)} without"
            + (f" (first: {empty[:5]})" if empty else "")
            + (f"; {len(layout)} in an older table layout (from {layout[0]})" if layout else "")
            + f" ({time.time() - t0:.0f}s)")
    log(a.host, "finished")


if __name__ == "__main__":
    main()
