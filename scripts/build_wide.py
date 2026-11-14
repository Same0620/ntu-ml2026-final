"""Build the wider training universe: price files for ~500 more stocks in data/wide/market/.

Universe (fixed before any data was seen, Nov 12): the N (default 500) most-traded common
stocks (4-digit codes; ETFs start with 0) outside our 100, by median daily traded value over
2020-01..2021-12, with at least 250 trading days in that window. Chosen on 2020-21 only, so the
2022+ months used for testing are not part of the choice; stocks are kept until they delist.

Steps: parse the cached exchange responses (scripts/backfill_extra.py: quotes, flows, holding,
ex-rights) -> select -> write the extra stocks' files -> rebuild our 100 the same way into
outputs/experiments/wide/validate/ and compare with data/live/market/ (must match: prices up
to a constant factor, volume, trades, value, flows, holding; indicators after warm-up).

    python scripts/build_wide.py              # needs the backfill of flows, quotes, holding, ex-rights
Output: data/wide/market/<sid>.csv, outputs/experiments/wide/universe.csv, validate.txt
"""
import _setup  # noqa: F401

import argparse
import time

import numpy as np
import pandas as pd

from src.core import paths
from src.core.data import load_info
from src.data_sources import exchanges as ex
from src.data_sources.wide import WIDE, parse_days, write_stock_files

OUT = paths.OUTPUTS / "experiments" / "wide"


def validate(sids, vdir):
    cols = open(paths.LIVE / "market" / "2330.csv", encoding="utf-8").readline().strip().split(",")
    names = ["close", "open", "high", "low", "n_trades", "value", "volume", "foreign_hold",
             "foreign_net", "trust_net", "dealer_self_net", "dealer_hedge_net"]
    stats = {n: [] for n in names + ["RSI", "SMA_rel", "rows_live", "rows_rebuilt"]}
    for s in sids:
        p = vdir / "market" / f"{s}.csv"
        if not p.exists():
            continue
        a = pd.read_csv(paths.LIVE / "market" / f"{s}.csv", parse_dates=["date"]).set_index("date")
        b = pd.read_csv(p, parse_dates=["date"]).set_index("date")
        stats["rows_live"].append(len(a))
        stats["rows_rebuilt"].append(len(b))
        idx = a.index.intersection(b.index)
        a, b = a.loc[idx], b.loc[idx]
        for n, c in zip(names, cols[1:13]):
            if n in ("close", "open", "high", "low"):        # up to a constant factor
                k = (a[c] / b[c]).median()
                stats[n].append(float(((b[c] * k) / a[c] - 1).abs().quantile(0.99)))
            else:
                stats[n].append(float(((a[c] - b[c]).abs() > 1e-6 * (1 + a[c].abs())).mean()))
        late = idx >= idx[min(len(idx) - 1, 60)]
        stats["RSI"].append(float((a["RSI"] - b["RSI"]).abs()[late].quantile(0.99)))
        stats["SMA_rel"].append(float(((a["SMA"] / a[cols[1]]) - (b["SMA"] / b[cols[1]])).abs()[late].quantile(0.99)))
    lines = [f"rebuilt {len(stats['rows_live'])} of our stocks; rows: live {sum(stats['rows_live'])}, "
             f"rebuilt {sum(stats['rows_rebuilt'])}",
             "prices: 99th-percentile relative difference after a constant factor (worst stock); "
             "other columns: share of rows that differ (worst stock); RSI / SMA: 99th pct abs diff"]
    lines += [f"  {n}: worst {max(v):.3g}, median {np.median(v):.3g}" for n, v in stats.items() if v and not n.startswith("rows")]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--through", default=None, help="last day (default: last day in data/live)")
    a = ap.parse_args()
    t0 = time.time()
    days = pd.to_datetime(pd.read_csv(paths.LIVE / "market" / "2330.csv", usecols=["date"])["date"])
    days = [d for d in days if a.through is None or d <= pd.Timestamp(a.through)]
    raw, bad = parse_days(days)
    print(f"parsed {len(days)} days, {raw['close'].shape[1]} common stocks ({time.time() - t0:.0f}s); "
          f"days a source could not be parsed: {bad}", flush=True)
    ours = [str(s) for s in load_info(paths.LIVE)["Top100@Y"]]
    win = raw["turnover"].loc["2020-01-01":"2021-12-31"]
    traded = (raw["volume"].loc["2020-01-01":"2021-12-31"] > 0).sum()
    med = win.where(raw["volume"].loc[win.index] > 0).median()
    pick = med[(traded >= 250) & ~med.index.isin(ours)].sort_values(ascending=False).head(a.n)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sid": pick.index, "median_value_2020_21": pick.to_numpy()}).to_csv(OUT / "universe.csv", index=False)
    print(f"universe: {len(pick)} stocks, median daily value {pick.min() / 1e6:.0f}M..{pick.max() / 1e6:.0f}M TWD")
    # whole months: the cache (scripts/backfill_extra.py) is keyed by calendar month, so a range that
    # ends mid-month (e.g. --through 2023-12-31 ends on the 29th, the last trading day) would miss it
    exr = ex.ex_rights(ex.Source(offline=True, verbose=False), days[0].replace(day=1), days[-1] + pd.offsets.MonthEnd(0))
    print(f"{len(exr)} ex-rights records")
    written = write_stock_files(raw, list(pick.index), exr, WIDE)
    print(f"wrote {len(written)} files to {WIDE.relative_to(paths.ROOT)}/market ({time.time() - t0:.0f}s)")
    vdir = OUT / "validate_full"
    write_stock_files(raw, ours, exr, vdir)
    text = validate(ours, vdir)
    (OUT / "validate.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
