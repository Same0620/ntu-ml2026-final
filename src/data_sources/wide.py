"""A wider training universe: price files like data/live/market/<sid>.csv for any listed stock,
rebuilt from the cached exchange responses (scripts/backfill_extra.py).

Same construction as exchanges.extend(): raw quotes x an adjustment factor that is multiplied
by (previous close / reference price) whenever the day's reference price (close - change) differs
from the previous close (the zip's ratio; this also catches capital reductions and splits), the
ex-rights list as the fallback when no change is published, and, on the first day after a capital
reduction (no change, no list entry, a move beyond the 10% limit), the close as the reference.
Factor starts at 1.0 (levels differ from the zip by a constant per stock; returns and the
price-relative indicators do not). Checked by rebuilding our 100 stocks for 2020-23 (build_wide.py
validate.txt): 96 identical to the zip; the 4 with a capital reduction / split differ by that one
day's move. Institutional nets from T86 / TPEx; foreign holding % carried forward when missing; the
zip's indicators (exchanges.indicators).

    from src.data_sources.wide import parse_days, write_stock_files
"""
import os

import numpy as np
import pandas as pd

from src.core import paths
from src.data_sources import exchanges as ex

WIDE = paths.DATA / "wide"
HEADER_FROM = paths.LIVE / "market" / "2330.csv"


def _safe(fn, src, d):
    try:
        return fn(src, d)
    except (AssertionError, KeyError, IndexError, StopIteration, ValueError):
        return "layout"


def _tpex_quotes_any(src, d):
    """exchanges.tpex_quotes, also accepting the older 17-column layout (until ~2020/21: no
    bid / ask sizes); columns 0-10 (prices, volume, value, trades) are the same in both."""
    p = src.get("tpex", f"https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={ex._tpex_date(d)}&type=EW&response=json",
                f"tpex/quotes/{ex._ymd(d)}.json", ok=lambda p: ex._tpex_ok(p) and p.get("date") == ex._ymd(d))
    if not p:
        return None
    t = p["tables"][0]
    assert len(t["fields"]) in (17, 19) and t["fields"][2] == "收盤", t["fields"]
    rows = [dict(sid=r[0].strip(), close=ex._num(r[2]), change=ex._num(r[3]), open=ex._num(r[4]), high=ex._num(r[5]),
                 low=ex._num(r[6]), volume=ex._num(r[8]), turnover=ex._num(r[9]), n_trades=ex._num(r[10])) for r in t["data"]]
    return pd.DataFrame(rows).drop_duplicates("sid").set_index("sid")


def parse_days(days, sids=None):
    """-> {field: DataFrame days x stocks} for quotes, nets and holding, from the cache only.
    sids=None keeps every stock with a 4-digit code (common stocks; ETFs start with 0)."""
    src = ex.Source(offline=True, verbose=False)
    rows, bad = {}, {}
    for d in days:
        parts = {}
        for name, (tw, tp) in {"q": (ex.twse_quotes, _tpex_quotes_any), "f": (ex.twse_flows, ex.tpex_flows),
                               "h": (ex.twse_holding, ex.tpex_holding)}.items():
            a, b = _safe(tw, src, d), _safe(tp, src, d)
            for host, x in (("twse", a), ("tpex", b)):
                if isinstance(x, str) or x is None:
                    bad.setdefault((host, name), []).append(d)
            a = a if isinstance(a, (pd.DataFrame, pd.Series)) else None
            b = b if isinstance(b, (pd.DataFrame, pd.Series)) else None
            if name == "h":
                a = a.to_frame("foreign_hold") if a is not None else None
                b = b.to_frame("foreign_hold") if b is not None else None
            got = [x for x in (a, b) if x is not None]
            if got:
                t = pd.concat(got)
                parts[name] = t[~t.index.duplicated()]
        if "q" not in parts:
            continue
        day = parts["q"]
        for k in ("f", "h"):
            if k in parts:
                day = day.join(parts[k], how="left")
        keep = day.index.str.fullmatch(r"[1-9]\d{3}") if sids is None else day.index.isin(sids)
        rows[d] = day[keep]
    cols = ["open", "high", "low", "close", "change", "volume", "n_trades", "turnover",
            "foreign_net", "trust_net", "dealer_self_net", "dealer_hedge_net", "foreign_hold"]
    out = {c: pd.DataFrame({d: r[c] if c in r else pd.Series(dtype=float) for d, r in rows.items()}).T.sort_index()
           for c in cols}
    return out, {k: len(v) for k, v in bad.items()}


def write_stock_files(raw, sids, exr, out_dir=None):
    """Zip-format files for `sids` from parse_days() output and ex-rights {(date, sid): ratio}."""
    out_dir = out_dir or WIDE
    os.makedirs(os.path.join(out_dir, "market"), exist_ok=True)
    cols = open(HEADER_FROM, encoding="utf-8").readline().rstrip("\n").split(",")
    days = raw["close"].index
    by_stock = {}
    for (d, s), ratio in exr.items():
        by_stock.setdefault(s, []).append((pd.Timestamp(d), ratio))
    written = []
    for s in sids:
        if s not in raw["close"].columns:
            continue
        factor, hold, rows = 1.0, np.nan, []
        prev_raw, prev_day = np.nan, None
        events = sorted(by_stock.get(s, []))
        for d in days:
            c, v = raw["close"].at[d, s], raw["volume"].at[d, s]
            if np.isfinite(c) and np.isfinite(v) and v > 0:
                # Adjustment, as in the zip: factor x (previous raw close / today's reference price).
                # The reference price (close - change) also catches capital reductions and splits,
                # which the ex-rights list does not have; the list is the fallback when no change is
                # published, and its entries dated on market holidays (e.g. the 2023-08-03 typhoon
                # closure) apply on the next trading day.
                chg = raw["change"].at[d, s] if s in raw["change"].columns else np.nan
                if np.isfinite(chg) and np.isfinite(prev_raw):
                    ref = c - chg
                    if ref > 0 and abs(ref - prev_raw) > 0.011:
                        factor *= prev_raw / ref
                else:
                    applied = False
                    for ed, ratio in events:
                        if (prev_day is None or ed > prev_day) and ed <= d:
                            factor *= ratio
                            applied = True
                    # First day after a capital reduction / par-value split: no change is published and
                    # the event is not in the ex-rights list. A move beyond the +-10% daily limit is
                    # impossible without one, so take today's close as the reference price (error: at
                    # most that one day's move, instead of the whole jump, e.g. 4x for a split).
                    if not applied and np.isfinite(prev_raw) and abs(c / prev_raw - 1) > 0.10:
                        factor *= prev_raw / c
                prev_raw, prev_day = c, d
            h = raw["foreign_hold"].at[d, s] if s in raw["foreign_hold"].columns else np.nan
            hold = h if np.isfinite(h) else hold
            if not np.isfinite(c) or not np.isfinite(v) or v == 0:
                continue                       # suspended / no trade: no row, as in the zip
            g = lambda k: raw[k].at[d, s] if s in raw[k].columns else np.nan
            rows.append({cols[0]: d, cols[1]: c * factor, cols[2]: g("open") * factor,
                         cols[3]: g("high") * factor, cols[4]: g("low") * factor,
                         cols[5]: g("n_trades"), cols[6]: g("turnover"), cols[7]: v, cols[8]: hold,
                         cols[9]: np.nan_to_num(g("foreign_net")), cols[10]: np.nan_to_num(g("trust_net")),
                         cols[11]: np.nan_to_num(g("dealer_self_net")), cols[12]: np.nan_to_num(g("dealer_hedge_net"))})
        if len(rows) < 60:
            continue
        t = pd.DataFrame(rows, columns=cols[:13])
        ind = ex.indicators(t[cols[1]], t[cols[3]], t[cols[4]])
        t = pd.concat([t, ind], axis=1)
        t["y"] = (t[cols[1]] > t[cols[2]]).astype(int)
        t = t.reindex(columns=cols)
        t[cols[0]] = pd.to_datetime(t[cols[0]]).dt.strftime("%Y-%m-%d")
        t.to_csv(os.path.join(out_dir, "market", f"{s}.csv"), index=False, encoding="utf-8")
        written.append(s)
    return written
