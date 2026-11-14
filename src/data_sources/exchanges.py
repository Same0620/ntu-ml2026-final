"""Exchange data source: extend the dataset with new trading days from public sources.

Rebuilds data/live/ = data/original/ (the zip) + every later trading day, in the
zip's exact schema, so the rest of the pipeline reads it unchanged.

Sources (all public, no login). Each was checked against the zip and matches exactly:
  TWSE  MI_INDEX  daily quotes: open/high/low/close, shares, trades, value
  TWSE  T86       institutional net buy/sell (foreign, investment trust, dealers)
  TWSE  MI_QFIIS  foreign + mainland holding ratio
  TWSE  TWT49U    ex-rights/ex-dividend reference prices (for price adjustment)
  TPEx  the same four tables for the OTC-listed stocks (8069, 3293, ...)
  TAIFEX          TX futures, foreign net open interest (TX_OI)
  Yahoo Finance   ^VIX ^IXIC ^GSPC ^TWII ^KS11 daily closes

Adjusted prices: the zip's adj prices = raw price x a per-stock factor that only
changes on ex-dates, where factor_t = factor_{t-1} x pre-ex close / opening
reference price. So new days continue the chain from the zip's last day.
Indicators (verified against the zip): SMA 30, RSI 14 (Wilder), MACD histogram
(12, 26, 9), ATR 14 (Wilder), Bollinger(5, 2, population std), on adjusted prices.
They match the zip's August values for all stocks except Bollinger for 6223, 8046
and 6274 (the zip's values there don't follow from any setting we tried); zip
rows are never modified, new rows use the formulas above.

A day is appended only when every source has published it (run after ~17:00
Taiwan time for that day's data, or any time before the next 09:00 session).
Raw responses are cached in data/raw/ so reruns are fast and reproducible.

Run it with scripts/update_data.py (see scripts/README.md).
"""
import datetime as dt
import json
import os
import re
import shutil
import time

import numpy as np
import pandas as pd
import requests

from src.core import paths

BASE = str(paths.ORIGINAL)   # the zip, never modified
LIVE = str(paths.LIVE)       # what extend() writes
RAW = str(paths.RAW)         # cached raw responses
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
PAUSE = {"twse": 3.0, "tpex": 2.0, "taifex": 1.5, "yahoo": 0.5}  # be polite; TWSE bans fast clients
YAHOO = ["^VIX", "^IXIC", "^GSPC", "^TWII", "^KS11"]
US = ["^VIX", "^IXIC", "^GSPC"]
TZ_TW = dt.timezone(dt.timedelta(hours=8))


# ------------------------------------------------------------------ http + cache
class Source:
    def __init__(self, offline=False, verbose=True):
        self.offline, self.verbose, self.last = offline, verbose, {}
        self.s = requests.Session()
        self.s.headers.update(UA)

    def get(self, host, url, cache, method="GET", data=None, ok=None, cacheable=True, fmt="json", raw=False):
        """Fetch url, using data/raw/<cache> when present. `ok(payload)` says
        whether the payload has data; empty payloads are never cached (and are
        returned only if raw=True). Network errors and non-JSON replies (e.g. a ban
        page) are retried 3 times, then raise RuntimeError."""
        path = os.path.join(RAW, cache)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f) if fmt == "json" else f.read()
        if self.offline:
            return None
        wait = PAUSE[host] - (time.time() - self.last.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            try:
                r = self.s.request(method, url, data=data, timeout=30)
                self.last[host] = time.time()
                r.raise_for_status()
                if fmt == "json":
                    payload = r.json()
                else:
                    payload = r.content.decode("big5", errors="replace") if host == "taifex" else r.text
                break
            except (requests.RequestException, ValueError) as e:
                if attempt == 2:
                    raise RuntimeError(f"{host} request failed: {url}: {e}") from e
                time.sleep(5 * (attempt + 1))
        if ok is None or ok(payload):
            if cacheable:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False) if fmt == "json" else f.write(payload)
            if self.verbose:
                print(f"  fetched {cache}")
            return payload
        return payload if raw else None


def _num(x):
    x = str(x).replace(",", "").replace("%", "").strip()
    try:
        return float(x)
    except ValueError:
        return np.nan


def _roc(s):
    """'115/08/03' or '115年08月03日' -> Timestamp('2026-08-03')."""
    y, m, d = map(int, re.findall(r"\d+", s)[:3])
    return pd.Timestamp(y + 1911, m, d)


def _ymd(d):
    return d.strftime("%Y%m%d")


def _tpex_date(d):
    return d.strftime("%Y/%m/%d")


def _roc_slash(d):
    return f"{d.year - 1911}/{d.month:02d}/{d.day:02d}"


def _twse_ok(p):
    return isinstance(p, dict) and p.get("stat") == "OK"


def _twse_day_ok(d):
    return lambda p: _twse_ok(p) and p.get("date") == _ymd(d)


def _tpex_ok(p):
    return isinstance(p, dict) and bool(p.get("tables")) and bool(p["tables"][0].get("data"))


# ------------------------------------------------------------- per-source parsers
def trading_days(src, start, end):
    """Taiwan trading days in [start, end], from TWSE's monthly market summary.
    Raises if a month's calendar can't be obtained (it used to be skipped silently,
    which made the update stop at the previous month). Offline, the calendar of an
    uncached month is taken from the cached daily quote files."""
    days = []
    for m in pd.period_range(start, end, freq="M"):
        done = m.end_time.date() < dt.date.today()
        p = src.get("twse", f"https://www.twse.com.tw/exchangeReport/FMTQIK?response=json&date={m.start_time:%Y%m%d}",
                    f"twse/FMTQIK/{m.start_time:%Y%m}.json", ok=_twse_ok, cacheable=done, raw=True)
        if _twse_ok(p):
            days += [_roc(r[0]) for r in p["data"]]
        elif src.offline and p is None:
            cached = os.path.join(RAW, "twse", "MI_INDEX")
            days += [pd.Timestamp(f[:8]) for f in (os.listdir(cached) if os.path.isdir(cached) else [])
                     if f.startswith(f"{m.start_time:%Y%m}")]
        elif isinstance(p, dict) and "沒有符合條件" in str(p.get("stat")) and not done:
            pass   # current month with no trading day published yet
        else:
            stat = p.get("stat") if isinstance(p, dict) else p
            raise RuntimeError(f"TWSE trading calendar for {m} unavailable ({stat}); try again in a minute")
    return sorted(d for d in set(days) if start <= d <= end)


def twse_quotes(src, d):
    p = src.get("twse", f"https://www.twse.com.tw/exchangeReport/MI_INDEX?response=json&date={_ymd(d)}&type=ALLBUT0999",
                f"twse/MI_INDEX/{_ymd(d)}.json", ok=_twse_day_ok(d))
    if not p:
        return None
    t = next(t for t in p["tables"] if t.get("fields") and t["fields"][0] == "證券代號")
    assert len(t["fields"]) == 16, t["fields"]
    rows = []
    for r in t["data"]:
        sign = re.sub("<[^>]+>", "", r[9]).strip()
        chg = _num(r[10])
        rows.append(dict(sid=r[0].strip(), volume=_num(r[2]), n_trades=_num(r[3]), turnover=_num(r[4]),
                         open=_num(r[5]), high=_num(r[6]), low=_num(r[7]), close=_num(r[8]),
                         change=np.nan if sign == "X" else (-chg if sign == "-" else chg)))
    return pd.DataFrame(rows).set_index("sid")


def twse_flows(src, d):
    p = src.get("twse", f"https://www.twse.com.tw/fund/T86?response=json&date={_ymd(d)}&selectType=ALLBUT0999",
                f"twse/T86/{_ymd(d)}.json", ok=_twse_day_ok(d))
    if not p:
        return None
    f = p["fields"]
    assert len(f) == 19 and "外陸資買賣超股數" in f[4] and "投信買賣超" in f[10], f
    return pd.DataFrame({"sid": [r[0].strip() for r in p["data"]],
                         "foreign_net": [_num(r[4]) for r in p["data"]],
                         "trust_net": [_num(r[10]) for r in p["data"]],
                         "dealer_self_net": [_num(r[14]) for r in p["data"]],
                         "dealer_hedge_net": [_num(r[17]) for r in p["data"]]}).set_index("sid")


def twse_holding(src, d):
    p = src.get("twse", f"https://www.twse.com.tw/fund/MI_QFIIS?response=json&date={_ymd(d)}&selectType=ALLBUT0999",
                f"twse/MI_QFIIS/{_ymd(d)}.json", ok=_twse_day_ok(d))
    if not p:
        return None
    assert "全體外資及陸資持股比率" in p["fields"][7], p["fields"]
    return pd.Series({r[0].strip(): _num(r[7]) for r in p["data"]}, name="foreign_hold")


def tpex_quotes(src, d):
    p = src.get("tpex", f"https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={_tpex_date(d)}&type=EW&response=json",
                f"tpex/quotes/{_ymd(d)}.json", ok=lambda p: _tpex_ok(p) and p.get("date") == _ymd(d))
    if not p:
        return None
    t = p["tables"][0]
    assert len(t["fields"]) == 19 and t["fields"][2] == "收盤", t["fields"]
    rows = [dict(sid=r[0].strip(), close=_num(r[2]), change=_num(r[3]), open=_num(r[4]), high=_num(r[5]),
                 low=_num(r[6]), volume=_num(r[8]), turnover=_num(r[9]), n_trades=_num(r[10])) for r in t["data"]]
    return pd.DataFrame(rows).drop_duplicates("sid").set_index("sid")


def tpex_flows(src, d):
    p = src.get("tpex", f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={_tpex_date(d)}&response=json",
                f"tpex/flows/{_ymd(d)}.json", ok=lambda p: _tpex_ok(p) and _roc(p["tables"][0]["date"]) == d)
    if not p:
        return None
    t = p["tables"][0]
    assert len(t["fields"]) == 24, t["fields"]  # [4] foreign ex-dealer, [13] trust, [16] dealer self, [19] dealer hedge
    return pd.DataFrame({"sid": [r[0].strip() for r in t["data"]],
                         "foreign_net": [_num(r[4]) for r in t["data"]],
                         "trust_net": [_num(r[13]) for r in t["data"]],
                         "dealer_self_net": [_num(r[16]) for r in t["data"]],
                         "dealer_hedge_net": [_num(r[19]) for r in t["data"]]}).drop_duplicates("sid").set_index("sid")


def tpex_holding(src, d):
    p = src.get("tpex", f"https://www.tpex.org.tw/web/stock/3insti/qfii/qfii_result.php?l=zh-tw&d={_roc_slash(d)}",
                f"tpex/qfii/{_ymd(d)}.json", ok=lambda p: _tpex_ok(p) and _roc(p["tables"][0]["date"]) == d)
    if not p:
        return None
    t = p["tables"][0]
    assert "E=C/A" in t["fields"][7], t["fields"]
    return pd.Series({r[1].strip(): _num(r[7]) for r in t["data"]}, name="foreign_hold")


def ex_rights(src, start, end):
    """(date, sid) -> pre-ex close / opening reference price (the ex reference price
    rounded to a valid tick), for both exchanges. This is the ratio the zip uses:
    it matched all 12 Aug-2026 ex-dates exactly, the unrounded reference did not."""
    out = []
    for m in pd.period_range(start, end, freq="M"):
        a, b = max(m.start_time, start), min(m.end_time.normalize(), end)
        done = b.date() < dt.date.today()
        p = src.get("twse", f"https://www.twse.com.tw/rwd/zh/exRight/TWT49U?startDate={_ymd(a)}&endDate={_ymd(b)}&response=json",
                    f"twse/TWT49U/{_ymd(a)}_{_ymd(b)}.json", ok=lambda p: isinstance(p, dict) and "stat" in p,
                    cacheable=done)
        if p and p.get("data"):
            assert p["fields"][9] == "開盤競價基準", p["fields"]
            out += [(_roc(r[0]), r[1].strip(), _num(r[3]), _num(r[9])) for r in p["data"]]
        p = src.get("tpex", f"https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ?startDate={_tpex_date(a)}&endDate={_tpex_date(b)}&response=json",
                    f"tpex/exDailyQ/{_ymd(a)}_{_ymd(b)}.json", ok=lambda p: isinstance(p, dict) and "tables" in p,
                    cacheable=done)
        if p and p["tables"] and p["tables"][0].get("data"):
            t = p["tables"][0]
            assert t["fields"][11] == "開始交易基準價", t["fields"]
            out += [(_roc(r[0]), r[1].strip(), _num(r[3]), _num(r[11])) for r in t["data"]]
    ex = pd.DataFrame(out, columns=["date", "sid", "pre_close", "ref"]).dropna()
    ex = ex[(ex["ref"] > 0) & (ex["pre_close"] > 0)].drop_duplicates(["date", "sid"])
    return {(d, s): pc / rf for d, s, pc, rf in ex.itertuples(index=False)}


def taifex_oi(src, start, end):
    """Foreign + mainland net open interest (contracts) in TAIEX futures (TX)."""
    vals = {}
    for m in pd.period_range(start, end, freq="M"):
        a, b = max(m.start_time, start), min(m.end_time.normalize(), end)
        done = b.date() < dt.date.today()
        body = {"queryStartDate": f"{a:%Y/%m/%d}", "queryEndDate": f"{b:%Y/%m/%d}", "commodityId": "TXF"}
        txt = src.get("taifex", "https://www.taifex.com.tw/cht/3/futContractsDateDown", f"taifex/TXF/{_ymd(a)}_{_ymd(b)}.csv",
                      method="POST", data=body, fmt="text", cacheable=done,
                      ok=lambda t: t.startswith("日期"))
        if not txt:
            continue
        for line in txt.splitlines()[1:]:
            c = line.split(",")
            if len(c) >= 14 and c[2].strip() == "外資及陸資":
                vals[pd.Timestamp(c[0])] = _num(c[13])
    return pd.Series(vals, name="TX_OI", dtype=float)


def yahoo_close(src, ticker, start, end):
    """Daily closes by exchange-local date. Drops a bar whose session is still open."""
    p1 = int(pd.Timestamp(start - pd.Timedelta(days=7), tz="UTC").timestamp())
    p2 = int(pd.Timestamp(end + pd.Timedelta(days=2), tz="UTC").timestamp())
    p = src.get("yahoo", f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(ticker)}?period1={p1}&period2={p2}&interval=1d",
                f"yahoo/{ticker.strip('^')}_{_ymd(start)}_{_ymd(end)}.json", cacheable=False)
    if p is None:
        return pd.Series(dtype=float, name=ticker)
    res = p["chart"]["result"][0]
    off = res["meta"]["gmtoffset"]
    reg = res["meta"].get("currentTradingPeriod", {}).get("regular", {})
    reg_start, reg_end = reg.get("start", 0), reg.get("end", 0)
    ts, close = res.get("timestamp", []), res["indicators"]["quote"][0]["close"]
    s = {}
    for t, c in zip(ts, close):
        if c is None:
            continue
        if reg_start <= t and time.time() <= reg_end:   # today's session has not closed yet
            continue
        s[pd.Timestamp(dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date())] = c
    return pd.Series(s, name=ticker, dtype=float)


# ------------------------------------------------------------------ indicators
def indicators(c, h, l):
    """Recomputes the zip's RSI/SMA/MACD/ATR/BBANDS columns (verified to match)."""
    d = c.diff()
    au = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    ad = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    mid, sd = c.rolling(5).mean(), c.rolling(5).std(ddof=0)
    return pd.DataFrame({"RSI": 100 - 100 / (1 + au / ad), "SMA": c.rolling(30).mean(),
                         "MACD": macd - macd.ewm(span=9, adjust=False).mean(),
                         "ATR": tr.ewm(alpha=1 / 14, adjust=False).mean(),
                         "BBANDS_upper": mid + 2 * sd, "BBANDS_mid": mid, "BBANDS_lower": mid - 2 * sd})


# --------------------------------------------------------------------- builder
def raw_close(src, panel, d, s):
    """Unadjusted close of stock s on day d (fetches that day if needed)."""
    if d in panel and not np.isnan(panel[d].loc[s, "close"]):
        return panel[d].loc[s, "close"]
    for q in (twse_quotes(src, d), tpex_quotes(src, d)):
        if q is not None and s in q.index and not np.isnan(q.loc[s, "close"]):
            return q.loc[s, "close"]
    return np.nan


def fetch_days(src, days, sids):
    """Raw panel for each day; stops at the first day some source hasn't published."""
    otc = None
    panel = {}
    for d in days:
        tq, tf, th = twse_quotes(src, d), twse_flows(src, d), twse_holding(src, d)
        oq, of, oh = tpex_quotes(src, d), tpex_flows(src, d), tpex_holding(src, d)
        missing = [n for n, x in [("TWSE quotes", tq), ("TWSE flows", tf),
                                  ("TPEx quotes", oq), ("TPEx flows", of)] if x is None]
        if missing:
            print(f"  {d.date()}: not yet published ({', '.join(missing)}); stopping at the previous day")
            break
        # Holdings change slowly and are sometimes posted late: carry the last value
        # forward for now; the next run (raw cache) fills in the real number.
        late = [n for n, x in [("TWSE holdings", th), ("TPEx holdings", oh)] if x is None]
        if late:
            print(f"  {d.date()}: {', '.join(late)} not yet published; carrying the previous value forward")
        th = th if th is not None else pd.Series(dtype=float, name="foreign_hold")
        oh = oh if oh is not None else pd.Series(dtype=float, name="foreign_hold")
        q = pd.concat([tq, oq[~oq.index.isin(tq.index)]])
        fl = pd.concat([tf, of[~of.index.isin(tf.index)]])
        ho = pd.concat([th, oh[~oh.index.isin(th.index)]]).rename("foreign_hold")
        if otc is None:
            otc = [s for s in sids if s not in tq.index]
        panel[d] = q.reindex(sids).join(fl.reindex(sids)).join(ho.reindex(sids))
    return panel, otc or []


def extend(base_dir, out_dir, src, end, base_end=None):
    """Write out_dir = base_dir rows (up to base_end) + public data after it."""
    info = json.load(open(os.path.join(base_dir, "info.json"), encoding="utf-8"))
    sids = info["Top100@Y"]
    stocks = {}
    for s in sids:
        path = os.path.join(base_dir, "market", f"{s}.csv")
        header = open(path, encoding="utf-8").readline().rstrip("\n").split(",")
        z = pd.read_csv(path, encoding="utf-8")
        z["date"] = pd.to_datetime(z["date"])
        if base_end is not None:
            z = z[z["date"] <= base_end]
        stocks[s] = z
    last = max(z["date"].max() for z in stocks.values())
    days = trading_days(src, last, end)
    print(f"base ends {last.date()}; trading days to fetch through {end.date()}: {len(days) - 1}")
    panel, otc = fetch_days(src, days, sids)
    new_days = [d for d in panel if d > last]
    ex = ex_rights(src, last + pd.Timedelta(days=1), end) if new_days else {}

    warnings, outputs = [], {}
    for s in sids:
        z = stocks[s]
        cols = list(z.columns)
        lz = z.iloc[-1]
        rows = []
        prev_raw = raw_close(src, panel, lz["date"], s) if new_days else np.nan
        if new_days and np.isnan(prev_raw):
            raise RuntimeError(f"{s}: no raw close on its last base date {lz['date'].date()}")
        factor = lz[cols[1]] / prev_raw if new_days else np.nan
        hold = lz[cols[8]]
        for d in new_days:
            r = panel[d].loc[s]
            is_ex = (d, s) in ex
            if is_ex:                     # applies even if the stock didn't trade that day
                factor *= ex[(d, s)]
            if np.isnan(r["close"]) or r["volume"] == 0:
                continue  # suspended / no trade: the zip has no row either
            if not is_ex and np.isnan(r["change"]) and s not in otc:
                warnings.append(f"{s} {d.date()}: TWSE marks an ex-rights day but no reference price was found")
            elif not is_ex and not np.isnan(r["change"]) and abs((r["close"] - r["change"]) - prev_raw) > 0.011:
                warnings.append(f"{s} {d.date()}: reference price {r['close'] - r['change']} != previous close "
                                f"{prev_raw} and no ex-dividend record (capital change?)")
            hold = r["foreign_hold"] if not np.isnan(r["foreign_hold"]) else hold
            rows.append({cols[0]: d, cols[1]: r["close"] * factor, cols[2]: r["open"] * factor,
                         cols[3]: r["high"] * factor, cols[4]: r["low"] * factor,
                         cols[5]: r["n_trades"], cols[6]: r["turnover"], cols[7]: r["volume"], cols[8]: hold,
                         cols[9]: np.nan_to_num(r["foreign_net"]), cols[10]: np.nan_to_num(r["trust_net"]),
                         cols[11]: np.nan_to_num(r["dealer_self_net"]), cols[12]: np.nan_to_num(r["dealer_hedge_net"])})
            prev_raw = r["close"]
        out = pd.concat([z, pd.DataFrame(rows, columns=cols)], ignore_index=True) if rows else z.copy()
        if rows:  # zip rows are kept as-is; indicators are computed for new rows only
            ind = indicators(out[cols[1]], out[cols[3]], out[cols[4]])
            new = out.index >= len(z)
            for k in ind.columns:
                out.loc[new, k] = ind.loc[new, k]
            out.loc[new, "y"] = (out.loc[new, cols[1]] > out.loc[new, cols[2]]).astype(int)
        out["y"] = out["y"].astype(int)
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        outputs[s] = out

    # Never shrink: a failed or partial update must not roll data/live back in time.
    new_end = max(o["date"].max() for o in outputs.values())
    old_files = [os.path.join(out_dir, "market", f"{s}.csv") for s in sids]
    if base_end is None and all(os.path.exists(f) for f in old_files):
        old_end = max(pd.read_csv(f, usecols=[0]).iloc[-1, 0] for f in old_files)
        if new_end < old_end:
            raise RuntimeError(f"refusing to shrink {out_dir}: it ends {old_end}, this update ends {new_end}")
    os.makedirs(os.path.join(out_dir, "market"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "global"), exist_ok=True)
    shutil.copy(os.path.join(base_dir, "info.json"), os.path.join(out_dir, "info.json"))
    for s, out in outputs.items():
        out.to_csv(os.path.join(out_dir, "market", f"{s}.csv"), index=False, encoding="utf-8")

    try:
        gend = _extend_global(base_dir, out_dir, src, end, base_end, new_days)
    except Exception as e:   # stock files are already up to date; keep the previous global files
        warnings.append(f"global / US files not updated ({e}); the previous versions are kept")
        gend = "unchanged"
    for w in warnings:
        print("  WARNING", w)
    print(f"wrote {out_dir}: stocks through {max(new_days).date() if new_days else last.date()}, "
          f"global through {gend}; OTC stocks: {otc}")
    return new_days


def _no_shrink(path, col, new_last, base_end):
    if base_end is None and os.path.exists(path):
        old_last = pd.read_csv(path, usecols=[col])[col].max()
        if new_last < old_last:
            raise RuntimeError(f"refusing to shrink {os.path.basename(path)} from {old_last} to {new_last}")


def _extend_global(base_dir, out_dir, src, end, base_end, new_days):
    # Extra file (not in the zip): US closes on their own US trading dates, for features
    # that need the most recent US session (it closes ~05:00 Taiwan time, before 09:00).
    # Written first: it needs only Yahoo, so a TAIFEX outage below cannot hold it back.
    us = pd.concat([yahoo_close(src, t, pd.Timestamp("2019-11-01"), end) for t in US], axis=1).dropna()
    us.index.name = "us_date"
    _no_shrink(os.path.join(out_dir, "global", "us_daily.csv"), "us_date", us.index.max().strftime("%Y-%m-%d"), base_end)
    us.reset_index().assign(us_date=lambda x: x["us_date"].dt.strftime("%Y-%m-%d")).to_csv(
        os.path.join(out_dir, "global", "us_daily.csv"), index=False)

    # Global series: inner join on dates where every series has a value (as in the zip).
    g = pd.read_csv(os.path.join(base_dir, "global", "global_data.csv"), parse_dates=["date"])
    if base_end is not None:
        g = g[g["date"] <= base_end]
    # The zip stores each US close (^VIX ^IXIC ^GSPC) on the *next* row of that joined
    # table (checked against Yahoo: 100% match after a one-row shift); Asian
    # indices and TX_OI are same-day. New rows follow the same convention.
    glast = g["date"].max()
    if new_days:
        start = glast - pd.Timedelta(days=14)
        yah = pd.concat([yahoo_close(src, t, start, end) for t in YAHOO], axis=1, join="inner").dropna()
        oi = taifex_oi(src, start, end)
        raw = yah.join(oi, how="left")
        # TAIFEX sometimes serves a maintenance page (seen on a weekend night), and the current
        # month is re-downloaded on every run. Keep the values an earlier run already wrote, and if
        # only the latest days are still missing, carry the last value forward instead of stopping
        # every global row; the next good fetch replaces them with the real values.
        prev = os.path.join(out_dir, "global", "global_data.csv")
        if base_end is None and os.path.exists(prev):
            pv = pd.read_csv(prev, parse_dates=["date"]).set_index("date")["TX_OI"]
            raw["TX_OI"] = raw["TX_OI"].fillna(pv.reindex(raw.index))
        known = raw["TX_OI"].dropna()
        tail = raw.index > known.index.max() if len(known) else np.zeros(len(raw), bool)
        if tail.any():
            print(f"  WARNING TAIFEX open interest missing after {known.index.max().date()}; carrying it forward for "
                  f"{[d.date().isoformat() for d in raw.index[tail]]} (rerun later for the real values)")
            raw.loc[tail, "TX_OI"] = known.loc[known.index.max()]
        raw = raw.dropna()
        raw = raw[raw.index <= max(new_days)]
        raw[US] = raw[US].shift(1)
        zl = g.set_index("date").loc[glast, US].astype(float)
        if glast not in raw.index:
            raise RuntimeError(f"no joined global row for {glast.date()} to continue from")
        if not np.allclose(raw.loc[glast, US].astype(float), zl, rtol=1e-4):
            print(f"  WARNING US closes for {glast.date()} differ from the base file (Yahoo revision?); continuing")
        new = raw[raw.index > glast]
        new.index.name = "date"
        g = pd.concat([g, new.reset_index()[g.columns]], ignore_index=True)
    g["date"] = g["date"].dt.strftime("%Y-%m-%d")
    _no_shrink(os.path.join(out_dir, "global", "global_data.csv"), "date", g["date"].iloc[-1], base_end)
    g.to_csv(os.path.join(out_dir, "global", "global_data.csv"), index=False)
    return g["date"].iloc[-1]


# ------------------------------------------------------------------ validation
def validate(src):
    """Rebuild Aug 2026 from public data starting from the zip's 2026-07-31 rows,
    then compare every column with the zip's own August rows."""
    out = str(paths.DATA / "_validate")
    extend(BASE, out, src, end=pd.Timestamp("2026-08-31"), base_end=pd.Timestamp("2026-07-31"))
    info = json.load(open(os.path.join(BASE, "info.json"), encoding="utf-8"))
    worst = {}
    for s in info["Top100@Y"]:
        a = pd.read_csv(os.path.join(BASE, "market", f"{s}.csv"))
        b = pd.read_csv(os.path.join(out, "market", f"{s}.csv"))
        a, b = a[a["date"] >= "2026-08-01"].set_index("date"), b[b["date"] >= "2026-08-01"].set_index("date")
        if list(a.index) != list(b.index):
            worst.setdefault("row dates", []).append(s)
            continue
        for i, c in enumerate(a.columns):
            rel = ((a[c] - b[c]).abs() / a[c].abs().clip(lower=1e-9)).max() if i in (0, 1, 2, 3) else (a[c] - b[c]).abs().max()
            key = ["adj_close", "adj_open", "adj_high", "adj_low"][i] + " (max rel err)" if i < 4 else c
            if key not in worst or rel > worst[key][0]:
                worst[key] = (rel, s)
    ga = pd.read_csv(os.path.join(BASE, "global", "global_data.csv"))
    gb = pd.read_csv(os.path.join(out, "global", "global_data.csv"))
    ga, gb = ga[ga["date"] >= "2026-08-01"].set_index("date"), gb[gb["date"] >= "2026-08-01"].set_index("date")
    print("\nAugust 2026 rebuilt from public data vs. zip (max abs difference unless noted):")
    for k, v in worst.items():
        print(f"  {k[:60]:62s} {v if isinstance(v, list) else f'{v[0]:.3g}  (stock {v[1]})'}")
    print(f"  global dates identical: {list(ga.index) == list(gb.index)}")
    if list(ga.index) == list(gb.index):
        for c in ga.columns:
            print(f"  global {c:6s} max rel err {((ga[c] - gb[c]).abs() / ga[c].abs()).max():.2e}")
    shutil.rmtree(out)

