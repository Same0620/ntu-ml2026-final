"""Extra exchange datasets, history from 2020: day trading, margin, securities lending,
valuation, and the full institutional and quote tables (we used only part of them).

Raw responses are cached in data/raw/ exactly like exchanges.py (one JSON per dataset per
day), so a backfill can stop and resume, and parsing works offline.

| key            | host | endpoint                                   | per stock                                         |
|----------------|------|--------------------------------------------|---------------------------------------------------|
| daytrade       | TWSE | exchangeReport/TWTB4U                      | day-trade shares, buy value, sell value, flag     |
|                | TPEx | www/zh-tw/intraday/stat?type=Daily         |                                                   |
| margin         | TWSE | exchangeReport/MI_MARGN                    | margin buy/sell/repay/balance/limit, short sale   |
|                | TPEx | www/zh-tw/margin/balance                   | buy/sell/repay/balance/limit, offset              |
| sbl            | TWSE | exchangeReport/TWT93U                      | short-sale and securities-lending sale balances   |
|                | TPEx | www/zh-tw/margin/sbl                       |                                                   |
| value          | TWSE | exchangeReport/BWIBBU_d                    | dividend yield, P/E, P/B                          |
|                | TPEx | www/zh-tw/afterTrading/peQryDate           |                                                   |
| flows          | TWSE | fund/T86 (exchanges.twse_flows)            | gross buy and sell per institution type           |
|                | TPEx | www/zh-tw/insti/dailyTrade                 |                                                   |
| quotes         | TWSE | exchangeReport/MI_INDEX (twse_quotes)      | last bid/ask price and size at the close, P/E     |
|                | TPEx | www/zh-tw/afterTrading/dailyQuotes         |                                                   |
"""
import json
import os

import pandas as pd

from src.core import paths
from src.data_sources import exchanges as ex
from src.data_sources.exchanges import _num, _tpex_date, _twse_ok, _ymd

TW = "https://www.twse.com.tw/exchangeReport"
TP = "https://www.tpex.org.tw/www/zh-tw"


def _twse(name, url):
    def fetch(src, d):
        return src.get("twse", url.format(ymd=_ymd(d)), f"twse/{name}/{_ymd(d)}.json",
                       ok=lambda p: _twse_ok(p) and p.get("date") == _ymd(d))
    return fetch


def _tpex(name, url):
    def ok(p, d):
        return (isinstance(p, dict) and str(p.get("stat", "")).lower() == "ok" and p.get("date") == _ymd(d)
                and any(t.get("data") for t in p.get("tables", [])))

    def fetch(src, d):
        return src.get("tpex", url.format(day=_tpex_date(d)), f"tpex/{name}/{_ymd(d)}.json", ok=lambda p: ok(p, d))
    return fetch


FETCH = {
    "twse": {
        "daytrade": _twse("TWTB4U", TW + "/TWTB4U?response=json&date={ymd}&selectType=All"),
        "margin": _twse("MI_MARGN", TW + "/MI_MARGN?response=json&date={ymd}&selectType=ALL"),
        "sbl": _twse("TWT93U", TW + "/TWT93U?response=json&date={ymd}"),
        "flows": ex.twse_flows,       # same URL and cache as the daily update; full table kept
        "quotes": ex.twse_quotes,
        "value": _twse("BWIBBU_d", TW + "/BWIBBU_d?response=json&date={ymd}&selectType=ALL"),
        "holding": ex.twse_holding,   # foreign holding %, all stocks (for the wider universe)
    },
    "tpex": {
        "daytrade": _tpex("daytrade", TP + "/intraday/stat?type=Daily&date={day}&response=json"),
        "margin": _tpex("margin", TP + "/margin/balance?date={day}&response=json"),
        "sbl": _tpex("sbl", TP + "/margin/sbl?date={day}&response=json"),
        "flows": ex.tpex_flows,
        "quotes": ex.tpex_quotes,
        "value": _tpex("value", TP + "/afterTrading/peQryDate?date={day}&response=json"),
        "holding": ex.tpex_holding,
    },
}
ORDER = ["daytrade", "margin", "sbl", "flows", "quotes", "value", "holding", "exrights"]


def exrights_month(host, src, m):
    """One month of ex-rights / ex-dividend records (same URL and cache as exchanges.ex_rights)."""
    a, b = m.start_time, m.end_time.normalize()
    if host == "twse":
        return src.get("twse", f"https://www.twse.com.tw/rwd/zh/exRight/TWT49U?startDate={_ymd(a)}&endDate={_ymd(b)}&response=json",
                       f"twse/TWT49U/{_ymd(a)}_{_ymd(b)}.json", ok=lambda p: isinstance(p, dict) and "stat" in p)
    return src.get("tpex", f"https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ?startDate={_tpex_date(a)}&endDate={_tpex_date(b)}&response=json",
                   f"tpex/exDailyQ/{_ymd(a)}_{_ymd(b)}.json", ok=lambda p: isinstance(p, dict) and "tables" in p)


# ------------------------------------------------------------------ parsing the cached responses
LOT = 1000   # margin and quote sizes are in lots (張) of 1,000 shares; stored here in shares

# (host, dataset) -> cache folder, first header of the per-stock table, its column count,
# {our column: (position, scale)}; positions checked against the header text on 2020-01-02.
SPEC = {
    ("twse", "daytrade"): ("TWTB4U", "證券代號", 6, dict(dt_flag=(2, 0), dt_shares=(3, 1), dt_buy_value=(4, 1), dt_sell_value=(5, 1))),
    ("tpex", "daytrade"): ("daytrade", "證券代號", 6, dict(dt_flag=(2, 0), dt_shares=(3, 1), dt_buy_value=(4, 1), dt_sell_value=(5, 1))),
    ("twse", "margin"): ("MI_MARGN", "代號", 16, dict(
        mg_buy=(2, LOT), mg_sell=(3, LOT), mg_repay=(4, LOT), mg_bal=(6, LOT), mg_limit=(7, LOT),
        ss_cover=(8, LOT), ss_sell=(9, LOT), ss_repay=(10, LOT), ss_bal=(12, LOT), ss_limit=(13, LOT), mg_ss_offset=(14, LOT))),
    ("tpex", "margin"): ("margin", "代號", 20, dict(
        mg_buy=(3, LOT), mg_sell=(4, LOT), mg_repay=(5, LOT), mg_bal=(6, LOT), mg_limit=(9, LOT),
        ss_sell=(11, LOT), ss_cover=(12, LOT), ss_repay=(13, LOT), ss_bal=(14, LOT), ss_limit=(17, LOT), mg_ss_offset=(18, LOT))),
    ("twse", "sbl"): ("TWT93U", "代號", 15, dict(sbl_sell=(9, 1), sbl_return=(10, 1), sbl_adj=(11, 1), sbl_bal=(12, 1), sbl_limit=(13, 1))),
    ("tpex", "sbl"): ("sbl", "股票代號", 15, dict(sbl_sell=(9, 1), sbl_return=(10, 1), sbl_adj=(11, 1), sbl_bal=(12, 1), sbl_limit=(13, 1))),
    ("twse", "flows"): ("T86", "證券代號", 19, dict(
        foreign_buy=(2, 1), foreign_sell=(3, 1), fdealer_buy=(5, 1), fdealer_sell=(6, 1), fdealer_net=(7, 1),
        trust_buy=(8, 1), trust_sell=(9, 1), dself_buy=(12, 1), dself_sell=(13, 1), dhedge_buy=(15, 1), dhedge_sell=(16, 1))),
    ("tpex", "flows"): ("flows", "代號", 24, dict(
        foreign_buy=(2, 1), foreign_sell=(3, 1), fdealer_buy=(5, 1), fdealer_sell=(6, 1), fdealer_net=(7, 1),
        trust_buy=(11, 1), trust_sell=(12, 1), dself_buy=(14, 1), dself_sell=(15, 1), dhedge_buy=(17, 1), dhedge_sell=(18, 1))),
    ("twse", "quotes"): ("MI_INDEX", "證券代號", 16, dict(bid_px=(11, 1), bid_sz=(12, LOT), ask_px=(13, 1), ask_sz=(14, LOT), raw_close=(8, 1))),
    ("tpex", "quotes"): ("quotes", "代號", 19, dict(bid_px=(11, 1), bid_sz=(12, LOT), ask_px=(13, 1), ask_sz=(14, LOT), raw_close=(2, 1))),
    # valuation tables: columns found by name (their order differs between the exchanges)
    ("twse", "value"): ("BWIBBU_d", "證券代號", None, dict(div_yield="殖利率(%)", pe="本益比", pb="股價淨值比")),
    ("tpex", "value"): ("value", "股票代號", None, dict(div_yield="殖利率(%)", pe="本益比", pb="股價淨值比")),
}
COLUMNS = [c for (h, _), (_, _, _, cols) in SPEC.items() if h == "twse" for c in cols]


def _table(p, first, n):
    """(fields, rows) of the per-stock table: header starting with `first`, n columns."""
    cands = [(t.get("fields") or [], t.get("data") or []) for t in p.get("tables", [])]
    cands.append((p.get("fields") or [], p.get("data") or []))
    for f, rows in cands:
        if f and f[0] == first and (n is None or len(f) == n) and rows:
            return f, rows
    raise ValueError(f"no per-stock table starting with {first!r} ({n} columns)")


def parse(host, name, d):
    """Cached response of one dataset and day -> DataFrame indexed by sid (None if not cached)."""
    folder, first, n, cols = SPEC[(host, name)]
    path = os.path.join(ex.RAW, host, folder, f"{_ymd(d)}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        p = json.load(fh)
    if (host, name) == ("tpex", "quotes") and len(_table(p, first, None)[0]) == 17:
        # older TPEx layout (no bid / ask sizes): 最後買價 11, 最後賣價 12
        n, cols = 17, dict(bid_px=(11, 1), ask_px=(12, 1), raw_close=(2, 1))
    f, rows = _table(p, first, n)
    pos = {c: ((f.index(v), 1) if isinstance(v, str) else v) for c, v in cols.items()}
    out = {}
    for r in rows:
        sid = str(r[0]).strip()
        out[sid] = {c: (float(bool(str(r[i]).strip())) if s == 0 else _num(r[i]) * s) for c, (i, s) in pos.items()}
    return pd.DataFrame.from_dict(out, orient="index")


def build(days, sids, otc, out_dir=None):
    """data/live/extra/<sid>.csv: one row per trading day, every extra column (NaN where the
    exchange published nothing for the stock). otc: the sids listed on TPEx."""
    out_dir = out_dir or os.path.join(str(paths.LIVE), "extra")
    os.makedirs(out_dir, exist_ok=True)
    per = {s: {} for s in sids}
    for host in ("twse", "tpex"):
        mine = [s for s in sids if (s in otc) == (host == "tpex")]
        for name in [n for n in ORDER if (host, n) in SPEC]:   # holding / exrights: wide universe only
            for d in days:
                df = parse(host, name, d)
                if df is None:
                    continue
                df = df.reindex([s for s in mine if s in df.index])
                for s, row in df.iterrows():
                    per[s].setdefault(d, {}).update(row.to_dict())
    for s, rows in per.items():
        t = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=COLUMNS).sort_index()
        t.index.name = "date"
        t.reset_index().assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d")).to_csv(
            os.path.join(out_dir, f"{s}.csv"), index=False)
    return out_dir
