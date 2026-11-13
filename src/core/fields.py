"""Level-0 factors ("fields"): the raw data every formula is built from.

Each field is served as a date x stock DataFrame on the Taiwan trading calendar,
ALIGNED so that row t holds what is known before 09:00 on day t:
  - Taiwan per-stock fields: the value from the previous Taiwan trading day
  - Taiwan / Korea market series and TX_OI: the latest value dated before t
  - US series (by US trading date): the latest US session dated before t
    (a US session of date d closes ~05:00 Taiwan time on d+1)
Market-wide series are broadcast to every stock. Field ids F0001-F0099 are reserved.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import paths
from src.core.data import load_global, load_info, load_stock

ADRS = {"2330": "TSM", "2303": "UMC", "3711": "ASX", "2412": "CHT"}

# id, name, kind, source column, date basis, description
_STOCK = [
    ("F0001", "open", "open", "adjusted open"),
    ("F0002", "high", "high", "adjusted high"),
    ("F0003", "low", "low", "adjusted low"),
    ("F0004", "close", "close", "adjusted close"),
    ("F0005", "volume", "volume", "shares traded"),
    ("F0006", "n_trades", "n_trades", "number of trades"),
    ("F0007", "value", "turnover", "traded value (TWD)"),
    ("F0008", "foreign_net", "foreign_net", "foreign + mainland net buy (shares, excl. foreign dealers)"),
    ("F0009", "trust_net", "trust_net", "investment trust net buy (shares)"),
    ("F0010", "dealer_self_net", "dealer_self_net", "dealer net buy, own account (shares)"),
    ("F0011", "dealer_hedge_net", "dealer_hedge_net", "dealer net buy, hedging (shares)"),
    ("F0012", "foreign_hold", "foreign_hold", "foreign + mainland holding (%)"),
    ("F0013", "rsi", "rsi", "RSI 14 (Wilder) on adjusted close"),
    ("F0014", "sma", "sma", "30-day simple moving average of adjusted close"),
    ("F0015", "macd", "macd", "MACD histogram (12, 26, 9)"),
    ("F0016", "atr", "atr", "ATR 14 (Wilder)"),
    ("F0017", "bb_up", "bb_up", "Bollinger upper (5 days, 2 sd)"),
    ("F0018", "bb_mid", "bb_mid", "Bollinger middle (5-day mean)"),
    ("F0019", "bb_low", "bb_low", "Bollinger lower"),
]
_TW_MARKET = [
    ("F0020", "taiex", "^TWII", "taiwan", "TAIEX index close"),
    ("F0021", "kospi", "^KS11", "korea", "KOSPI index close"),
    ("F0022", "tx_oi", "TX_OI", "taiwan", "foreign + mainland net open interest in TAIEX futures (contracts)"),
]
_US = [  # from data/live/global/us_markets.csv (src/data_sources/markets.py)
    ("F0023", "spx", "^GSPC", "S&P 500"), ("F0024", "nasdaq", "^IXIC", "Nasdaq Composite"),
    ("F0025", "vix", "^VIX", "VIX"), ("F0026", "sox", "^SOX", "PHLX Semiconductor index"),
    ("F0027", "adr_tsm", "TSM", "TSMC ADR"), ("F0028", "adr_umc", "UMC", "UMC ADR"),
    ("F0029", "adr_asx", "ASX", "ASE ADR"), ("F0030", "adr_cht", "CHT", "Chunghwa Telecom ADR"),
    ("F0031", "nvda", "NVDA", "NVIDIA"), ("F0032", "aapl", "AAPL", "Apple"), ("F0033", "amd", "AMD", "AMD"),
    ("F0034", "avgo", "AVGO", "Broadcom"), ("F0035", "mu", "MU", "Micron"), ("F0036", "qcom", "QCOM", "Qualcomm"),
    ("F0037", "intc", "INTC", "Intel"), ("F0038", "smci", "SMCI", "Super Micro Computer"),
    ("F0039", "dell", "DELL", "Dell Technologies"),
]
# from data/live/extra/<sid>.csv (src/data_sources/extra.py; TWSE / TPEx after-close reports,
# history from 2020 via scripts/backfill_extra.py). Shares, TWD, or raw (unadjusted) prices.
_EXTRA = [
    ("F0041", "dt_flag", "dt_flag", "1 = sell-first day trading suspended for the stock"),
    ("F0042", "dt_shares", "dt_shares", "shares traded in day trades (當沖成交股數)"),
    ("F0043", "dt_buy_value", "dt_buy_value", "day-trade buy value (TWD)"),
    ("F0044", "dt_sell_value", "dt_sell_value", "day-trade sell value (TWD)"),
    ("F0045", "mg_buy", "mg_buy", "margin purchases (融資買進, shares)"),
    ("F0046", "mg_sell", "mg_sell", "margin sales (融資賣出, shares)"),
    ("F0047", "mg_repay", "mg_repay", "margin cash repayment (現金償還, shares)"),
    ("F0048", "mg_bal", "mg_bal", "margin balance (融資餘額, shares)"),
    ("F0049", "mg_limit", "mg_limit", "margin limit for the next day (shares)"),
    ("F0050", "ss_cover", "ss_cover", "short covering (融券買進, shares)"),
    ("F0051", "ss_sell", "ss_sell", "short sales (融券賣出, shares)"),
    ("F0052", "ss_repay", "ss_repay", "short repayment in stock (現券償還, shares)"),
    ("F0053", "ss_bal", "ss_bal", "short balance (融券餘額, shares)"),
    ("F0054", "ss_limit", "ss_limit", "short-sale limit for the next day (shares)"),
    ("F0055", "mg_ss_offset", "mg_ss_offset", "margin buy / short sale offset the same day (資券互抵, shares)"),
    ("F0056", "sbl_sell", "sbl_sell", "securities-lending short sales (借券賣出, shares)"),
    ("F0057", "sbl_return", "sbl_return", "securities-lending returns (借券還券, shares)"),
    ("F0058", "sbl_adj", "sbl_adj", "securities-lending balance adjustment (shares)"),
    ("F0059", "sbl_bal", "sbl_bal", "securities-lending short-sale balance (借券賣出餘額, shares)"),
    ("F0060", "sbl_limit", "sbl_limit", "securities-lending short-sale limit for the next day"),
    ("F0061", "foreign_buy", "foreign_buy", "foreign + mainland gross buy, excl. foreign dealers (shares)"),
    ("F0062", "foreign_sell", "foreign_sell", "foreign + mainland gross sell, excl. foreign dealers (shares)"),
    ("F0063", "fdealer_buy", "fdealer_buy", "foreign dealers' gross buy (shares)"),
    ("F0064", "fdealer_sell", "fdealer_sell", "foreign dealers' gross sell (shares)"),
    ("F0065", "fdealer_net", "fdealer_net", "foreign dealers' net buy (shares)"),
    ("F0066", "trust_buy", "trust_buy", "investment trust gross buy (shares)"),
    ("F0067", "trust_sell", "trust_sell", "investment trust gross sell (shares)"),
    ("F0068", "dself_buy", "dself_buy", "dealer own-account gross buy (shares)"),
    ("F0069", "dself_sell", "dself_sell", "dealer own-account gross sell (shares)"),
    ("F0070", "dhedge_buy", "dhedge_buy", "dealer hedging gross buy (shares)"),
    ("F0071", "dhedge_sell", "dhedge_sell", "dealer hedging gross sell (shares)"),
    ("F0072", "bid_px", "bid_px", "last bid price at the close (raw)"),
    ("F0073", "bid_sz", "bid_sz", "last bid size at the close (shares)"),
    ("F0074", "ask_px", "ask_px", "last ask price at the close (raw)"),
    ("F0075", "ask_sz", "ask_sz", "last ask size at the close (shares)"),
    ("F0076", "div_yield", "div_yield", "dividend yield (%)"),
    ("F0077", "pe", "pe", "price / earnings"),
    ("F0078", "pb", "pb", "price / book"),
    ("F0079", "raw_close", "raw_close", "unadjusted close (for comparing with bid / ask)"),
]

FIELDS = (
    [dict(id=i, name=n, kind="stock", source=f"market/<sid>.csv:{c}", basis="taiwan",
          available="~14:30-19:00 same day", description=d) for i, n, c, d in _STOCK]
    + [dict(id=i, name=n, kind="market", source=f"global/global_data.csv:{c}", basis=b,
            available="~14:30-15:00 same day", description=d) for i, n, c, b, d in _TW_MARKET]
    + [dict(id=i, name=n, kind="market", source=f"global/us_markets.csv:{c}", basis="us",
            available="~05:00 next Taiwan day", description=d + " close") for i, n, c, d in _US]
    + [dict(id="F0040", name="own_adr", kind="stock", source="global/us_markets.csv:<ADR of sid>", basis="us",
            available="~05:00 next Taiwan day",
            description="close of the stock's own New York ADR (2330 TSM, 2303 UMC, 3711 ASX, 2412 CHT); empty otherwise")]
    + [dict(id=i, name=n, kind="stock", source=f"extra/<sid>.csv:{c}", basis="taiwan",
            available="~15:00-21:30 same day", description=d) for i, n, c, d in _EXTRA]
)
FIELD_IDS = {f["id"]: f for f in FIELDS}


def _asof_before(series, calendar):
    """For each date t in calendar, the latest value of `series` dated strictly before t."""
    s = series.dropna().sort_index()
    pos = s.index.searchsorted(calendar, side="left") - 1
    vals = np.where(pos >= 0, s.to_numpy()[np.clip(pos, 0, None)], np.nan)
    return pd.Series(vals, index=calendar, dtype=float)


class Fields:
    """All level-0 fields, aligned to the Taiwan trading calendar, plus same-day targets."""

    def __init__(self, data_dir=None, extra_dates=()):
        self.data_dir = data_dir or paths.data_dir()
        info = load_info(self.data_dir)
        self.sids, self.top50 = info["Top100@Y"], info["Top50@Y"]
        stocks = {s: load_stock(self.data_dir, s).set_index("date") for s in self.sids}
        self.data_dates = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in stocks.values()])))
        self.calendar = self.data_dates.union(pd.DatetimeIndex(pd.to_datetime(list(extra_dates))))
        self.calendar.name = "date"
        self._stock = {c: pd.concat({s: stocks[s][c] for s in self.sids}, axis=1).reindex(self.data_dates)
                       for c in {src for _, _, src, _ in _STOCK}}
        self._global = load_global(self.data_dir).set_index("date")
        extra = Path(self.data_dir) / "extra"          # F0041-F0079, when built
        self._extra = {}
        if extra.is_dir() and all((extra / f"{s}.csv").exists() for s in self.sids):
            tabs = {s: pd.read_csv(extra / f"{s}.csv", parse_dates=["date"]).set_index("date") for s in self.sids}
            self._extra = {c: pd.concat({s: tabs[s][c] for s in self.sids}, axis=1).reindex(self.data_dates)
                           for _, _, c, _ in _EXTRA}
        us_path = Path(self.data_dir) / "global" / "us_markets.csv"
        self._us = pd.read_csv(us_path, parse_dates=["us_date"]).set_index("us_date") if us_path.exists() else None
        self._cache = {}

    # ---------------------------------------------------------------- targets (same day, never inputs)
    def returns(self):
        """r: open->close return of each day (NaN if the stock did not trade)."""
        o, c = self._stock["open"], self._stock["close"]
        return (c / o - 1).reindex(self.calendar)

    # ---------------------------------------------------------------- level-0 values
    def _broadcast(self, series):
        return pd.DataFrame(np.repeat(series.to_numpy()[:, None], len(self.sids), axis=1),
                            index=self.calendar, columns=self.sids)

    def aligned(self, fid):
        if fid in self._cache:
            return self._cache[fid]
        spec = FIELD_IDS[fid]
        col = spec["source"].split(":")[1]
        if spec["source"].startswith("extra/"):
            if not self._extra:
                raise FileNotFoundError(f"{fid} needs data/live/extra/; run scripts/backfill_extra.py")
            out = self._extra[col].reindex(self.calendar).shift(1)        # previous trading day
        elif spec["kind"] == "stock" and spec["basis"] == "taiwan":
            out = self._stock[col].reindex(self.calendar).shift(1)        # previous trading day
        elif fid == "F0040":
            out = pd.DataFrame(np.nan, index=self.calendar, columns=self.sids)
            if self._us is not None:
                for sid, adr in ADRS.items():
                    out[sid] = _asof_before(self._us[adr], self.calendar).to_numpy()
        elif spec["basis"] == "us":
            if self._us is None:
                raise FileNotFoundError("data/live/global/us_markets.csv missing; run scripts/update_data.py")
            out = self._broadcast(_asof_before(self._us[col], self.calendar))
        else:
            out = self._broadcast(_asof_before(self._global[col], self.calendar))
        out.index.name = "date"
        self._cache[fid] = out
        return out
