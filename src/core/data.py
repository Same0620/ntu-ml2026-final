"""Read-only access to the dataset (data/live/ or data/original/, same format).

Column meanings and conventions are documented in data/README.md.
"""
import json
import os

import pandas as pd

from src.core import paths

# Stock CSV columns by position (the files' headers are in Chinese).
RAW_COLS = [
    "date", "close", "open", "high", "low",   # adjusted prices
    "n_trades",        # 成交筆數  number of trades
    "turnover",        # 成交金額  traded value (TWD)
    "volume",          # 成交股數  traded shares
    "foreign_hold",    # 全體外資及陸資持股比率 (%)
    "foreign_net",     # 外陸資買賣超股數(不含外資自營商)  foreign net buy (shares)
    "trust_net",       # 投信買賣超股數  investment trust net buy
    "dealer_self_net", # 自營商買賣超股數(自行買賣)  dealer net buy, own account
    "dealer_hedge_net",# 自營商買賣超股數(避險)  dealer net buy, hedging
    "rsi", "sma", "macd", "atr", "bb_up", "bb_mid", "bb_low",
    "y",               # 1 if close > open that day (the label), else 0
]


def _dir(data_dir):
    return str(data_dir if data_dir is not None else paths.data_dir())


def load_info(data_dir=None):
    """{'Top50@Y': [the 50 scored stock ids], 'Top100@Y': [all 100 ids]}"""
    with open(os.path.join(_dir(data_dir), "info.json"), encoding="utf-8") as f:
        return json.load(f)


def load_stock(data_dir, sid):
    """One stock's daily rows with English column names (RAW_COLS) and a 'sid' column."""
    df = pd.read_csv(os.path.join(_dir(data_dir), "market", f"{sid}.csv"), encoding="utf-8")
    df.columns = RAW_COLS
    df["date"] = pd.to_datetime(df["date"])
    df["sid"] = sid
    return df.sort_values("date").reset_index(drop=True)


def load_global(data_dir=None):
    """global_data.csv: ^VIX ^IXIC ^GSPC (one row late, see data/README.md), ^TWII ^KS11 TX_OI."""
    g = pd.read_csv(os.path.join(_dir(data_dir), "global", "global_data.csv"), parse_dates=["date"])
    return g.sort_values("date").reset_index(drop=True)


def has_us_daily(data_dir=None):
    return os.path.exists(os.path.join(_dir(data_dir), "global", "us_daily.csv"))


def load_us_daily(data_dir=None):
    """US index closes on their own US trading dates (column 'us_date'); data/live only."""
    u = pd.read_csv(os.path.join(_dir(data_dir), "global", "us_daily.csv"), parse_dates=["us_date"])
    return u.sort_values("us_date").reset_index(drop=True)
