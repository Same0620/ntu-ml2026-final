"""Cross-market data source: US indices/stocks/ADRs and static stock information.

Writes (new files only; nothing the production pipeline reads is touched):
  data/live/global/us_markets.csv   US closes by US trading date, one column per ticker
  data/live/meta/stocks.csv         sid, name, exchange, industry code/name, ADR ticker, scored

A US close of US date d is published ~05:00 Taiwan time on d+1, before the 09:00
deadline, so it may be used for any Taiwan date after d.
"""
import os

import pandas as pd

from src.core import paths
from src.data_sources.exchanges import Source, yahoo_close

# ticker -> (short name used in factor names, description)
US_SERIES = {
    "^GSPC": ("spx", "S&P 500 index"),
    "^IXIC": ("nasdaq", "Nasdaq Composite index"),
    "^VIX": ("vix", "CBOE volatility index"),
    "^SOX": ("sox", "PHLX Semiconductor index"),
    "TSM": ("adr_tsm", "TSMC ADR (2330), NYSE"),
    "UMC": ("adr_umc", "UMC ADR (2303), NYSE"),
    "ASX": ("adr_asx", "ASE Technology ADR (3711), NYSE"),
    "CHT": ("adr_cht", "Chunghwa Telecom ADR (2412), NYSE"),
    "NVDA": ("nvda", "NVIDIA"),
    "AAPL": ("aapl", "Apple"),
    "AMD": ("amd", "AMD"),
    "AVGO": ("avgo", "Broadcom"),
    "MU": ("mu", "Micron"),
    "QCOM": ("qcom", "Qualcomm"),
    "INTC": ("intc", "Intel"),
    "SMCI": ("smci", "Super Micro Computer (AI servers)"),
    "DELL": ("dell", "Dell Technologies (servers/PCs)"),
}

# Taiwan stock -> its New York ADR
ADRS = {"2330": "TSM", "2303": "UMC", "3711": "ASX", "2412": "CHT"}

# TWSE / TPEx industry codes (產業別) -> English name
INDUSTRIES = {
    "01": "Cement", "02": "Food", "03": "Plastics", "04": "Textiles", "05": "Electric machinery",
    "06": "Electrical & cable", "08": "Glass & ceramics", "09": "Paper", "10": "Iron & steel",
    "11": "Rubber", "12": "Automobiles", "14": "Building & construction", "15": "Shipping",
    "16": "Tourism", "17": "Financials & insurance", "18": "Trading & consumer", "20": "Other",
    "21": "Chemicals", "22": "Biotech & medical", "23": "Oil, gas & electricity",
    "24": "Semiconductors", "25": "Computers & peripherals", "26": "Optoelectronics",
    "27": "Communications & internet", "28": "Electronic components", "29": "Electronics distribution",
    "30": "Information services", "31": "Other electronics", "32": "Cultural & creative",
    "35": "Green energy", "36": "Digital & cloud", "37": "Sports & leisure", "38": "Household",
}

US_FILE = paths.LIVE / "global" / "us_markets.csv"
STOCKS_FILE = paths.LIVE / "meta" / "stocks.csv"


def update_us_markets(src, end, start=pd.Timestamp("2019-11-01")):
    """Full history of every US_SERIES ticker (one request each), by US date."""
    cols = {t: yahoo_close(src, t, start, end) for t in US_SERIES}
    us = pd.concat(cols, axis=1).sort_index() if any(len(c) for c in cols.values()) else pd.DataFrame()
    us = us[us.index <= end] if len(us) else us
    missing = [t for t, c in cols.items() if not len(c)]
    if missing or not len(us):
        print(f"  WARNING no data for {missing or 'any series'} (offline or Yahoo error); {US_FILE.name} not changed")
        return None
    if US_FILE.exists():   # never shrink
        old_last = pd.read_csv(US_FILE, usecols=["us_date"])["us_date"].max()
        if us.index.max().strftime("%Y-%m-%d") < old_last:
            print(f"  WARNING new US data ends before the existing file ({old_last}); not changed")
            return None
    us.index.name = "us_date"
    US_FILE.parent.mkdir(parents=True, exist_ok=True)
    us.reset_index().assign(us_date=lambda x: x["us_date"].dt.strftime("%Y-%m-%d")).to_csv(US_FILE, index=False)
    print(f"wrote {US_FILE.relative_to(paths.ROOT)}: {len(US_SERIES)} US series through {us.index.max().date()}")
    return us


def update_stock_info(src):
    """Name, exchange and industry of the 100 stocks (TWSE / TPEx open data)."""
    import json
    info = json.load(open(paths.LIVE / "info.json", encoding="utf-8"))
    tw = src.get("twse", "https://openapi.twse.com.tw/v1/opendata/t187ap03_L", "twse/company_info.json",
                 ok=lambda p: isinstance(p, list) and len(p) > 100)
    ot = src.get("tpex", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", "tpex/company_info.json",
                 ok=lambda p: isinstance(p, list) and len(p) > 100)
    rows = {}
    for r in tw or []:
        rows[str(r["公司代號"]).strip()] = (r["公司簡稱"].strip(), "TWSE", str(r["產業別"]).strip())
    for r in ot or []:
        rows.setdefault(str(r["SecuritiesCompanyCode"]).strip(),
                        (r["CompanyAbbreviation"].strip(), "TPEx", str(r["SecuritiesIndustryCode"]).strip()))
    out = []
    for sid in info["Top100@Y"]:
        name, exch, code = rows.get(sid, ("", "", ""))
        out.append(dict(sid=sid, name=name, exchange=exch, industry_code=code,
                        industry=INDUSTRIES.get(code, ""), adr=ADRS.get(sid, ""),
                        scored=int(sid in info["Top50@Y"])))
    df = pd.DataFrame(out)
    STOCKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(STOCKS_FILE, index=False, encoding="utf-8")
    missing = df[df["industry_code"] == ""]["sid"].tolist()
    print(f"wrote {STOCKS_FILE.relative_to(paths.ROOT)}: {len(df)} stocks, {df['industry_code'].nunique()} industries"
          + (f"; no info for {missing}" if missing else ""))
    return df


def update(src, end):
    update_us_markets(src, end)
    if not os.path.exists(STOCKS_FILE):
        update_stock_info(src)


if __name__ == "__main__":  # pragma: no cover
    update(Source(), pd.Timestamp.today().normalize())
