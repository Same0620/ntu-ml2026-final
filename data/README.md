# data/ — the dataset

| Folder | What | Who writes it |
|---|---|---|
| `original/` | `course/fin_pred_data.zip` unzipped: 2020-01-02 … 2026-08-31 | nobody (read-only reference) |
| `live/` | `original/` + every later trading day, same format; plus `global/us_daily.csv` | `scripts/update_data.py` |
| `raw/` | Cached responses from each source (`twse/`, `tpex/`, `taifex/`) | `src/data_sources/` |
| `factors/` | Factor store: level-0 fields + correlation-gated factor pools ([README](factors/README.md)) | `scripts/mine.py`, `scripts/factors.py` |
| `leaderboard/` | `state_<date>.json`: every team's daily Phase 2 score from the competition site (scores and team names only, copied while logged in), our team's uploads, Phase 1 top 15 | by hand (browser) |

Code reads `live/` when it exists, else `original/` (`src/core/paths.py: data_dir()`).
Use `src/core/data.py` to load anything here.

## Files in `live/` and `original/`
- `info.json` — `Top50@Y`: the 50 scored stocks (template order). `Top100@Y`: all 100 files.
- `market/<id>.csv` — one row per trading day the stock traded (suspended days have no row).
- `global/global_data.csv` — one row per date on which *every* global series traded.
- `global/us_daily.csv` — `live/` only: ^GSPC ^IXIC ^VIX closes on their own US dates.
- `global/us_markets.csv` — `live/` only: 17 US series by US date (S&P 500, Nasdaq, VIX, SOX,
  ADRs TSM/UMC/ASX/CHT, NVDA, AAPL, AMD, AVGO, MU, QCOM, INTC, SMCI, DELL).
- `meta/stocks.csv` — `live/` only: name, exchange, TWSE/TPEx industry code and name, ADR, scored flag.

### `market/<id>.csv` columns
| # | Column (as in file) | Name in code | Meaning |
|---|---|---|---|
| 0 | `date` | date | trading day |
| 1–4 | `etl:adj_close/open/high/low` | close, open, high, low | adjusted prices (see below) |
| 5 | `price:成交筆數` | n_trades | number of trades |
| 6 | `price:成交金額` | turnover | traded value, TWD |
| 7 | `price:成交股數` | volume | traded shares |
| 8 | `foreign_investors_shareholding:全體外資及陸資持股比率` | foreign_hold | foreign + mainland holding, % |
| 9 | `…:外陸資買賣超股數(不含外資自營商)` | foreign_net | foreign net buy, shares (excl. foreign dealers) |
| 10 | `…:投信買賣超股數` | trust_net | investment trusts net buy |
| 11 | `…:自營商買賣超股數(自行買賣)` | dealer_self_net | dealers net buy, own account |
| 12 | `…:自營商買賣超股數(避險)` | dealer_hedge_net | dealers net buy, hedging |
| 13–19 | `RSI, SMA, MACD, ATR, BBANDS_upper/mid/lower` | rsi … bb_low | indicators on adjusted prices |
| 20 | `y` | y | 1 if adj close > adj open that day, else 0 (ties → 0, ~7% of days) |

**Every value on a row is from that same day**, including `y`. Never use a row's values to predict
its own `y`; `src/core/features.py` shifts everything by one trading day.

### `global/global_data.csv` columns
`^VIX`, `^IXIC` (Nasdaq), `^GSPC` (S&P 500), `^TWII` (TAIEX), `^KS11` (KOSPI) closes, and `TX_OI` =
foreign + mainland **net open interest in TAIEX futures** (contracts, TAIFEX).
- The **US columns sit one row late**: the row dated t holds the US close of the *previous row's*
  date (confirmed by a TA for normal days and checked against Yahoo: 100% match).
- After a Taiwan-only holiday the US value is the close from the last day **all** markets traded
  (88 of 1,505 rows; up to 12 days old after Lunar New Year). `us_daily.csv` avoids this.
- Taiwan, Korea and TX_OI are same-day values.

## How the columns are produced (checked against the zip)
- **Adjusted prices** = raw exchange price × a per-stock factor that only changes on ex-rights /
  ex-dividend days: factor_t = factor_{t−1} × (pre-ex close / opening reference price). The
  opening reference price is the ex reference rounded to a valid tick (TWSE 開盤競價基準,
  TPEx 開始交易基準價). Rebuilding Aug 2026 this way matches the zip to 6e-16.
- **Indicators:** SMA 30; RSI 14 and ATR 14 (Wilder smoothing); MACD histogram (12, 26, 9);
  Bollinger (5 days, 2σ, population std). Exception: the zip's Bollinger values for 6223, 8046,
  6274 don't follow from any setting we tried. Zip rows are never modified; new rows use these
  formulas.
- **Flows, holdings, trades, value, volume, y, all global columns:** exact match.

## Timing (Taiwan time)
| Data for day d | Published |
|---|---|
| Prices, volume (TWSE/TPEx) | ~14:30 on d |
| Institutional flows | ~16:30 on d |
| Foreign holding % | evening of d, sometimes after 19:00 (carried forward until available) |
| TX_OI | ~15:00 on d |
| US close of US date d | ~05:00 on d+1 (before the 09:00 deadline) |

## Data beyond the zip
The zip is a subset of what's public: longer history (TWSE back to 2004), more fields (margin
trading, securities lending, futures/options, news via GDELT) and more stocks. Keep `original/`
anyway: it's the course's scoring basis, the anchor of the adjusted-price chain, and what the
fetchers are validated against (45 MB).
