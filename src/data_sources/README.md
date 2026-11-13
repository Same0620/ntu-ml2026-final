# src/data_sources/ — keeping data/live/ current

Run through `scripts/update_data.py`. Each source caches raw responses in `data/raw/<source>/`,
so reruns are fast and the dataset can be rebuilt offline.

## `exchanges.py` (public, no login)
Rebuilds `data/live/` = `data/original/` + every later trading day, in the zip's exact format.

| Source | Endpoint | Gives |
|---|---|---|
| TWSE | `exchangeReport/MI_INDEX` | daily quotes (OHLC, shares, trades, value) for listed stocks |
| TWSE | `fund/T86` | institutional net buy (foreign, trust, dealer own / hedge) |
| TWSE | `fund/MI_QFIIS` | foreign + mainland holding % |
| TWSE | `rwd/zh/exRight/TWT49U` | ex-rights/dividend: pre-ex close, opening reference price |
| TWSE | `exchangeReport/FMTQIK` | trading calendar (one request per month) |
| TPEx | `afterTrading/dailyQuotes`, `insti/dailyTrade`, `3insti/qfii`, `bulletin/exDailyQ` | the same for the 9 OTC stocks (8069, 3293, 6223, 3529, 6488, 5347, 5274, 8299, 6274) |
| TAIFEX | `cht/3/futContractsDateDown` (TXF) | foreign net open interest → `TX_OI` |
| Yahoo Finance | `v8/finance/chart` | ^VIX ^IXIC ^GSPC ^TWII ^KS11 closes (bars of a still-open session are dropped) |

Behaviour:
- **Never shrinks.** It refuses to write market, global or US files that end earlier than the files on
  disk, and the trading calendar raises an error instead of silently skipping a month it can't get.
- **Global / US failures are warnings**: stock files still update and the previous global files stay.
- **Cached TWSE responses must be for the requested date** (checked on every day's payload).
- **A day is added only when prices and flows are published for both exchanges.** Foreign
  holding % may be late; it is carried forward and filled in on the next run.
- **Polite pacing**: TWSE 3 s, TPEx 2 s, TAIFEX 1.5 s between requests (TWSE blocks fast
  clients). A first backfill of ~50 days takes ~20 min; daily updates take seconds.
- **The global file copies the zip's convention** (US closes one row late, inner join of all series).
  `us_daily.csv` is written alongside with US closes on their true dates.
- **Checks:** prints a warning if a reference price doesn't match the previous close and there's no
  ex-dividend record (e.g. a capital reduction).
- **Verification:** `python scripts/update_data.py --validate` rebuilds Aug 2026 from these
  sources starting from the zip's July 31 rows and compares every column with the zip (exact match
  except the Bollinger quirk documented in data/README.md).

## `markets.py` (Yahoo Finance + TWSE/TPEx open data)
- `update_us_markets`: full history of 17 US series → `data/live/global/us_markets.csv` (one request each).
- `update_stock_info`: company name, exchange and industry code of the 100 stocks →
  `data/live/meta/stocks.csv` (TWSE `opendata/t187ap03_L`, TPEx `mopsfin_t187ap03_O`).
- Called by `scripts/update_data.py`, and by `predict_day.py` when the method uses the factor store.

## `extra.py` (public, no login): 39 more raw fields, history from 2020
Added Nov 12: the course data has only ~12 independent per-stock fields, and mined factors
turned out redundant with the features built from them. These datasets add new information.

| Dataset | TWSE | TPEx | Fields (src/core/fields.py `_EXTRA`) |
|---|---|---|---|
| day trading 當沖 | `exchangeReport/TWTB4U` | `www/zh-tw/intraday/stat?type=Daily` | F0041–F0044 |
| margin 融資融券 | `exchangeReport/MI_MARGN` | `www/zh-tw/margin/balance` | F0045–F0055 |
| securities lending 借券 | `exchangeReport/TWT93U` | `www/zh-tw/margin/sbl` | F0056–F0060 |
| gross institutional flows | `fund/T86` (full table) | `insti/dailyTrade` (full table) | F0061–F0071 |
| closing bid / ask, raw close | `exchangeReport/MI_INDEX` | `afterTrading/dailyQuotes` | F0072–F0075, F0079 |
| valuation | `exchangeReport/BWIBBU_d` | `afterTrading/peQryDate` | F0076–F0078 |

- `python scripts/backfill_extra.py twse` / `tpex`: one request per dataset per trading day,
  cached like the rest (`data/raw/twse/<endpoint>/`, `data/raw/tpex/<dataset>/`), resumable,
  paused 05:00–09:30, backs off on failures. The first backfill takes ~11 h (TWSE) / ~6 h (TPEx).
- `python scripts/backfill_extra.py parse`: cached responses → `data/live/extra/<sid>.csv`
  (shares, TWD, raw prices; margin and quote sizes converted from lots to shares).
- Columns are found by position, checked against the header text on 2020-01-02 (layouts are
  the same in 2020 and 2026); the valuation tables are read by column name.
- Not yet in the daily update (`update_data.py`): add it if a method starts using these fields.

## Planned: course "Live Training Data" service
`https://140.112.31.182:8444/` (key from the course site; self-signed certificate). Its
`global_data.csv` follows the same US-one-row-late rule (TA, 2026-11-04). Once its file list
is known, a `course_service.py` here can download it into `data/raw/course/` and the
exchange data becomes a cross-check. The key goes in a local file, never in the code.

## Adding a source
Write `<name>.py` with functions that fetch into `data/raw/<name>/` and return tidy frames; add
its fields to `data/live/` (or a new file there) and document the fields in data/README.md.
