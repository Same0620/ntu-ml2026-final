# src/core/ — the toolkit

Everything a method or script needs. Methods import from here; nothing here imports a method
(except `registry`, which finds them).

| Module | Main functions / classes | What for |
|---|---|---|
| `paths.py` | `ROOT`, `ORIGINAL`, `LIVE`, `RAW`, `BACKTESTS`, `PHASE1_OUT`, `PHASE2_OUT`, `data_dir()` | every folder location |
| `data.py` | `load_info()`, `load_stock(dir, sid)`, `load_global()`, `load_us_daily()`, `RAW_COLS` | read the dataset (English column names) |
| `features.py` | `build_dataset(dir, sids, pred_dates=None, fresh_us=False)`, `feature_columns(df)`, `GLOBAL_FEATS`, `TARGETS` | build the panel: factors + targets |
| `method.py` | `Method` (base class), `rank_features(feats)`, `training_target(train, col)` | the contract for methods + helpers |
| `registry.py` | `names()`, `get(name)`, `folder(name)` | find methods in `src/methods/` |
| `market.py` | `daily_market(df, sids)`, `MarketZero/Drift/Ridge/UsRev`, `Gated`, `MarketUsRevGated90`, `MARKET_MODELS` | predict the day's market move (rules `ev`, `gated`) |
| `decisions.py` | `decide(test, scores, m_hat, rule, target)`, `RULES` | scores → 0/1 |
| `evaluation.py` | `walk_forward(name, df, feats, sids, months)`, `summarize(p)`, `daily_ic(p)`, `score(yhat, r)` | backtests and metrics |
| `submission.py` | `read_template(path)`, `write_like_template(...)`, `validate(out, template)` | read/write/check upload files |
| `fields.py` | `FIELDS`, `Fields(dir).aligned(id)` | the 40 level-0 fields, aligned so row t = known before day t's open |
| `ops.py` | `OPS` (ts_mean, ts_std, ts_rank, ts_corr, ts_beta, decay_linear, delay, delta, pct, cs_rank, cs_mean, ind_demean, fill0, ...) | operators for factor formulas (backward-looking only) |
| `formula.py` | `parse`, `evaluate`, `references`, `canonical`, `size`, `windows` | safe text formulas over factor ids |
| `factors.py` | `FactorStore(vintage)`: `compute`, `evaluate`, `incremental`, `admit`, `build`, `panel`; `AdmissionPolicy`, `VINTAGES` | the factor store and its correlation-gated admission (data/factors/README.md) |
| `panels.py` | `build_panel(kind, dir, sids, pred_dates, fresh_us, vintage)` | the table a method asks for (`Method.inputs`: "features" or "factors") |
| `miner.py` | `Miner` | the contract for factor miners in `src/miners/` |

## The panel (`features.build_dataset`)
One row per (date, stock). Columns:
- **Per-stock factors** (from `_stock_day_features`, lagged one day): returns (`r_intra`, `r_gap`,
  `r_cc`), range/shadows/close position, momentum (`mom_5…60`), long-run intraday and overnight
  means (`intra_mean_*`, `gap_mean_*`, `intra_minus_gap_250`), `up_rate_20`, volatility
  (`vol_20/60`, `vol_ratio`), volume/liquidity (`log_vol_rel`, `log_trades_rel`, `log_turnover`),
  institutional flows scaled by volume (`*_net_1`, `*_net_5`), foreign holding and its change,
  indicators (`rsi`, `macd_n`, `atr_n`, `bb_pos`, `sma_dev`).
- **Betas:** `beta_mkt_60/250` (to the 100-stock average), `beta_us_250`, `us_exp`
  (and `beta_usf_250`, `us_exp_fresh` with `fresh_us=True`).
- **Ranks:** `xs_<factor>` for every per-stock factor and beta.
- **Market-wide** (`GLOBAL_FEATS`, same for all stocks on a day): previous day's market average,
  breadth, index returns, VIX, TX_OI and its change, day of week; with `fresh_us=True` also
  `us_spx_r1`, `us_ndx_r1`, `us_spx_r5`, `us_vix`, `us_vix_chg` from the last US session.
- **Targets** (`TARGETS`): `r`, `r_rel`, `r_res`, `y` (plus `date`, `sid`).

To add a factor for every method: add a line in `_stock_day_features` (it is lagged and ranked
automatically) and rerun backtests with `--refit`.

## Decision rules (`decisions.decide`)
| Rule | 0/1 from scores |
|---|---|
| `balanced` | top half → 1 |
| `beta_neutral` | best-ranked → 1 until their beta sum is half the day's total (no market bet) |
| `beta_neutral_cap` | `beta_neutral`, then the count of 1s kept within `CAP` = [18, 34] (Phase 2 default) |
| `ev` | 1 iff beta × m_hat + score > 0 (m_hat from a market model) |
| `sign` | 1 iff score > 0 (methods that predict the full return) |
| `gated` | all 1s if m_hat > 0, all 0s if m_hat < 0, `beta_neutral` if m_hat = 0 (use with a gated market model) |

Market models (`MARKET_MODELS`): `zero`, `drift` (250-day mean), `ridge` (overnight/global inputs),
`us_rev` (slope × last night's Nasdaq move, fitted on 1000 days; the slope is negative: Taiwan partly
reverses big US moves intraday), `us_rev_g90` (us_rev only where |m_hat| is in its top 10% of the last
1000 days, else 0 = no view; about |Nasdaq move| ≥ 2%).

## Metrics (`evaluation.summarize`)
`bps` (average daily score), `t_stat`, `daily_sd`, `months_pos`, `mkt_beta` (0 = no market bet),
`stock_part` + `mkt_part` (= `bps`), `frac_up`, `jun_aug26`, `y<year>`.
