# fable — hypothesis-driven factors (researcher-proposed)

34 formulas proposed by a quant researcher (Fable 5.2) working from economic hypotheses, in
`proposals.csv` (name, formula, family, hypothesis; best supported first, one lead formula per
family in the first six rows). `miner.py` only reads that file; `meta.json` holds the number of
distinct formulas probed during the research (**179**), which the admission gate uses for its
significance cut (two-sided 5% Bonferroni: about 3.63 for 179).

Run: `python scripts/mine.py fable --vintage report` (add `--dry-run` to preview). The two
market-wide rows are only considered with `--set market_origins=hand,fable`.

## What was and was not looked at
- Only `python scripts/factors.py try ... --train-only --vintage report`: **mining period
  2020-2022** rank IC, ICIR, IC on the 50 scored stocks, incremental t after removing the 5
  nearest pool factors and the fixed effect, stock-label permutation z, R2 of the nearest pool
  factors, share of mining years positive.
- Read: the READMEs, `src/core/{fields,ops,formula,factors,miner}.py`, `scripts/{factors,mine}.py`,
  the hand and GP miners, and the id / name / formula / description columns of
  `data/factors/report/registry.csv`.
- Not run: `scripts/mine.py`, `scripts/backtest.py`. Not opened: any `mining_log.csv`, any
  `ic_valid` / `ic_test` / `inc_t_valid` column. No validation (2023) or test (2024+) number was
  seen. Whether a proposal survives validation is unknown to its author.
- The report pool was the same during all four probe batches (fixed effect, gap_mean_5, ret_1,
  trust_flow_1, ind_intra_rel_5, dealer_self_flow_1), so all incremental numbers are against
  that pool. If the GP run adds factors first, incremental evidence will shrink for overlaps.
- All 179 probes are counted, including 4 market-wide formulas and a handful that turned out
  rank-equivalent to another probe (e.g. `cs_demean` inside `ts_beta`). One formula over 20
  nodes was never evaluated and is not counted.

## Process
Four batches (68, 65, 37, 9 formulas). Batch 1 tested one or two direct expressions of each
hypothesis across all families; batches 2-3 refined only the families with support (alternative
normalisations of the same idea, not parameter sweeps) and tested decompositions that
discriminate between explanations; batch 4 was a few control checks. Proposals keep several
expressions of each supported idea so the gate (correlation rule, best-first) picks one or two.

## Families and mining-period evidence (kept)
| name | family | formula | IC | IC, 50 scored | incremental t | permutation z | R2 nearest | years + |
|---|---|---|---|---|---|---|---|---|
| cv_ind | closing pressure | `ind_demean(ts_zscore(F0004 * F0005 / F0007, 20))` | -0.0465 | -0.0411 | 7.71 | 7.21 | 0.24 | 100% |
| gap_streak20 | overnight vs intraday | `ts_mean(sign(F0001 / delay(F0004, 1) - 1), 20)` | -0.0858 | -0.0831 | 7.35 | 6.64 | 0.41 | 100% |
| ind_rel_ret2 | short-term reversal | `ind_demean(pct(F0004, 2))` | -0.0476 | -0.0442 | 5.89 | 6.37 | 0.41 | 100% |
| close_low3 | bar shape | `F0004 / ts_min(F0003, 3) - 1` | -0.0698 | -0.0641 | 5.54 | 5.01 | 0.51 | 100% |
| corr_vix | US spillover | `ts_corr(F0004 / F0001 - 1, delay(pct(F0025, 1), 1), 250) * pct(F0025, 1)` | +0.0279 | +0.0305 | 4.49 | 4.02 | 0.22 | 100% |
| trust_part_z20 | institutional flow | `ts_zscore(F0009 / F0005, 20)` | +0.0190 | +0.0078 | 4.38 | 4.84 | 0.46 | 100% |
| gap_rank_decay20 | overnight vs intraday | `decay_linear(cs_rank(F0001 / delay(F0004, 1) - 1), 20)` | -0.0932 | -0.0878 | 6.70 | 6.55 | 0.66 | 100% |
| cv_rel20 | closing pressure | `F0004 * F0005 / F0007 / ts_mean(F0004 * F0005 / F0007, 20)` | -0.0517 | -0.0492 | 6.44 | 6.69 | 0.40 | 100% |
| corr_sox | US spillover | `ts_corr(F0004 / F0001 - 1, delay(pct(F0026, 1), 1), 250) * pct(F0026, 1)` | +0.0159 | +0.0216 | 4.40 | 4.26 | 0.13 | 100% |
| ind_rel_decay3 | short-term reversal | `ind_demean(decay_linear(pct(F0004, 1), 3))` | -0.0494 | -0.0438 | 5.87 | 6.05 | 0.53 | 100% |
| cv_rel20_ind | closing pressure | `ind_demean(F0004 * F0005 / F0007 / ts_mean(F0004 * F0005 / F0007, 20))` | -0.0476 | -0.0404 | 6.85 | 6.46 | 0.24 | 100% |
| gap_rank20 | overnight vs intraday | `ts_mean(cs_rank(F0001 / delay(F0004, 1) - 1), 20)` | -0.0930 | -0.0884 | 6.41 | 6.05 | 0.53 | 100% |
| cv_z120 | closing pressure | `ts_zscore(F0004 * F0005 / F0007, 120)` | -0.0386 | -0.0405 | 6.45 | 6.11 | 0.32 | 100% |
| cv_z20_m3 | closing pressure | `decay_linear(ts_zscore(F0004 * F0005 / F0007, 20), 3)` | -0.0385 | -0.0382 | 6.26 | 6.63 | 0.25 | 100% |
| cv_z20 | closing pressure | `ts_zscore(F0004 * F0005 / F0007, 20)` | -0.0460 | -0.0444 | 6.21 | 6.31 | 0.38 | 100% |
| gap_sharpe20 | overnight vs intraday | `ts_mean(F0001 / delay(F0004, 1) - 1, 20) / ts_std(F0001 / delay(F0004, 1) - 1, 20)` | -0.0857 | -0.0815 | 6.01 | 5.72 | 0.47 | 100% |
| tug_sign20 | overnight vs intraday | `ts_mean(sign(F0001 / delay(F0004, 1) - 1) - sign(F0004 / F0001 - 1), 20)` | -0.0746 | -0.0754 | 5.75 | 5.53 | 0.42 | 100% |
| ret_2 | short-term reversal | `pct(F0004, 2)` | -0.0522 | -0.0510 | 5.23 | 6.54 | 0.53 | 100% |
| ret_lag1 | short-term reversal | `delay(pct(F0004, 1), 1)` | -0.0217 | -0.0185 | 4.23 | 5.62 | 0.21 | 100% |
| corr_ndx | US spillover | `ts_corr(F0004 / F0001 - 1, delay(pct(F0024, 1), 1), 250) * pct(F0024, 1)` | +0.0196 | +0.0243 | 4.12 | 4.37 | 0.15 | 100% |
| trust_z20 | institutional flow | `ts_zscore(F0009, 20)` | +0.0176 | +0.0072 | 4.20 | 4.33 | 0.45 | 100% |
| corr_spx | US spillover | `ts_corr(F0004 / F0001 - 1, delay(pct(F0023, 1), 1), 250) * pct(F0023, 1)` | +0.0265 | +0.0309 | 4.04 | 3.75 | 0.24 | 100% |
| gap_streak60 | overnight vs intraday | `ts_mean(sign(F0001 / delay(F0004, 1) - 1), 60)` | -0.0881 | -0.0883 | 5.62 | 4.36 | 0.49 | 100% |
| ret_decay3 | short-term reversal | `decay_linear(pct(F0004, 1), 3)` | -0.0533 | -0.0518 | 4.48 | 5.90 | 0.67 | 100% |
| exp_vix | US spillover | `ts_beta(F0004 / F0001 - 1, delay(pct(F0025, 1), 1), 250) * pct(F0025, 1)` | +0.0293 | +0.0300 | 3.92 | 3.86 | 0.26 | 100% |
| corr_avgo | US spillover | `ts_corr(F0004 / F0001 - 1, delay(pct(F0034, 1), 1), 250) * pct(F0034, 1)` | +0.0213 | +0.0249 | 3.92 | 3.85 | 0.18 | 100% |
| trust_rank20 | institutional flow | `ts_rank(F0009, 20)` | +0.0191 | +0.0096 | 3.97 | 4.31 | 0.59 | 100% |
| ind_rel_ret1 | short-term reversal | `ind_demean(pct(F0004, 1))` | -0.0471 | -0.0448 | 4.18 | 4.35 | 0.59 | 100% |
| drawdown_1 | bar shape | `F0003 / F0001 - 1` | +0.0240 | +0.0192 | 3.70 | 3.70 | 0.48 | 100% |
| trust_accel | institutional flow | `F0009 / ts_mean(F0005, 20) - ts_mean(F0009, 5) / ts_mean(F0005, 20)` | +0.0188 | +0.0043 | 3.56 | 4.17 | 0.33 | 100% |
| vol_chg1 | attention | `F0005 / delay(F0005, 1)` | +0.0129 | +0.0074 | 3.23 | 3.68 | 0.14 | 100% |
| gap_lag1 | overnight vs intraday | `delay(F0001 / delay(F0004, 1) - 1, 1)` | -0.0555 | -0.0536 | 3.18 | 3.63 | 0.35 | 100% |
| tsm_adr_ret | market-wide | `pct(F0027, 1)` | corr with market move -0.1354 | | | | | |
| mkt_gap_1 | market-wide | `cs_mean(F0001 / delay(F0004, 1) - 1)` | corr with market move +0.1168 | | | | | |

(IC sign as probed; the gate orients factors itself. "years +" = share of mining years with a
positive incremental IC; the gate needs 75%.)

1. **Closing pressure (close vs VWAP), new.** `F0007 / F0005` is the day's raw VWAP; adjusted
   close / VWAP, taken relative to its own history (the price-adjustment factor cancels), measures
   how far the close ended above where the volume traded. It reverses next day: incremental t
   6-7.7, permutation z 6-7, low overlap with the pool (R2 0.24-0.40), stronger when demeaned by
   industry. Decomposition supports the story: VWAP vs open (`ov_z20`) and close vs the previous
   day's or 5-day VWAP carry nothing beyond ret_1, so it is specifically the late-day move.
   Known flaw: the adjusted close steps on ex-dividend / ex-rights days while the VWAP is raw, so the
   ratio shifts level on those days and the z-score is distorted for that stock until the window
   rolls past (worst in the July-September dividend season). A raw close field would fix it.
2. **Overnight vs intraday tug of war in sign / rank space.** The share of up-gaps, the mean
   cross-sectional gap rank and the gap "Sharpe" over 20 days have raw IC -0.086 to -0.093 (the
   largest of anything probed) and incremental t 6-7.4 beyond gap_mean_5 and the fixed effect.
   Caveat: these are slow (turnover 0.03) and correlate -0.45 to -0.66 with the fixed effect; the
   permutation z (5.5-6.6) says they are more than a static stock label, but they are the
   proposals most likely to be absorbed by it out of sample. The 60-day versions are weaker on
   the permutation test, as expected.
3. **Short-term reversal, second lag and industry-relative.** The return two days ago still
   reverses (t 4.2, z 5.6); two-day and decay-weighted returns beat ret_1 incrementally, and the
   industry-relative versions are the best (t 5.9, z 6.0-6.4). Several conflict with ret_1
   (|rho| 0.73) and can only enter by replacement.
4. **Bar shape.** Close relative to the 3-day low (t 5.5, z 5.0) and the open-to-low excursion.
   The 1- and 2-day versions were dropped: positive in only 2 of 3 mining years.
5. **US spillover through stock sensitivities.** Sensitivity of the stock's open-to-close return
   to the previous night's US move, times last night's move. Positive sign: stocks keep moving
   in the direction of their usual response (under-reaction), while the same construction on the
   opening gap or close-to-close return carries nothing. VIX, SOX, Nasdaq, S&P 500 and Broadcom
   reach t 3.9-4.5; correlation-based sensitivities are slightly better than betas. These sit at
   the edge of the bar, are mutually correlated, and the hand miner's beta versions for
   Nasdaq / SOX did not enter the pool, so treat them as the least certain family.
6. **Investment-trust flow relative to its own history.** Trust net buy as a share of volume,
   z-scored on 20 days (t 4.4, z 4.8), beyond trust_flow_1. IC on the 50 scored stocks is small
   (+0.008): the effect is stronger in the non-scored half.
7. **Near-misses (below the 3.63 bar, kept for rationale):** trust-flow acceleration, day-over-day
   volume jump, gap two days ago.
8. **Market-wide (2):** TSMC ADR return (corr -0.135 with the day's average open-to-close) and the
   previous day's average gap (+0.117). No incremental test exists for this class.

## Dead ends (mining period)
- **Foreign flows** in every form (z-score, participation, persistence, own-scale, holding
  change, industry flow, flow vs return): incremental t < 0.5 once ret_1 is removed; the 5-day
  persistence reached 2.4.
- **Dealer hedging flow** (warrant proxy), retail net proxy, trust streaks / longer trust sums.
- **Lottery / anchoring**: max return over 5 / 20 days, distance from 20- / 250-day high: t up to
  3.5 but permutation z 2.6-2.9 (fixed-effect proxies).
- **Liquidity / attention**: trade size, Amihud rank, volume trend, price-volume correlation,
  market decoupling: nothing above 2.7.
- **Volume-conditioned reversal**: return x abnormal volume adds nothing with the right sign.
  Reversal is asymmetric (winners fade; losers do not bounce equally) but that is not expressible
  as a factor with enough distinct values that is not also ret_1.
- **Volatility / range**: range vs ATR, ATR change, band-width z, overnight share of volatility.
- **Peer lead-lag**: industry return or industry flow as a predictor: wrong sign or nothing.
- **US reaction via gap beta, volatility rank x SOX, industry SOX beta, KOSPI / TAIEX / futures
  exposure**: below 3.
- **Calendar effects**: not expressible (no date operator). Own-ADR factors: 4 stocks only, fail
  the coverage rules, not probed.
