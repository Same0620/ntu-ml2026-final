# Pre-open signals for a market bet (Nov 16)

Question: do signals visible before 09:00 Taiwan time predict the day's average open->close move of
the 50 scored stocks well enough to replace the file with all 1s / all 0s on a few days?

Prompted by 2026-11-16: TAIEX -6.0%, the 50 stocks -4.6% open->close on average. A teammate's
near-all-0s file scored +0.0415; our model's file scored -0.0052.

Already covered elsewhere (not redone here):
- the Nasdaq gate us_rev_g90 (`../cap_vs_g90/`);
- US after-hours NQ=F / TSM / NVDA up to 08:50 (`../after_hours/`);
- the Taiwan opening gap, as a best case for pre-open trial prices (`../opening_gap/`).

Run from the repo root:
```
python outputs/experiments/preopen/fetch.py          # Yahoo daily indices + hourly Asian bars -> data/
python outputs/experiments/preopen/fetch.py stocks   # Yahoo daily open/close of today's 50 stocks -> data/
python outputs/experiments/preopen/test.py           # dev fit -> frozen.json -> the one test look -> results
```
`data/` holds downloaded Yahoo prices: regenerate them, don't commit them (not yet in `.gitignore`).

## Data checks (done before any outcome was computed)

| Check | Result |
|---|---|
| Yahoo opens equal to the previous close (stale opens), N225 / KS11 / TWII | 0.0% / at most 0.8% / at most 2.5% of days in any year: usable |
| ^TWII open->close vs the 50 stocks' equal-weight open->close, 2020-26 | corr **0.70** (0.55-0.84 by year): **fails** the 0.9 bar (cap-weighted, and the 09:00 index value includes stocks that have not traded yet) |
| Yahoo daily open/close of today's 50 stocks vs our data, 2020-26 | equal-weight series corr 0.994 (1.000 from 2021); 99.8% of stock-days within 1 bp: **usable** |
| Coverage of that proxy before 2020 | 42 stocks a day in 2004-05, 47 by 2010, 49-50 from 2012 |

So the dev target is the Yahoo equal-weight open->close of today's 50 stocks, not ^TWII. This
departs from the original plan, because the data check required it.

## Pre-registration (written before any signal was compared with an outcome)

**Target.** m_t = equal-weight mean of close/open - 1 over the scored stocks.
- **Dev:** Yahoo prices of today's 50 stocks, for those listed on day t.
- **Test:** our data (`data/live/market/`), which is the score's own `r`.

**Windows.**
- **Dev: 2005-01-03 .. 2019-12-31** (Yahoo proxy). No earlier study used it.
- **Market-level test: 2020-01-02 .. 2026-11-13**, on our data.
- **Paired score test: 2022-01-03 .. 2026-10-30**, against the current Phase 2 default (`gated_up_cap`,
  column `ones-only` in `../cap_vs_g90/backtest_daily.csv`).
  - On a bet day, the new rule scores +m (all 1s) or -m (all 0s).
  - On other days, it scores what the default scored, including the default's own all-1s bets.
- **2026-11-16 is excluded** from every test (it motivated the study) and reported separately.

**Signals (7, fixed), for Taiwan date t.** "US" = the last US session (Nasdaq calendar) dated before t;
Asian opens are on the same calendar date as t (08:00 Taiwan time).
1. `ndx`: Nasdaq Composite close-to-close return on that US session.
2. `sox_x`: SOX return minus `ndx` (the chip-specific part).
3. `vix`: log change of the VIX close over that US session.
4. `nk_gap`: Nikkei 225 open / previous Nikkei close - 1 (0 if Japan is closed on t).
5. `ks_gap`: KOSPI open / previous KOSPI close - 1 (0 if Korea is closed on t).
6. `tw_5d`: TAIEX close(t-1) / close(t-6) - 1 (Taiwan trading days, ^TWII closes).
7. `m_prev`: m_{t-1}, the previous session's open->close of the 50.
   - Planned as "TAIEX previous open->close"; changed because Yahoo's TAIEX open fails the check above.

Clarification, fixed before running:
- Signals 1-3 are 0 when no new US session happened since Taiwan's previous session (a US
  holiday), so an old US move is not counted twice.
- The test's signal 7 uses our data's m from 2020 on.

**Model.**
- Winsorize each signal at its dev 1st / 99th percentile, then standardize with the dev mean and sd.
  The same fixed numbers are applied to the test.
- OLS of m on the 7 z-scores plus an intercept, fitted on dev.
- **Prediction: m_hat = b · z without the intercept.** The intercept is the dev period's average
  open->close (survivorship-tilted proxy); it is not a pre-open signal.

**Gate.**
- Bet when |m_hat| is above its dev 90th percentile: all 1s if m_hat > 0, all 0s if m_hat < 0.
- Otherwise, the current default.
- Coefficients and threshold are written to `frozen.json` before the test is computed.

**Adopt for Phase 2 only if all hold** (otherwise no change):
1. Paired gain vs the default >= +1 bps/day with Newey-West t >= 2 (`nw_t`, `scripts/residual_check.py`).
2. Bet-day P&L > 0 in both 2020-22 and 2023-26 (market-level test).
3. The all-0s leg alone > 0 over the market-level test window.

Also reported: P(28-session total < 0) for the default and the new rule (rolling 28-session sums,
2022-01..2026-10), as in `../cap_vs_g90/`.

**Descriptive only** (not tests, not grounds for a change):
- **Asian first-hour fade:** Nikkei / KOSPI from the 08:00 open to the 09:00 close of the first hourly
  bar (Yahoo 1h, last ~730 days). This is a best case: the bar closes exactly at the deadline.
- **TX_OI:** foreign net futures position (`data/live/global/global_data.csv`, 2020+). The Nov 12-13
  values are carried forward because of the TAIFEX outage.
- **Univariate correlations** of each signal with m, dev and test.

**Disclosures.**
- A SOX bucket table was already seen on 2020-2026, so SOX is not clean in the test window. After
  SOX <= -3%, the next open->close averaged +0.19%. With Nasdaq > -2% as well, 46% of those days
  were down.
- The Nasdaq gate was chosen on 2022-2026.
- ADR after-hours moves were tested on 2024-26.
- The 2020-21 holdout was used once by `../cap_vs_g90/` (fixed Nasdaq rule).
- **Survivorship:** the dev proxy uses today's 50 largest stocks, not the 50 of each year.

## Results (the single run of `test.py`, Nov 16; full output in `test_output.txt`, `results.json`)

A rerun fixed one bug in the separately reported Nov 16 row (its `tw_5d` was blank). The dev and
test sections of the output are identical between the two runs (checked with diff).

**Decision: do not adopt. The gate fails its main rule: it loses 3.5 bps/day against the current
default (NW t -2.9).** No Phase 2 change.

### Dev fit (2005-19, 3,681 days; frozen in `frozen.json`)

| | ndx | sox_x | vix | nk_gap | ks_gap | tw_5d | m_prev |
|---|---|---|---|---|---|---|---|
| bps of m per 1 sd | -14.8 | +4.4 | +3.0 | +1.6 | +7.7 | -0.2 | -3.2 |
| t | -5.3 | 2.9 | 1.3 | 0.7 | 3.2 | -0.1 | -2.0 |

- R² 0.021. Threshold |m_hat| > 20.3 bps. In sample, the bet days were right 63%, +32 bps per bet day.
- `ndx` is the familiar reversal: a US drop -> Taiwan rises intraday.
- `sox_x` has the other sign: chips doing worse than the Nasdaq -> Taiwan falls intraday.

### Market-level test (2020-01..2026-11-13, our 50 stocks, Nov 16 excluded)

| | bet days | right | bps per bet day | t |
|---|---|---|---|---|
| all bets | 310 (18.6% of days) | 53% | +11.8 | 1.9 |
| all-1s leg | 163 | 53% | +6.6 | 0.7 |
| all-0s leg | 147 | 52% | +17.6 | 2.0 |
| 2020-22, all bets | 163 | 60% | +18.2 | 2.1 |
| 2023-26, all bets | 147 | **44%** | +4.8 | 0.5 |

- corr(m_hat, m) is 0.06 overall: 0.11 / 0.06 / 0.15 in 2020-22, then 0.04 / -0.04 / 0.04 / 0.02 in
  2023-26.
- The gate fires on 18.6% of test days against 10% in dev (signals are bigger since 2020; 33% of
  days in 2026).
- What edge there is sits in 2020-22 and has faded since.

### Paired score test vs the Phase 2 default (gated_up_cap), 2022-01..2026-10, 1,168 days

| | default | default + pre-open gate |
|---|---|---|
| bps/day | 14.3 | 10.8 |
| gain | | **-3.5 bps/day (NW t -2.9)**; negative every year: -1.0 / -1.4 / -4.1 / -2.6 / -9.5 |
| from the all-1s / all-0s bets | | -2.4 / -1.1 bps/day |
| daily sd | 42 bps | 53 bps |
| 28-session total: mean / sd | 0.039 / 0.020 | 0.030 / 0.029 |
| P(28-session total < 0) | 2.4% | 10.3% |
| P(gate beats / loses to default over 28 sessions) | | 25% / 65% |

**Why a market call that is right more often than not still loses.** The gate fires on volatile
days. On those 212 days the model's own file scored **+26.3 bps** on average, against +11.6 on the
other days: stock picking earns most when stocks move most. The bets themselves made +7.1 bps
(all 1s +1.8, all 0s +12.8). Each bet day trades about +26 bps of fairly reliable stock picking
for a coin-flip-sized market call.

Pre-registered rules:
1. Gain >= +1 bp with t >= 2: **fail** (-3.5, t -2.9).
2. Bet P&L > 0 in both halves: pass (+18.2, +4.8).
3. All-0s leg > 0: pass (+17.6).

### Nov 16 itself (excluded above)

| | ndx | sox_x | vix | nk_gap | ks_gap | tw_5d | m_prev |
|---|---|---|---|---|---|---|---|
| value | -0.91% | -2.52% | +3.2% | +0.34% | +0.28% | +10.0% | +0.12% |
| z | -0.83 | -2.70 | +0.47 | +0.40 | +0.30 | +2.54 | +0.25 |
| contribution, bps | +12.4 | -11.8 | +1.4 | +0.6 | +2.3 | -0.6 | -0.8 |

- m_hat = **+3.5 bps** against the 20.3 threshold: **no bet**. Actual m = -4.58%.
- The two big inputs cancelled. The Nasdaq drop says "Taiwan rebounds"; the chip-specific drop says
  "Taiwan falls".
- None of the 7 signals showed anything unusual except the week's +10% rally, which carries no
  weight.
- Of the 46 test days with |m| >= 2%, the gate fired on 21 and was on the right side on 16. It missed
  most of the worst ones (e.g. 2025-04-09 -3.8%, 2020-08-20 -3.3%, 2024-08-05 -2.7%: no bet; 2020-03-12
  and 2020-03-19, both -4.0%: bet all 1s).

### Descriptive only (no tests; not grounds for a change)

**Univariate correlations with m** (signals winsorized):

| | ndx | sox_x | vix | nk_gap | ks_gap | tw_5d | m_prev |
|---|---|---|---|---|---|---|---|
| dev 2005-19 | -0.11 | +0.01 | +0.09 | -0.05 | -0.03 | -0.03 | -0.07 |
| test 2020-22 | -0.11 | -0.04 | +0.09 | -0.08 | -0.08 | +0.03 | -0.07 |
| test 2023-26 | -0.07 | -0.08 | +0.06 | -0.04 | -0.05 | -0.07 | -0.01 |

**Asian first hour, best case** (08:00-09:00 Taiwan time, Yahoo 1h bars; Nov 2023 - Nov 2026, about
680 days; Nov 16 excluded):

| | corr with m | mean m by first-hour quintile (bps, worst -> best hour) | m < 0 in worst quintile | t beyond m_hat |
|---|---|---|---|---|
| Nikkei | -0.06 | +9.5, -11.5, -10.4, -1.4, -2.6 | 44% | -1.7 |
| KOSPI | -0.02 | -14.4, -5.8, +2.7, -0.2, -0.8 | 52% | -0.6 |

- On Nov 16, Nikkei fell 0.86% and KOSPI 0.54% in their first hour (both in the worst quintile).
- Historically, a weak Asian first hour has not meant a down day in Taiwan. After the Nikkei's worst
  first hours, the 50 stocks rose on average.

**TX_OI**, the foreign net futures position known the evening before (2020-01..2026-11-11, 1,428
days):
- Correlation with the next day's m: level +0.01, daily change +0.08, z-score vs the past 250 days
  +0.02.
- The most-short decile had 49% down days, and the mean m by decile shows no pattern.
- Nov 16's value (-104,271 contracts, carried forward from Nov 11) is the record net short, but
  record shorts have not predicted intraday falls.

## What this means

- **Pre-open public data does not give a usable market call.** The pieces have small, real average
  effects: the reversal after a Nasdaq move, and chips' relative weakness. Together they explain
  about 2% of the daily variance, and less since 2023.
- **Even a right-more-often market call costs points.** It replaces the model on the days its stock
  picking earns most.
- **Nov 16 was not visible in these signals.** The strongest pre-open inputs cancelled out, and the
  things that looked alarming that morning have not predicted intraday falls before:
  - the Asian first-hour fade;
  - the record futures short;
  - the big previous-week rally.
- The news stack that day (Nvidia's CEO, US producer-price inflation, Nvidia earnings the next day)
  cannot be backtested here; there is no archive of comparable mornings.
- The teammate's all-0s file was a correct call on a day with no measurable warning.

Trial count for the report: 1 pre-registered test (failed), on a dev period no earlier study used
and a test window already used for the Nasdaq gate and after-hours tests.
