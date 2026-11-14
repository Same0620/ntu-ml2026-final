# ML Final — Taiwan stock intraday direction

Each trading day, predict for 50 Taiwan stocks whether the close will be above the open (1) or
not (0). Score of a file = mean of (2·ŷ − 1)·r with r = (close − open) / open, i.e. the return of
an equal-weight long (1) / short (0) book held from open to close. Full spec: [course/](course/README.md).

## Repo map
| Folder | What it is | Edit it? |
|---|---|---|
| [course/](course/README.md) | Files from the course: spec PDF, data zip, Phase 1 template; key rules and TA answers | never |
| [data/](data/README.md) | `original/` (the zip), `live/` (zip + later days), `raw/` (cached downloads); **column dictionary** | rebuilt by scripts |
| [src/core/](src/core/README.md) | Toolkit every method uses: data access, factors, decision rules, evaluation, submission I/O | rarely |
| [src/data_sources/](src/data_sources/README.md) | Downloads that keep `data/live/` current (TWSE, TPEx, TAIFEX, Yahoo) | rarely |
| [src/methods/](src/methods/README.md) | **One folder per method.** The only place to work on models | yes |
| [src/miners/](src/miners/README.md) | **One folder per factor miner**: hand library, Fable, GP, Phoenix (TPE + GP), random | yes |
| [data/factors/](data/factors/README.md) | **Factor store**: ids F####, formulas, metrics, value files, correlation-gated pools | via `scripts/mine.py` |
| [scripts/](scripts/README.md) | Commands you run: update data, backtest, make Phase 1 / Phase 2 files | rarely |
| [outputs/](outputs/README.md) | Result tables; `experiments/<name>/` = one folder per study (script + README + results) | generated |
| [submissions/](submissions/README.md) | Files to upload (Phase 1, Phase 2); the CSVs stay local (not in git) | generated |
| [tests/](tests/test_smoke.py) | Smoke tests: no lookahead, Phase 2 pipeline, every method imports | before a Phase 2 morning |

How the code fits together: [src/README.md](src/README.md).

## Setup (after cloning)
1. Python 3.13 (we use Anaconda): `pip install -r requirements.txt`.
2. Course data: download `fin_pred_data.zip` from the competition site (dashboard → Training data) into
   `course/`, then `python scripts/unpack_course_zip.py` (writes `data/original/`).
3. `python scripts/update_data.py`: `data/live/` (in git) is brought up to the latest trading day.
   The first run downloads every day since the zip (Sept 2026 on) because the download cache
   `data/raw/` is not in git: about 15 minutes, paced to respect the exchanges' rate limits.
4. `python tests/test_smoke.py`: should end with every check passing.

Not in git, rebuilt when needed: `data/raw/` (download cache), `*.pkl` model caches (`scripts/backtest.py`
refits a method in minutes), `data/factors/values/` (`python scripts/factors.py build`), `data/wide/`
(`scripts/build_wide.py`), and the leaderboard copies and submission files (`.gitignore` lists all).

Working together: one person makes and uploads each Phase 2 file (the site keeps the latest upload
before 09:00). Pull before running `predict_day.py`; `data/live/` changes daily, so if two people
updated it, keep either copy and rerun `update_data.py`.

## Quick start
```
python scripts/list_methods.py                   # what methods exist
python scripts/update_data.py                    # bring data/live/ up to date (seconds once cached)
python scripts/backtest.py lgbm_res ridge_res    # walk-forward comparison, 2022-01 onward
python scripts/make_phase1.py --method lgbm_res  # Phase 1 file
python scripts/predict_day.py path/to/sample_submission.csv   # Phase 2, every trading morning
python scripts/replay_phase2.py lgbm_res_bag     # score past Phase 2 sessions as if run each morning
python scripts/mine.py hand --vintage live       # factor pool (see data/factors/README.md)
python scripts/factors.py try "ts_mean(F0009 / ts_mean(F0005, 20), 5)"   # test one formula
```
Phase 2 routine (sessions close 09:00 Taiwan time; graded Nov 16 – Dec 24, 2026): download the
day's `sample_submission.csv`, run `predict_day.py` after ~05:30, upload
`submissions/phase2/phase2_<date>.csv`, check it shows *Pending*. A missed graded day counts as all 0s.
The script **stops** if yesterday's Taiwan data or last night's US session is missing, or the trading
calendar can't be checked; rerun a bit later, or add `--allow-stale` to submit with the data on disk
(a slightly stale file beats a missed session). Default method: `lgbm_res_bag_cap_up` (from Nov 13).

## Where things stand (Nov 12, 2026)
- Phase 2 default (from Nov 13, chosen by the team): **`lgbm_res_bag_cap_up`** = `lgbm_res_bag_cap` below, plus
  only the all-1s half of g90's market bet (all 1s after a big US sell-off; never all 0s; rule `gated_up_cap`).
  Walk-forward Jan 2022 – Oct 2026: 14.29 bps/day (t 11.6, sd 42) vs 13.19 for cap; vs cap +1.1 bps/day
  (t 1.5, within noise). 29-session totals: P(< 0) 2.4% (cap 0.6%, g90 5.1%); loses to cap in 8% of windows.
  The all-1s bets were right 70% of the time (2020–21 holdout 66%); the all-0s bets 50% (holdout 54%).
  Details: `outputs/experiments/cap_vs_g90/README.md`. Expect about 1–2 all-1s days over the graded period.
- New after-close data (Nov 15; day trading, margin / short, securities lending, gross flows, closing book,
  valuation, from 2020): pre-registered test passed, and **confirmed out of sample** (2024-01..2026-10:
  excess IC 0.012 beyond the model, t 3.3, positive every year; securities lending carries most of it).
  The first source in this project that adds information the model lacks, but small: stacked on the
  model, IC 0.098 → 0.104, score +0.2 bps/day (t 0.45). Not deployed. `outputs/experiments/newdata/README.md`.
- More training stocks (Nov 15): 50 → 100 helped a little (+1.3 bps, t 1.5); 100 → 600 (our 100 + the
  500 most-traded other stocks) hurt: −2.4 bps/day (t −2.2), worse in both test years. Not adopted.
  `src/methods/README.md` ("Training breadth").
- Previous default (Nov 12): **`lgbm_res_bag_cap`** = `lgbm_res_bag` with the count of 1s kept within 18–34
  (rule `beta_neutral_cap`). Backtest 13.19 vs 13.03 bps/day, same swings; it stops lopsided days like 11/06
  (14 ones on a +3.8% day). Replay of the 21 practice sessions: 0.0029/session (total 0.061) vs 0.0025
  (0.053); only 10/20 and 11/06 change. No market bet: one is considered only if a signal proves strong on its own, and the
  US-reversal bet below did not (red-team, Nov 12).
- Tried and dropped (Nov 11–12): **`lgbm_res_bag_g90`** = `lgbm_res_bag` plus a market bet on the ~10% of
  nights with the biggest Nasdaq moves (|move| ≥ ~2%): all 1s after a US sell-off, all 0s after a US rally
  (rule `gated`, market model `us_rev_g90`, both in src/core/). Walk-forward Jan 2022 – Oct 2026: 13.3 bps/day
  vs 13.0 without the bet (t 10.4; within noise, but it never hurt a year: 14.0/11.1/10.6/13.1/18.7), with
  bigger swings (sd 44 vs 35 bps). On the 21 practice sessions: 0.0057 vs 0.0025 per session.
- `lgbm_res_bag` (LightGBM, average of 5 seeds, on market-adjusted returns;
  beta-neutral 0/1 split; latest US session as input). Walk-forward Jan 2022 – Oct 2026: 13.0 bps/day,
  t 12.7, 97% of months positive. Plan on 11–12.5 forward after the selection haircut. LightGBM beats
  fixed factor composites by ~5 bps (t ≈ 5): the ML adds real value. Reviews: src/methods/README.md.
- Phase 2 replay (`scripts/replay_phase2.py`, daily retraining like `predict_day.py`), Oct 1 – Nov 11,
  27 sessions: lgbm_res_bag 18.8 bps/session, positive on 19 of 27; the other methods 17.5–19.9
  (differences are noise at this length; one session's sd is ~50 bps). Best possible: 194.5 bps/session.
  Per-session table: `outputs/phase2_replay/scores.csv`.
- Leaderboard check (Nov 11): the site has scored the 21 practice sessions 10/12 – 11/11. Its "Always down"
  baseline equals our all-0s score exactly, so the replay is scored like the site. Over those 21 sessions
  lgbm_res_bag averages 0.0025/session (total 0.053), about #26 of 59 teams by average. The leaderboard's
  "總得分" is a total over days, not a per-session score (the best possible average is ~0.021).
  Day by day (`scripts/compare_leaderboard.py`, data in `data/leaderboard/`): on the 16 normal days we match
  the median team (+0.0030); on the 5 big market days (|market move| ≥ 1.5%: 10/22, 11/03, 11/05, 11/06,
  11/09) we average +0.0009 vs +0.0030 (teams with 8+ days: +0.0045). Many teams leaned with the market on
  those days (11/06: 8 teams submitted exactly "all 1s"). We beat 7 of 26 teams with 5+ days on their own days.
  Top 10 teams without their market bets (a day counts as a bet if the score is exactly all 1s / all 0s, or no
  file with 16–37 ones, our own range, can reach it): theirs +0.0038 vs ours +0.0022 per session (87 team-days,
  t −1.7); also dropping the 5 big market days: +0.0029 vs +0.0024 (66 team-days, t −0.8, we win 41%).
  So most of their lead is market bets on big days; on calm days they are only slightly ahead.
- XGBoost / CatBoost replay, same 21 sessions: xgb_res_bag 0.0025, cat_res 0.0029, lgbm_res_bag 0.0025 per
  session (noise at this length; over 2022–2026 CatBoost is 1.9 bps/day worse than LightGBM, XGBoost equal).
  Our team's only Phase 2 upload so far (11/11) was a different model (E4 HuberLightGBM, −0.0106; ours: +0.0023).
- Market bets (`scripts/market_timing.py`, 2022–2026 walk-forward + the 21 sessions): betting the whole
  market every day loses (best 5.8 vs 13.0 bps/day); leaning every day (`tilt`, `ev`) costs 0.4–3 bps.
  Betting the market only on the ~8% most confident days, neutral otherwise (`gated90`), is a wash on average
  (13.3 vs 13.0, within noise; sd 46 vs 35 bps). gated90 with the US-reversal model fired on 4 of the 21
  sessions (right on 11/06: +0.0377 vs −0.0125 neutral) and would have averaged 0.0057/session (total 0.120).
- How good is the ranking (`scripts/ic_report.py`, `outputs/ic/`): daily rank correlation (IC) between our scores
  and the actual returns is 0.105 on average over 2022–2026 (t 16, positive on 68% of days, daily sd 0.22; a
  perfect ranking is 1.0, and 0.05+ is considered strong for daily stock returns); 0.18 on the 21 practice
  sessions. Points follow it closely: stock-picking score ≈ 0.8 × IC × the day's spread of returns (13.3 bps
  predicted vs 13.8 actual; daily correlation 0.89). So a higher IC means more points, with days where stocks
  move far apart counting most. Top-10 minus bottom-10 stocks by score: +45 bps/day. Best possible: 130 bps/day.
- Red-team review by a Fable subagent (Nov 12; `outputs/redteam/fable_review_2026-11-11.md`, scripts
  `scripts/redteam_*.py`): no look-ahead found; the loss function fits the metric (rank losses raise IC but
  lower points). The gated market bet has about zero expected edge (+0.3 bps/day, paired t 0.3) and only
  adds swings; its all-1s leg (after a US sell-off) beats neutral by +28 bps per fire (t 1.6, 47 fires), its
  all-0s leg loses −20 (t −1.4). beta_neutral put only 14 ones on 11/06 (−0.0125); capping the count of 1s at
  [18, 34] scores 13.19 vs 13.03 bps in the backtest (t 1.0, same sd) and 0.061 vs 0.053 on the practice
  sessions. Holiday caveat: on Fri Nov 27 the US input is still Nov 25's (Thanksgiving), so a bet could fire twice.
- Are we using the predictions correctly? Yes (Fable ideation, Nov 12, section 4 of the red-team report,
  `scripts/redteam_decision.py`). With equal weights and a forced 0/1, a prediction's size can only pick a side,
  so every rule is "sort by score, choose where to cut", and the cut location is a market bet. Within a day the
  scores are well scaled (slope of actual on predicted 0.94) and across stocks they match (corr 0.92), so the
  order is informative; the day's average score has no skill on the market (corr −0.08), and its zero point is
  off (scores > 0 on 62% of rows, returns > 0 on 45%; break-even at +6 bps). Rules that use the level or sign
  of the score all scored lower (11.2–12.5 vs 13.19 bps/day, worst days −177 to −222 vs −101 bps).
- Phase 1 upload of `phase1_lgbm_res_bag.csv` (Nov 11) scored 0.0013522874 on the site, exactly the expected
  score: the local scoring matches the site.
- Phase 1 file from the current method: `submissions/phase1/phase1_lgbm_res_bag.csv`, expected 0.001352.
- Factor store (data/factors/): correlation-gated pools; LightGBM on the 10-factor report pool scores
  12.0 vs 13.1 bps on 2024–2026.

## Known limitations (from the Nov 11 code review)
- The universe lists in info.json were fixed in 2026 and all 100 stocks trade since 2020, so backtests
  are conditioned on today's large caps (affects claims about generality, not the Phase 2 estimate).
- Share-based inputs (volume, institutional flows) are not adjusted for stock dividends / splits
  (e.g. 6669's 2.98x ex-rights on 2026-09-02 inflates its volume ratio for ~20 days).
- Capital reductions / par-value changes are only flagged with a warning by the data updater.
- Cached backtest predictions are not tied to a data version: pass `--refit` after data or code changes.
- The zip's Bollinger values for 6223, 8046, 6274 are on a different price base (see data/README.md).
- Phase 1: `submissions/phase1/phase1_lgbm_res.csv` scores 0.0015 (15 bps) over the 84 dates.
  The answer key scores 0.019818, the maximum possible (= mean |r|).
- Comparison of all methods: [src/methods/README.md](src/methods/README.md).

## Requirements and checks
`requirements.txt` (Python 3.13, Anaconda). Before a Phase 2 morning or after changes:
`python tests/test_smoke.py` (no lookahead, Phase 2 pipeline, every method/miner imports).
