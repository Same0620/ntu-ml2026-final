# scripts/ — the commands you run

Run from anywhere, e.g. `python scripts/backtest.py --help`. Each script imports `_setup.py`
first, which makes `import src...` work.

Every script has `--help`. Grouped by what you use it for:

### Daily and submissions (what most of the team needs)
| Script | What it does | Typical use |
|---|---|---|
| `unpack_course_zip.py` | First step after cloning: course zip -> `data/original/` | `python scripts/unpack_course_zip.py` |
| `update_data.py` | Brings `data/live/` up to date from public sources | `python scripts/update_data.py` |
| `predict_day.py` | Phase 2 file for one session (updates data first) | `python scripts/predict_day.py <template.csv>` |
| `make_phase1.py` | Phase 1 file (50 × 84) with one method, retrained each month | `python scripts/make_phase1.py --method lgbm_res` |
| `list_methods.py` | Lists every method found in `src/methods/` (name, folder, target, rule) | `python scripts/list_methods.py` |

### Evaluating methods
| Script | What it does | Typical use |
|---|---|---|
| `backtest.py` | Monthly walk-forward test of methods; every decision rule; saves results | `python scripts/backtest.py lgbm_res ridge_res` |
| `replay_phase2.py` | Scores methods on past sessions as `predict_day.py` would have run them (daily retraining) | `python scripts/replay_phase2.py lgbm_res_bag ridge_res` |
| `ic_report.py` | How well scores rank the actual returns (daily IC) and how that turns into points | `python scripts/ic_report.py` |
| `market_timing.py` | Can the day's market move be predicted, and what would market bets have scored? | `python scripts/market_timing.py` |
| `compare_leaderboard.py` | Our replay vs every team's daily score (needs `data/leaderboard/state_*.json`, local only) | `python scripts/compare_leaderboard.py` |
| `leaderboard_clean.py` | The same against all teams with market bets removed (all-1s / all-0s and provably tilted days; optionally big market days) | `python scripts/leaderboard_clean.py --method lgbm_res_bag` |

### Factor mining and factor research
| Script | What it does | Typical use |
|---|---|---|
| `mine.py` | Runs a factor miner; proposals go through the admission gate into a pool | `python scripts/mine.py hand --vintage report` |
| `factors.py` | Lists / shows / tries factors; rebuilds value files | `python scripts/factors.py try "<formula>"` |
| `mine_loop.py` | Background mining, one `mine.py` round after another: GP on the CPU, Phoenix only when the GPU is idle; pauses 05:00–09:30 and when memory is short; stop by creating `outputs/mining/STOP` | `python scripts/mine_loop.py --pools report_x live_x` |
| `compare_miners.py` | Head-to-head of miners in separate pools, metrics on 2024–26 | `python scripts/compare_miners.py report --exp h2h` |
| `expand_pools.py` | Replays every miner's past candidates into copies of the report pool under looser admission rules (experiment; data/factors/README.md) | `python scripts/expand_pools.py build loose` |
| `control_scores.py` | Out-of-sample scores of a model (cross-fitted in the mining years, walk-forward after) as a factor pool's "control": the gate then measures what factors add beyond that model | `python scripts/control_scores.py lgbm_res_bag --pool report_resid --through 2026-10` |
| `residual_check.py` | Pre-registered checks: is there information beyond the model? (E1 calibration on redundant columns, E2 composite gate on 2023) | `python scripts/residual_check.py --pool report_resid` |
| `factor_diagnostic.py` | Year-by-year IC of factor sets: standalone, beyond the fixed effect, beyond the control model | `python scripts/factor_diagnostic.py --pool report_resid` |

### More data (new exchange datasets, more stocks)
| Script | What it does | Typical use |
|---|---|---|
| `backfill_extra.py` | Downloads the extra exchange datasets (day trading, margin, lending, gross flows, closing book, valuation) from 2020; `parse` writes `data/live/extra/` | `python scripts/backfill_extra.py twse` |
| `newdata_check.py` | Integrity checks of the new fields F0041–F0079, then the pre-registered test: information beyond the model? | `python scripts/newdata_check.py integrity` |
| `build_wide.py` | Wider training universe: price files for ~500 more stocks in `data/wide/` | `python scripts/build_wide.py` |
| `breadth_test.py` | Does training on more stocks help the 50 scored ones? (50 vs 100; `--wide`: 100 vs 600) | `python scripts/breadth_test.py --wide` |

### Red-team checks (independent review, Nov 11–12; findings in `outputs/redteam/fable_review_2026-11-11.md`)
| Script | Question it answers |
|---|---|
| `redteam_ic.py` | IC vs score, split rules, market sensitivity |
| `redteam_decision.py` | Are the predictions turned into 0/1 correctly? |
| `redteam_count.py` | Are extreme counts of 1s a hidden market bet? |
| `redteam_market.py` | Is the gated US-reversal market bet an edge? |
| `redteam_objectives.py` | Is squared-error regression the right training objective for this score? |
| `redteam_misc.py` | Up/down asymmetry, one-sided gate, leaderboard spread |

### Helpers (imported by the others)
| Script | What it does |
|---|---|
| `_setup.py` | Makes `import src...` work from any folder |
| `_memwait.py` | Blocks until enough memory can be committed (used by long jobs): `python scripts/_memwait.py 6` |

## update_data.py
- no flags: through the latest complete trading day (today after ~17:00, else yesterday)
- `--end YYYY-MM-DD`, `--offline` (cached files only), `--validate` (rebuild Aug 2026 and compare with the zip)

## backtest.py
- positional: method names (default: all)
- `--refit` recompute those methods instead of using cached predictions (**needed after editing a method**)
- `--no-fresh-us` panel without the latest US session (results under `outputs/backtests/base/`)
- `--start YYYY-MM` (default 2022-01), `--through YYYY-MM` (default: last complete month)
- Prints one row per (method, rule); `*` marks the method's own rule. IC per method at the end.

## make_phase1.py
- `--method` (default `lgbm_res`), `--rule` / `--market` to override, `--no-fresh-us`, `--out`
- Output: `submissions/phase1/phase1_<method>.csv`, checked against `course/sample_submission.csv`;
  prints the walk-forward score on dates whose outcomes are known.

## mine.py
- positional: one or more miners (`--list` shows them), admitted together as one frozen batch;
  `--vintage live|report|<vintage>_<experiment>`; `--budget N`; `--dry-run` (search size is still
  recorded); `--set FIELD=VALUE ...` admission rules; `--param KEY=VALUE ...` miner settings (e.g. seed)
- Scores all proposals against the pool, ranks them, admits greedily, prints every decision, saves
  `data/factors/<vintage>/registry.csv`, `mining_log.csv` and value files.

## factors.py
- `list [--all] [--vintage v]`, `show F0101`, `try "<formula>"` (metrics, closest pool factors and the
  gate's decision; nothing saved; accepts `--set`), `build` (refresh value files and metrics).

## predict_day.py
- positional: the session's `sample_submission.csv` from the competition site
- `--method` (default `lgbm_res_bag_cap_up`), `--rule`, `--market`, `--no-fetch`, `--no-fresh-us`,
  `--out path.csv` (a test run: writes there, no log entry)
- The default prints `market bet (us_rev_g90): ALL 1s` or `none`, last night's Nasdaq move and the trigger; it bets
  only after a big US sell-off (on a big US rally it says so and keeps the capped stock-picking file).
- With `--method lgbm_res_bag_g90` (not the default) it prints `market bet (us_rev_g90): ALL 1s / ALL 0s / none`, last night's
  Nasdaq move and the trigger (|move| ≥ ~2%). On a bet day the whole file is 1s or 0s; that is intended.
- If a download fails it warns and continues with the data on disk. It then **stops** when yesterday's
  Taiwan data is missing, last night's US session is missing (NYSE holidays are known), or the
  calendar can't be checked. `--allow-stale` submits anyway (better than missing a graded day).
- Output: `submissions/phase2/phase2_<date>.csv` (written atomically; if that file is open in Excel it
  writes `phase2_<date>_<HHMMSS>.csv` and says so) + a line in `submissions/phase2/log.csv`.
- Run after ~05:30 Taiwan time so last night's US close is included.

## replay_phase2.py
- positional: method names (default `lgbm_res_bag`); `--start YYYY-MM-DD` (default 2026-10-01),
  `--end` (default: last day with data), `--no-fresh-us`
- For each past trading day: train a fresh copy on all rows before it, predict the 50 stocks with the
  method's own rule, score against what happened. Same procedure as `predict_day.py`, so the numbers
  are comparable with the Phase 2 leaderboard. Ensemble members are fitted once per day and shared.
- Output: `outputs/phase2_replay/scores.csv` (per day: each method, `best` = mean |r| = the maximum
  possible, `all_1`, `all_0`) and `predictions.csv` (per day, method, stock: r, score, 0/1).
- Run `update_data.py` first to include the latest day. Nothing is cached: every day is refitted
  (~40 s/day for the six methods lgbm_res_bag, lgbm_res, ens_res, ridge_res, mlp_res, drift_rank).
