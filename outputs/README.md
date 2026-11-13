# outputs/ — generated results (safe to delete; scripts recreate them)

```
outputs/
├── backtests/
│   ├── fresh_us/   panel includes the latest US session (default)
│   │   ├── <method>.pkl   walk-forward predictions: date, sid, r, y, beta_mkt_250, s (score), month
│   │   └── results.csv    last backtest table (one row per method × rule)
│   └── base/       same, panel without the latest US session (--no-fresh-us)
├── phase2_replay/   scripts/replay_phase2.py: past Phase 2 sessions, daily retraining
│   ├── scores.csv        one row per session: each method's score, best possible, all 1s / all 0s
│   └── predictions.csv   one row per (session, method, stock): r, score s, 0/1
├── leaderboard/     scripts/compare_leaderboard.py: daily.csv (where we'd rank each session), teams.csv,
│                    top_team_days.csv (each top-team day: all_in / tilted / neutral_ok), top_teams_clean.csv
├── market_timing/   scripts/market_timing.py: timing.csv, gates.csv (market models), strategies.csv, daily.csv
├── ic/            scripts/ic_report.py: summary.csv (IC and points by method/year), daily.csv
├── redteam/       fable_review_2026-11-11.md: independent review of the method (scripts/redteam_*.py)
└── logs/           logs of long runs (data backfill, validation, backtests)
```
- `scripts/backtest.py` reuses a `<method>.pkl` when it covers the requested months; pass
  `--refit` after changing a method's code, or delete the file.
- Read predictions in Python: `pd.read_pickle("outputs/backtests/fresh_us/lgbm_res.pkl")`.
- `results.csv` holds only the methods of the last run; rerun `python scripts/backtest.py` for all.
