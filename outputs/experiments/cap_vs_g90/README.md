# cap vs g90 for the Phase 2 file (Nov 12)

`evaluate.py` (run from the repo root) scores four setups on the same days. Outputs: summary.csv,
windows29.csv, backtest_daily.csv, replay_daily.csv.

- cap: lgbm_res_bag, rule beta_neutral_cap (18-34 ones), never a market bet (current predict_day default)
- g90: lgbm_res_bag_g90, all 1s / all 0s on the ~8% biggest Nasdaq nights, else beta_neutral
- g90+cap: g90's bets, cap on the other days
- ones-only: cap, plus only g90's all-1s bet (after a big US sell-off)

| | cap | g90 | g90+cap | ones-only |
|---|---|---|---|---|
| Backtest 2022-01..2026-10, bps/day | 13.19 | 13.32 | 13.52 | 14.29 |
| vs cap (NW t) | | +0.14 (0.14) | +0.34 (0.34) | +1.10 (1.54) |
| Daily sd / worst day, bps | 35 / -101 | 44 / -270 | 44 / -270 | 42 / -270 |
| Replay Oct 12..Nov 12 (22 sessions), bps/day | 29.4 | 56.3 | 56.6 | 55.6 |
| 29-session total: mean / sd | 0.037 / 0.017 | 0.037 / 0.023 | 0.038 / 0.023 | 0.040 / 0.020 |
| P(29-session total < 0) | 0.6% | 5.1% | 4.4% | 2.4% |
| P(beats cap / loses to cap) over 29 sessions | | 50% / 39% | 41% / 24% | 41% / 8% |
| Practice rank by total (missing days = all 0s) | #8 of 64 | #2 | #2 | #2 |

Bet legs in the backtest: all-1s bets 46 days, right 70%, +41 bps per bet day (cap +13 on those days);
all-0s bets 46 days, right 50%, +8 (cap +27). Holdout 2020-21 (no earlier study used it), fixed rule
|Nasdaq| >= 2%: all 1s right 66%, +19 bps (t 0.75); all 0s right 54%, +14 (t 0.72). So the
asymmetry is weaker out of sample; the all-1s side has been right 63-70% in every period.

Reading: expected scores are equal within noise; the setups differ in risk. The practice gap
(cap #8 vs g90 #2) is almost all 11/06 (+377 vs -52).
