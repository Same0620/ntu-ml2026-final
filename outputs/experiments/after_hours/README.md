# News known before 09:00: US after-hours moves + the Taiwan open (Nov 12)

Idea (prompted by 2026-11-12: Nvidia CEO reports after the US close, NVDA -8.3% after hours,
Taiwan opened flat and fell 2.43% open->close): on big-news nights, override the model with a
market call, fully or only for the exposed (higher-beta) half, using news priced by US after-hours
trading (Nasdaq futures NQ=F, TSM ADR, NVDA) and the Taiwan open (pre-open trial prices / futures
at 08:45-08:55; the backtest uses the actual open as a best case).

Signal = move from the US cash close to 08:50 Taiwan time. Data: Yahoo hourly bars with pre/post
market, Jan 2024 (NQ=F Jun 2024) to Nov 12, 2026 (`fetch.py`, saved in data/). Run from the repo root:
`ah_test.py` (descriptive; writes data/ah_table.csv), `ah_oos.py`, `ah_overlay.py`.

| Check | Result |
|---|---|
| Does the open price the after-hours move? | yes: corr with the gap +0.42 (NQ=F), +0.26 (TSM, NVDA) |
| After-hours move alone vs open->close | corr +0.00 / +0.06 / +0.03; OOS bets on the biggest 10%: NQ -3, TSM +24 (t 1.6), NVDA +12 bps per bet day |
| After-hours move not matched by the open (OOS, fixed on 2024) | TSM +28 bps/bet day (t 2.1), NVDA +20 (t 1.6), NQ +14 (t 1.1); gap fade alone +24 (t 1.8): mostly the open overshooting |
| Overlay on lgbm_res_bag, 2025-01..2026-11-12 (model 13.4 bps/day) | all-in on signal days: +1.8 to +3.4 bps/day (t 0.9-1.2); exposed half only: +0.2 to +1.6 (t 0.1-1.3); without Nov 2026 about half of that |
| The 14 earlier nights with NVDA >= 4% or TSM >= 2.5% after hours | Taiwan open->close went the same way 7 of 14 (-14 bps per bet day); 2024-08-29 (NVDA -7.3% on earnings) opened -0.9% and rose 0.7% |

Decision: no news / pre-open override. Big after-hours news is mostly priced at the open; what is
left is close to a coin flip, and the best overlay is not distinguishable from zero. It would also
need a last-minute upload at ~08:55 with an estimated open.
