# Would knowing today's opening prices help? (Nov 12)

Question: Phase 2 files are due 09:00 and only the last upload before then counts, so a file could
be re-uploaded at ~08:57 using TWSE pre-open trial-matching prices (試撮, 08:30-09:00), which preview
the opening auction. Is that worth building?

Test: the actual adjusted open stands in for the trial-matching price (best case: trial prices are
not archived, and the real open also carries bid-ask bounce that inflates reversal). Gap =
open_t / close_{t-1} - 1. Run from the repo root: `python outputs/experiments/opening_gap/gap_test.py`,
`python outputs/experiments/opening_gap/gap_add.py`.

| Question | Result |
|---|---|
| Market: does the day's average gap predict the day's open->close? | corr -0.06 (2020-22), -0.02 (2023-24), -0.14 (2025-26); fade-the-gap market bet +1.5 bps on bet days |
| Stocks: does a stock's own gap (vs the day's average) rank its open->close? | yes, reversal: daily IC -0.093 / -0.072 / -0.073 (NW t -11 / -7 / -6); a gap-only file +8.4 bps/day (2020-26) |
| Added to lgbm_res_bag (fresh US, beta_neutral; weight 0.5 chosen on 2022-23), test 2024-01..2026-10 | IC 0.0985 -> 0.112, but score 13.1 -> 12.9 bps/day (gain -0.3, t -0.4); mlp_res +0.4 (t +0.5) |
| Why no points from a better IC | the gap works mostly on stocks that barely move (IC 0.070 on below-median moves vs 0.050 on large ones); points are weighted by the size of the move |

Decision: no pre-open re-upload pipeline. Nov 12 itself (Nvidia CEO reports after the US close,
NVDA -7% after hours) opened flat (+0.10%) and fell 2.43% open->close, so the open did not price the
news that day; Nov 6 opened -7.25% and rose 3.77%. Single days point both ways; the systematic test
says the open absorbs most of what is known by 09:00.
