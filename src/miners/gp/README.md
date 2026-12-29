# gp — genetic programming over the operator set

Evolves formula trees (`miner.py`) from scale-free building blocks: previous-day returns, gap and
range; volume, trade and institutional-flow ratios; holding change; normalized indicators; last
night's US moves (Nasdaq, SOX, S&P 500, VIX, NVIDIA), futures positioning and the market average.
No raw price or volume levels (they act as a stock identity).

- Operators: neg, abs, sign, slog, cs_rank, cs_zscore, ind_demean; ts_mean, ts_std, ts_sum, ts_rank,
  ts_zscore, delta, decay_linear, ts_min, ts_max (windows 3–250); + − × ÷; ts_corr, ts_beta.
- Fitness (mining period only): the gate's incremental-IC t-stat vs `r_res` after removing the 5
  nearest pool factors and the fixed effect, minus 0.05 per node above 10 (`store.quick_fitness`).
- Search: population 200, tournament 3, crossover 0.7 (the defaults of `miner.py`, used in the official runs), mutation (subtree, window, operator, hoist),
  4 elites, 10% new random trees, depth ≤ 3, ≤ 20 nodes; formulas with identical values count once. `--budget` = number of
  formulas evaluated (default 1,500 ≈ 10 min).
- Output: the best 40 with fitness ≥ 3.0. Every evaluated formula is counted (`mining_runs.csv`),
  so the admission bar rises with the search size (about 4.3 after 1,500 formulas).

Run: `python scripts/mine.py gp --vintage report --budget 1500` (add `--dry-run` to preview).
