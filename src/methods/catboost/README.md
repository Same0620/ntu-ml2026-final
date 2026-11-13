# catboost — CatBoost symmetric trees (comparison with lightgbm)

**Idea.** CatBoost uses *symmetric* (oblivious) trees: every node at a given depth splits on the
same input and threshold. That is a strong built-in regularizer, often good on small or noisy
data. All our inputs are numeric, so CatBoost's categorical handling plays no role.

- Inputs: every panel input (same as `lightgbm/`).
- Model: `catboost.CatBoostRegressor` (RMSE) on the target clipped at 0.5% / 99.5%:
  `iterations 300, learning_rate 0.03, depth 4 (16 leaves), l2_leaf_reg 10, rsm 0.5 (column
  sampling), bootstrap Bernoulli with subsample 0.7, thread_count 4`.
  Not matched: a minimum leaf size (CatBoost only supports it for non-symmetric trees).
- Variants: `cat_res` (target `r_res`, seed 0), `cat_res_bag` (5 seeds averaged). Rule: `beta_neutral`.
- Results (monthly walk-forward, Jan 2022 – Oct 2026, latest US session as input):

| | bps/day | t | months > 0 | IC | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| cat_res | 11.1 | 10.7 | 95% | 0.100 | 11.7 | 10.2 | 10.6 | 7.5 | 16.5 |
| cat_res_bag | 11.6 | 11.2 | 93% | 0.103 | 13.1 | 10.2 | 10.5 | 7.3 | 18.1 |
| lgbm_res_bag (reference) | 13.0 | 12.7 | 97% | 0.105 | 14.6 | 11.2 | 11.8 | 10.5 | 18.0 |

- Paired against `lgbm_res_bag`: −1.40 bps/day, Newey-West t −2.11; worse in 2022–2025 (most in
  2025) and level in 2026. Its IC is almost as high (0.103), so it ranks stocks nearly as well on average but places
  fewer of the high-return bets correctly. Daily scores correlate 0.83 with LightGBM's (the most
  different of the three boosters).
- Not tuned: a deeper tree or more iterations might close part of the gap; we didn't search, so
  the comparison stays fair to the untuned LightGBM.
- Cost: ~6 s per fit on CPU (~30 s for the bag).

Reference: L. Prokhorenkova et al. (2018), "CatBoost: unbiased boosting with categorical
features", *NeurIPS 31*.
