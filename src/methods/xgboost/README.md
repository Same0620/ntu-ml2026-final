# xgboost — XGBoost trees (comparison with lightgbm)

**Idea.** Same job as `lightgbm/`, different boosting library: XGBoost grows trees level by level
(depth-limited) where LightGBM grows them leaf by leaf. Settings are matched to `lgbm_res` so the
comparison is about the library, not the capacity.

- Inputs: every panel input (same as `lightgbm/`).
- Model: `xgboost.XGBRegressor` on the target clipped at 0.5% / 99.5%:
  `n_estimators 300, learning_rate 0.03, max_depth 4 (≈ 15 leaves), min_child_weight 1000
  (≈ min_child_samples 1000 for squared error), subsample 0.7, colsample_bytree 0.5,
  reg_lambda 10, tree_method hist, device cpu, n_jobs 8`.
- Variants: `xgb_res` (target `r_res`, seed 0), `xgb_res_bag` (5 seeds averaged). Rule: `beta_neutral`.
- Results (monthly walk-forward, Jan 2022 – Oct 2026, latest US session as input):

| | bps/day | t | months > 0 | IC | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| xgb_res | 12.7 | 12.6 | 98% | 0.101 | 13.6 | 10.8 | 12.4 | 10.0 | 17.6 |
| xgb_res_bag | 12.7 | 12.6 | 97% | 0.104 | 13.9 | 11.4 | 11.5 | 10.3 | 17.1 |
| lgbm_res_bag (reference) | 13.0 | 12.7 | 97% | 0.105 | 14.6 | 11.2 | 11.8 | 10.5 | 18.0 |

- Paired against `lgbm_res_bag` (same days): −0.36 bps/day, Newey-West t −0.99, so no detectable
  difference. Daily scores correlate 0.92 with LightGBM's: mostly the same bets.
- Cost: ~3 s per fit on CPU (~15 s for the bag). The GPU (`device cuda`) was slower here (~50 s): the data is small
  and the transfer dominates.

Reference: T. Chen and C. Guestrin (2016), "XGBoost: A scalable tree boosting system", *KDD*.
