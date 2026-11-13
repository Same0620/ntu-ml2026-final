# lightgbm — gradient-boosted trees (Phase 1 file: `lgbm_res_bag`; Phase 2 default: `lgbm_res_bag_cap`)

**Idea.** Trees combine factors non-linearly and pick up interactions, e.g. high-beta stocks
reacting differently after a strong US night.

- Inputs: every panel input (raw factors, their ranks, market-wide inputs).
- Model: `lightgbm.LGBMRegressor`, squared error on the target clipped at 0.5% / 99.5%:
  `learning_rate 0.03, n_estimators 300, num_leaves 15, min_child_samples 1000,
  subsample 0.7, colsample_bytree 0.5, reg_lambda 10, random_state 0`.
- Variants: `lgbm_res` (target `r_res`, seed 0), **`lgbm_res_bag`** (same, average of 5 models with seeds
  0–4), `lgbm_xs` (target `r_rel`). Rule: `beta_neutral`.
- **`lgbm_res_bag_cap`** (Phase 2 default): the same 5-seed scores; rule `beta_neutral_cap` (count of 1s kept
  within 18–34). 13.19 bps/day vs 13.03, same sd; on 11/06 it would have lost 0.0052 instead of 0.0125.
- `lgbm_res_bag_g90` (dropped: about zero edge, more swings): the same 5-seed scores; rule `gated` with market model
  `us_rev_g90`. On the ~10% of nights with the biggest Nasdaq moves (|move| ≥ ~2%) it bets the whole
  market against the US move (all 1s after a sell-off, all 0s after a rally), otherwise beta_neutral.
  13.3 bps/day vs 13.0 (within noise; every year ≥ the plain bag), sd 44 vs 35 bps. Evidence:
  `scripts/market_timing.py`, `outputs/market_timing/`.
- Results (Jan 2022 – Oct 2026): `lgbm_res_bag` 13.0 bps/day, t 12.7, 97% of months positive, IC 0.105.
  Seed 0 alone: 13.2 (the luckiest of 4 seeds; single seeds average 12.5 ± 0.5). The latest-US-session
  inputs add about +0.5 bp (not significant). Plan on 11–12.5 forward after the selection haircut.
  Phase 1 file (`lgbm_res`): 15.0 bps over 84 dates. Sept–Oct 2026 was an unusually good spell for every
  method; don't treat it as validation.
- Size check (quarterly refits): 150 trees / 7 leaves ≈ same; 600 trees / 31 leaves overfits
  (9.9 vs 11.4 bps).
- Gain importance is spread out; the top input is only 2.5% of total gain (last night's S&P move,
  then the recent opening gap, 20-day gap mean, VIX change, range, Bollinger position, trust flows).
- Cost: ~5 s per fit on CPU (~25 s for the 5-seed bag).

Reference: G. Ke et al. (2017), "LightGBM: A highly efficient gradient boosting decision tree",
*NeurIPS 30*.
