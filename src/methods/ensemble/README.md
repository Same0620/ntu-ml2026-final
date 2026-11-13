# ensemble — equal-weight blend of ridge, lightgbm and mlp

**Idea.** Different model families make partly different mistakes; averaging their rankings
should be steadier than any one of them.

- Members: `ens_res` = ridge_res + lgbm_res + mlp_res; `ens_xs` = the `_xs` versions;
  `boost_ens` = lgbm_res_bag + xgb_res_bag + cat_res_bag (three boosting libraries).
- Blend: each member's scores are standardized within each day, averaged with equal weights,
  then rescaled to the members' average spread. Rule: `beta_neutral`.
- Results (Jan 2022 – Oct 2026): `ens_res` 11.9 bps/day (12.1 with latest US session), t ~12,
  95–98% of months positive, highest IC (0.104). Phase 1 file: 13.1 bps.
- `boost_ens`: 13.0 bps/day, t 12.8, 98% of months, IC 0.106 (highest), the same score as
  lgbm_res_bag alone (paired difference ≈ 0): the three boosters agree too closely to help.
- In the backtest the blend is computed from the members' cached predictions (no refit).
- Cost: the sum of the members (~10 s per fit).
