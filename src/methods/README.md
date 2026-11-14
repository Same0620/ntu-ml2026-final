# src/methods/ — one folder per method

A **method** is one complete pipeline: which panel inputs it uses, what it learns, and how its
scores become 0/1. This is the folder to work in; everything else is a fixed toolkit.

```
methods/
├── drift_rank/   baseline, no learning
├── ridge/        ridge_res, ridge_xs
├── lightgbm/     lgbm_res, lgbm_res_bag, lgbm_res_bag_cap, lgbm_res_bag_g90, lgbm_xs   ← Phase 2 default: lgbm_res_bag_cap
├── xgboost/      xgb_res, xgb_res_bag     (same capacity as lightgbm, other library)
├── catboost/     cat_res, cat_res_bag     (symmetric trees)
├── mlp/          mlp_res, mlp_xs
├── ensemble/     ens_res, ens_xs, boost_ens   (blends: ridge+lgbm+mlp; lgbm+xgb+cat bags)
├── factor_lgbm/  flgbm_res(_bag), flgbm_res_report(_bag), flgbm(_bag)_<pool>   (LightGBM on a factor pool)
│                 lgbm_plus_bag, lgbm_plus_report_bag   (120 features + the pool's columns)
├── factor_ridge/ fridge_res, fridge_res_report, fridge_<pool>   (ridge on a factor pool; no seed noise)
└── logreg_v1/    first baseline
```

## The contract (`src/core/method.py`)
```python
from src.core.method import Method, rank_features, training_target

class MyMethod(Method):
    target = "r_res"        # what predict() estimates: "r", "r_rel" or "r_res"
    rule = "beta_neutral"   # how scores become 0/1 (src/core/decisions.py)
    inputs = "features"     # or "factors": train on the factor pool (vintage = "live" / "report")

    def fit(self, train, feats):     # train: panel rows before the prediction period
        d, y = training_target(train, self.target)
        ...                          # feats: every usable input column; use any subset
        return self

    def predict(self, test, feats):  # one score per row; higher = more likely up
        return ...

VARIANTS = {"my_method": MyMethod}   # name -> factory; add entries for variants
```
`__init__.py` in the folder is one line: `from .method import VARIANTS`.
A method never reads files or touches `data/`; the scripts hand it panel rows.

## Results (monthly walk-forward, Jan 2022 – Oct 2026, 58 months, each with its own rule)
Score in bps/day (1 bp = 0.0001 of the file score). IC = average daily rank correlation.

| Method | bps | t-stat | months > 0 | IC | Jun–Aug 2026 |
|---|---|---|---|---|---|
| all 0s / all 1s | ±3.3 | ±1.5 | 62% / 38% | – | −5.5 / +5.5 |
| drift_rank | 7.2 | 6.3 | 78% | 0.074 | 5.4 |
| logreg_v1 | 7.3 | 4.0 | 71% | 0.081 | −3.6 |
| ridge_xs / ridge_res | 10.2 / 10.3 | 9.5 / 10.5 | 88% / 93% | 0.093 / 0.090 | 16.9 / 14.1 |
| mlp_xs / mlp_res | 10.1 / 10.4 | 9.0 / 9.6 | 93% / 93% | 0.100 / 0.098 | 17.2 / 14.0 |
| lgbm_xs / lgbm_res | 11.7 / 12.3 | 11.5 / 12.2 | 98% / 98% | 0.100 / 0.098 | 11.4 / 11.2 |
| ens_xs / ens_res | 11.1 / 11.9 | 10.4 / 11.8 | 93% / 95% | 0.104 / 0.101 | 13.5 / 15.1 |

With the latest US session as input (`fresh_us`, now the default in scripts):

| Method | bps | t-stat | months > 0 | IC |
|---|---|---|---|---|
| ridge_res | 9.9 | 9.9 | 90% | 0.092 |
| mlp_res | 10.8 | 10.1 | 95% | 0.099 |
| lgbm_res (seed 0 only) | 13.2 | 13.0 | 98% | 0.103 |
| **lgbm_res_bag** (5 seeds) | **13.0** | **12.7** | **97%** | **0.105** |
| lgbm_res_bag_cap (same scores, 1s kept within 18–34; Phase 2 default) | 13.2 | 12.8 | 97% | 0.105 |
| lgbm_res_bag_g90 (same + market bet on big-US-move nights; dropped) | 13.3 | 10.4 | — | 0.105 |
| xgb_res / xgb_res_bag | 12.7 / 12.7 | 12.6 / 12.6 | 98% / 97% | 0.101 / 0.104 |
| cat_res / cat_res_bag | 11.1 / 11.6 | 10.7 / 11.2 | 95% / 93% | 0.100 / 0.103 |
| boost_ens (lgbm + xgb + cat bags) | 13.0 | 12.8 | 98% | 0.106 |
| ens_res | 12.1 | 12.1 | 98% | 0.104 |

Boosting libraries, paired daily against `lgbm_res_bag` (Newey-West t): XGBoost −0.4 bps (t −1.0,
no detectable difference), CatBoost −1.4 bps (t −2.1, worse in 2022–25, level in 2026), blending all three
±0.0. Daily scores correlate 0.92 (LightGBM–XGBoost) and 0.83 (LightGBM–CatBoost), so the
boosters mostly make the same bets and averaging them adds little. LightGBM stays the default
because it is at least as good and the fastest of the three to bag.

Factor pool vs hand-coded inputs, Jan 2024 – Oct 2026 (34 months; the report pool was chosen on
2020–2023 data, so these months are out of sample for it):

| Method | inputs | bps | t-stat | months > 0 | IC |
|---|---|---|---|---|---|
| ridge_res | ~50 ranks | 10.3 | 7.6 | 88% | 0.090 |
| fridge_res_report | official pool, 18 factors (stock-factor ranks) | 10.3 | 7.8 | 85% | 0.094 |
| flgbm_bag_report_h2h_base | hand pool, 10 factors (16 columns), 5 seeds | 11.3 | 8.4 | 94% | 0.084 |
| flgbm_res_report_bag | official pool, 18 factors (30 columns), 5 seeds | 12.6 | 9.7 | 94% | 0.099 |
| lgbm_res_bag | 120 | 13.1 | 9.0 | 94% | 0.099 |
| lgbm_plus_report_bag | 120 + official pool (150) | 13.6 | 9.3 | 94% | 0.104 |
| lgbm_res (seed 0) | 120 | 13.5 | 9.3 | 97% | 0.099 |

Paired against `lgbm_res_bag`: pool only −0.5 (t −0.5), features + pool +0.5 (t 0.6), so neither is
distinguishable from the default. (The older single-seed `flgbm_res_report`, 12.0 on the hand pool, was
partly seed luck: its 5-seed bag scores 11.3.)

Full tables (every rule, by year): `outputs/backtests/fresh_us/results.csv` (2022-01..2026-10),
`results_2024-01_2026-10.csv`, `results_2026-01_2026-10.csv`.

## Caveats from the red-team review (Nov 11)
- **Seed noise.** `lgbm_res` uses LightGBM `random_state=0`, the luckiest of 4 seeds: single-seed runs
  average **12.5 ± 0.5** bps (11.8 without fresh US). Averaging 5 seeds' predictions (`lgbm_res_bag`)
  gives 13.0 with no seed lottery, so it is the Phase 2 default. Differences under ~1 bp between the
  top methods (lgbm_res_bag, lgbm_res, ens_res, lgbm without fresh US) are noise.
- **Selection.** The winner was picked on the same backtest; a CSCV test (64 configurations) puts the
  probability of backtest overfitting at 0.12 and the expected haircut at ~1.5 bps: plan on 11–12.5 bps.
- **What is solid.** LightGBM beats fixed, unfitted factor composites by 4.6–6.5 bps (t ≈ 5) in both
  2022–23 and 2024–26, and beats ridge (+3.3, t 4.0), mlp (+2.5, t 2.8), drift_rank (+6.0, t 5.0).
- **Sept–Oct 2026** (+27 / +34 bps) is not clean validation: those months were used to choose fresh US,
  and the whole factor family had an unusually good spell.
Regenerate: `python scripts/backtest.py` (add `--no-fresh-us` for the first table).

## Findings that shaped these methods
- **Bet on stocks, not the market.** The day's market move (std ≈ 80 bps) is hard to predict;
  ranking stocks against each other is stable. `beta_neutral` removes the market bet that ranking
  alone leaves in (calm stocks lag on up days).
- **`_res` targets** (return minus beta × market) beat `_xs` targets (return minus market) slightly
  and more consistently.
- **The strongest factors:** long-run intraday vs overnight tendencies and institutional flows
  (ridge ablation: −0.022 IC without the first, −2.1 bps without the second).
- **Big US moves partially reverse during Taiwan's session.** The correlation is −0.12 overall and
  negative every year, but it comes from the largest US days (without the top 5% it is −0.01) and is
  insignificant in 2023–24. Adding it to LightGBM: neutral to +0.5 bp.

## Training breadth: 50 vs 100 stocks (Nov 12, `scripts/breadth_test.py`)
`lgbm_res_bag`, monthly walk-forward predicting the 50 scored stocks, 2022-01..2023-12 (the
2024+ test window not used). Trained on the 50 only: 11.6 bps/day, IC 0.106. Trained on all 100
(the usual setup): 12.9, IC 0.114. Difference +1.3 bps (NW t 1.5), IC +0.008 (t 1.6); IC higher
in both years (+0.012 / +0.004), bps gain all in 2022 (+2.7 / −0.1). Pre-set verdict: unclear
(rule: IC t ≥ 2 and bps > 0 = "breadth helps"). It leans towards more training stocks helping.

**100 vs 600 stocks (Nov 15, `scripts/breadth_test.py --wide`).** Our 100 plus the 500 most-traded
other common stocks of 2020–21 (`scripts/build_wide.py`; their rows only on liquid days, ranks and
targets anchored to our 100; price files validated against the zip, `src/data_sources/wide.py`).
Same method and months. Trained on 600: 10.5 bps/day, IC 0.101, against 12.9 and 0.114 on our 100:
**−2.4 bps (t −2.2), IC −0.013 (t −2.0)**, worse in both years (−1.3 / −3.6 bps). Pre-set verdict:
unclear (the IC t is just short of 2), but the direction is clearly negative. Likely reason: the
extra stocks are smaller (median daily value 25M–2.5B TWD) with different intraday behaviour, and the
model fits them at the expense of the large caps it is scored on. Not adopted. Untested ideas (each
a new trial): weight our 100 higher, a "core / extra" indicator feature, or only the ~100 most liquid
extra stocks.
