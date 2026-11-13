# factor_lgbm — LightGBM on the factor pool

**Idea.** Same model and settings as `lightgbm`, but trained on the correlation-gated factor pool
(data/factors/) instead of the ~120 hand-coded inputs, so a comparison isolates the inputs.

- Inputs: every pool factor + its daily rank (per-stock factors). `inputs = "factors"`.
- Variants: `flgbm_res` (live pool: mined 2020–2023; Phase 1/2), `flgbm_res_report` (report pool:
  mined 2020–2022, validated 2023; backtests from 2024 are out of sample). Target `r_res`,
  rule `beta_neutral`.
- Result, Jan 2024 – Oct 2026 (34 months, clean for the report pool): `flgbm_res_report`
  12.0 bps/day, t 8.9, 91% of months positive, IC 0.083, with 16 inputs. `lgbm_res_bag` on the same
  months: 13.1 (its design was chosen on these years, so it is favoured).
- **Seed noise.** On one pool, seed 0 and seed 1 differ by 1.8 bps/day (NW t 2.8) over these
  34 months, so the 12.0 above is partly seed luck. The 5-seed bag of the h2h base pool scores
  11.3, against 12.0 for seed 0. Compare pools with the `_bag` variants (5 seeds, predictions
  averaged) and with `factor_ridge` (no seed).
- Variants for experiment pools: `flgbm_<pool>` (seed 0) and `flgbm_bag_<pool>` (5 seeds).
- **`lgbm_plus_bag` / `lgbm_plus_report_bag`**: `lgbm_res_bag`'s 120 hand-coded inputs plus the
  live / report pool's columns (`inputs = "both"`, `core/panels.py`).
- Official pools (Nov 11, 18 factors), report pool 2024-01..2026-10: `flgbm_res_report_bag` 12.6
  bps/day (IC 0.099) vs `lgbm_res_bag` 13.1 (−0.5, t −0.5); `lgbm_plus_report_bag` 13.6 (IC 0.104;
  +0.5 over `lgbm_res_bag`, t 0.6). Live pool, 2026 only: `lgbm_plus_bag` 17.2 vs 18.0 (t −0.5).
  The mined pool matches the hand-coded inputs with ~30 columns instead of 120, but adds
  nothing measurable on top of them.
- Use: the baseline that mined factors (GP, TPE) must improve on.

## Why more factors didn't help LightGBM (Nov 12 diagnostics, report pool, 2024-01..2026-10, 5-seed bags)
| comparison | bps/day difference (NW t) |
|---|---|
| official pool + 27 Phoenix factors (internship-style rule) vs official pool | −1.25 (−1.5) |
| official pool + 27 **pure-noise** factors (`flgbm_placebo27_report_bag`) vs official pool | −0.88 (−1.3), negative every year |
| + 27 Phoenix vs + 27 noise (same column count) | −0.37 (−0.4) |
| every column in every tree (`colsample 1.0`) vs half: Phoenix pool / official pool | +0.53 (1.1) / +0.11 (0.3) |
| ridge on the same pools: + 27 Phoenix vs official | **+1.22 (1.7)** |
| blend 0.75 `lgbm_res_bag` + 0.25 ridge on the Phoenix pool vs `lgbm_res_bag` | +0.51 (1.0) |

- Extra columns cost LightGBM ~0.9 bps whatever they contain: each one adds chances to split on
  noise (the target is ~99% noise) and, with half the columns per tree, takes splits from the
  strong inputs. That explains most of the drop.
- The Phoenix factors are not near-copies of the pool (mean |ρ| 0.20 with the fixed effect,
  0.32 with the nearest official factor). Ridge gains from them; trees don't. Many weak,
  roughly linear signals are what a linear model aggregates well and a 300-tree / 15-leaf model
  with 1,000-row leaves aggregates poorly.
- None of these gains is significant, and the test years have now been used for many
  comparisons, so treat +0.5 bps as "no clear gain" rather than a result.
- Follow-up with looser admission rules (6 to 31 extra factors from every miner's
  candidates): no pool helps LightGBM by a clear margin (best +0.6 bps, t 0.7). Table in
  data/factors/README.md, "Looser admission rules".
