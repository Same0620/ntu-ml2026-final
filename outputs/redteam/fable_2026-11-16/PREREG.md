# Pre-registration: does the missing market view cost points? (red team, Nov 16, 2026)

Written before any outcome of the new models was computed. What I had seen: the repo's READMEs
(default 14.29 bps/day; ev+ridge rows; the pre-open gate failing; Nov 16 scores of the two files).

## Variants (walk-forward 2022-01..2026-10, monthly refit, train on the 100 stocks, score the 50)
Refits (4):
- R1 `ridge_r_xs`: the repo's RidgeMethod with target r (per-day rank inputs only, alpha 3e3), rule sign.
- R2 `ridge_r_all`: ridge on raw r with ALL inputs (stock-level, ranks, market-wide incl. US overnight),
  standardized on the training rows, missing -> 0 after standardizing, alpha 3e3, rule sign.
  This is my best guess at "a ridge like the teammate's". Alpha fixed in advance (repo value), not tuned.
- R3 `ridge_r_all_hi`: R2 with alpha 3e5 (one sensitivity: the market-wide inputs have ~days, not
  ~rows, of independent data, so R2 may be badly under-regularized).
- L1 `lgbm_r_bag`: the repo's LightGBM (same params, 5 seeds) on target r, rule sign.
Derived, no refit (3):
- H1 default ranking + R2's count: the default model's scores (lgbm_res_bag) ranked, top-k = 1 with
  k = number of 1s in R2's file that day. Isolates the count/market view from the ranking.
- H2 same with L1's count.
- H3 `ev+ridge` on lgbm_res_bag as already in results.csv (beta * MarketRidge m_hat + s > 0): recomputed
  paired with the default.
Total: 7 variants, one look each. Anything added after the look is labelled post hoc.

## Baseline
Default = lgbm_res_bag scores (cached pkl) + rule gated_up_cap with MarketUsRevGated90 refit monthly
(as outputs/experiments/cap_vs_g90/evaluate.py). I first check that I reproduce 14.29 bps/day.

## What is compared (each variant vs default, same 1,168 days)
mean bps/day; paired difference with Newey-West t (lag 5); daily sd; by year; by market-move bucket
(the nov16 README's 7 buckets); P(28-session total < 0) over all contiguous windows; the 10 worst days;
share of 1s (mean, sd); split score = market part m_t*(2f_t-1) + stock picking; and a market-timing
measure: corr(2f_t-1, m_t) and the mean market part with its NW t. Also the zero-beta split
(count / beta / residual) is not redone; the simple split is enough for the question.
Nov 16: each refit variant trained on all data through Nov 13, its file for Nov 16, scored with the
Yahoo quotes. Reported, not part of any decision (one day; it motivated the study).

## How I will judge (fixed now)
1. "The design is a flaw in expected score" only if some raw-return variant (R1-L1) or hybrid (H1-H3)
   beats the default by >= +1 bps/day with paired NW t >= 2, AND its market part is > 0 with NW t >= 2
   (i.e. the gain comes from a real market view, not from stock picking).
2. "Flaw in risk" if a variant has a lower P(28-session total < 0) and a better worst-10-day sum than
   the default at a mean within 1 bps/day.
3. If the raw variants are lower in mean by > 1 bps/day (t <= -2): the design is a defensible choice in
   expected score; what remains is the tail question (Q4), judged separately by a tournament
   simulation (P(finish above a reference rival) with resampled daily scores), not by the mean.
4. Recommend changing the Phase 2 default only under 1 or 2. A Nov 16 result alone changes nothing.

## Q1 upper bounds (computed, not tests)
Value of a perfect daily market sign with all-in files: mean |m_t|. Value of a perfect sign kept on
top of stock picking (count swung within the cap). Value of a market forecast with correlation rho:
approx rho * sd(m) * sqrt(2/pi) all-in, compared with what stock picking earns on the same days.
Realistic rho: walk-forward corr(m_hat, m) of MarketRidge / us_rev and of R2/L1's daily mean prediction.

Clarification added before any fit: in R2/R3 standardized inputs are clipped to [-5, 5] (raw flow
ratios have extreme outliers); the target is clipped at the 0.5/99.5% quantiles as in the repo's
training_target. Nov 16 rows come from build_panel(pred_dates=[2026-11-16]).
