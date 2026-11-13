# Red-team review of the Phase 2 method (2026-11-11)

Scope: `lgbm_res_bag` (LightGBM on market-adjusted returns, rule `beta_neutral`) and the new default
`lgbm_res_bag_g90` (same scores + gated US-reversal market bet). No existing file was modified.
Scripts: `scripts/redteam_ic.py`, `redteam_market.py`, `redteam_misc.py`, `redteam_count.py`,
`redteam_objectives.py`. Outputs: `outputs/redteam/objectives_*.csv|pkl`, `objectives_log.txt`.

"Verified" = I computed it. "Suspected" = reasoning only.

## Verdict

- The stock-picking core is sound and aligned with the metric. I found no look-ahead.
- The market bet is not an edge. In the 2022-2026 walk-forward it adds +0.29 bps/day (paired t 0.31) and
  raises daily sd from 35 to 44 bps. Its case rests on the practice window, mainly one day (11/06).
  It is a variance choice, not an expected-score choice.
- 11/06 was partly self-inflicted by `beta_neutral` (only 14 ones on a +3.8% day). A cap on the count of 1s
  fixes that at no backtest cost, without an all-in bet.

Recommended changes, by expected value vs risk:

1. Clip the count of 1s in `beta_neutral` to about [18, 34] (or [20, 30]).
2. Market bet: either drop it, or keep only the all-1s leg (after a big US sell-off). Do not keep the all-0s leg.
3. Leave the loss function alone for Phase 2. If there is time, validate a rank-average of the current model
   with an |r|-weighted classifier properly (5 seeds, monthly refit) before touching anything.

## 1. Method red-team

### 1.1 beta_neutral is a sensible rule (verified)

Cached walk-forward scores, 1,168 days, Jan 2022 - Oct 2026:

| rule | bps/day | t | sd | slope of score on m | avg 1s |
|---|---|---|---|---|---|
| balanced (25/25) | 12.80 | 12.0 | 36.5 | -0.108 | 25.0 |
| beta_neutral | 13.03 | 12.7 | 35.1 | -0.026 | 29.8 |
| sign (s > 0) | 11.55 | 9.9 | 40.0 | +0.098 | 30.9 |
| top 20 / top 30 | 12.28 / 12.35 | | 38.7 / 37.2 | -0.25 / +0.05 | |
| beta_neutral, betas shrunk 50% to 1 | 13.13 | 12.6 | 35.6 | -0.076 | 27.2 |

- Mean score is the same as balanced (difference 0.23 bps, paired t 0.35). The benefit is market neutrality.
- Score by market move (beta_neutral vs balanced, bps): m < -2%: 38 vs 36; -2..-1%: 21 vs 38; -1..0%: 11 vs 17;
  0..1%: 13 vs 5; 1..2%: 11 vs 1. Balanced earns on down days and almost nothing on up days, because the
  model's shorts are high-beta names (daily cross-sectional corr(s, beta) = -0.32). beta_neutral is flat.
- Estimated betas are usable: pooled slope of r on beta_est * m is 1.05.

### 1.2 Fragility: extreme counts of 1s (verified)

- The count of 1s ranges 16-37 (1st-99th percentile). On days with fewer than 20 ones (47 days) the slope on m
  is -0.12 and sd is 53 bps, against about 33 bps otherwise.
- 11/06: 14 ones, below the backtest's 1st percentile. Market part = 0.0377 * (2 * 0.28 - 1) = -166 bps, stock
  part +41 bps, total -125 bps. That is worse than the worst day of the whole backtest (-101 bps).
- Clipping the count costs nothing in the backtest and removes that tail:

| count of 1s | backtest bps | sd | worst day | practice total (21) | 11/06 |
|---|---|---|---|---|---|
| unclipped (current) | 13.03 | 35.1 | -101 | 0.0528 | -0.0125 |
| clipped [18, 34] | 13.19 (paired t +1.0) | 35.1 | -101 | not run | not run |
| clipped [20, 30] | 13.09 | 35.7 | -150 | 0.0752 | -0.0008 |
| 25 / 25 | 12.80 | 36.5 | -147 | 0.0863 | +0.0076 |

  The practice gain is one day, so treat it as tail protection, not as extra expected score.

### 1.3 The gated US-reversal bet (verified)

The signal is real but small:
- Slope of the Taiwan-50 intraday move on last night's Nasdaq, 2020-2026: -0.065 (t -5.0). Negative in every
  sub-period, including 2020-2021, which the market study never used (-0.088, t -4.0).
- Fixed rule "bet against the US move when |Nasdaq| >= x", all 1,665 days: 2%: +17 bps (t 2.4, hit 57%);
  2.5%: +30 bps (t 2.9); 3%: +48 bps (t 3.0). Monotone in the threshold.
- Refitted monthly, the slope stays in -0.073..-0.029 and the trigger in 2.0%-2.8% Nasdaq.

It does not beat what it replaces:
- The gate fired on 92 of 1,168 days. Bet: +24.2 bps (t 2.27, hit 60%). Neutral on the same days: +20.4 bps.
  Difference +3.7 bps per fired day, paired t 0.31. Over all days: +0.29 bps/day.
- 62% of the bet's total comes from its 5 best days. Without them it earns 9.7 bps per fired day, below neutral.
- By year, bet minus neutral on fired days: 2022 -3, 2023 -22, 2024 -19, 2025 +32, 2026 +11 bps.
- The two legs differ:

| leg | fires | bet | neutral same days | difference |
|---|---|---|---|---|
| all 1s (after US drop) | 46 | +41 bps (hit 70%) | +13 bps | +27 bps (t +1.5) |
| all 0s (after US rally) | 46 | +8 bps (hit 50%) | +28 bps | -20 bps (t -1.4) |

  A one-sided gate (all 1s only) gives 14.11 bps/day, sd 42.0 (paired t vs neutral 1.45). This split is
  post hoc, so the +1.1 bps/day is an upper bound, not an estimate.

Multiple testing:
- Of the 28 tilt / ev / gated configurations in `outputs/market_timing/daily.csv`, none beats neutral in the
  backtest (best paired t 0.36); 25 have a negative point estimate. `gated90|us_rev` is the best on the practice window (+0.067).
- Without 11/06 its practice gain is +0.017 over three fires. Every other gated configuration is negative
  without 11/06 (-0.02 to -0.07).
- My estimate of the surviving edge: -0.5 to +1 bps/day, centred near zero. That is about -0.001 to +0.003
  on a 29-session total whose sd is about 0.02.
- The 2020-10..2021-12 holdout of the exact gated model is uninformative (5 fires, -16 bps, t -0.6).

Risk over 29 sessions (random contiguous windows of the backtest):

| | mean total | sd | 5th percentile | P(total < 0) |
|---|---|---|---|---|
| neutral | 0.0368 | 0.0174 | +0.0090 | 1.3% |
| gated | 0.0375 | 0.0232 | -0.0002 | 5.2% |

- Gated beats neutral in 42% of windows, loses in 23%, ties in 35%. Expected fires: 2.3.
- Markets are more volatile now: sd of m is 113 bps over the last 60 days vs 71 bps in 2022-2025. One fired
  day is roughly +/-1.5%, against an expected whole-phase total of about 0.04.
- Whether that is acceptable depends on the goal. Teams are ranked by total with prizes at the top. The top
  practice teams average about 0.006 per session; ours is 0.0025. Neutral alone will not reach the top, so
  extra variance is rational if the top is the goal. It is not a higher expected score.

### 1.4 Leakage and look-ahead (code read; no leak found)

- Per-stock inputs are shifted one day (`build_stock_frame`). Global and fresh-US inputs are merged strictly
  before the session date. Betas use days up to t-1. The target clip, the market slope and the gate threshold
  are fitted on training rows only. Walk-forward trains on dates before the month's first day.
- y equals (r > 0) on 100% of rows. 7.3% of rows have r = 0 and contribute nothing either way.
- Rank IC of 0.105 is high but plausible: 48 of 50 stocks contribute positively, the top 5 stocks give 24% of
  the total, and a static per-stock component alone gives 7.6 bps (persistent intraday drift).
- Caveats, not leaks:
  - The universe is today's Top 50 / Top 100 applied back to 2022 (survivorship).
  - `r_res` and `beta_mkt_250` use the 100-stock average; the score uses the 50-stock average.
  - Rank IC has drifted down: 0.117 (2022), 0.111, 0.099, 0.101, 0.095 (2026). The 2026 score is higher only
    because dispersion is higher.
  - The practice "results" are a replay built after the fact, not live submissions.

### 1.5 Daily pipeline (`scripts/predict_day.py`)

- Stale US session reused (verified in history: 53 of 1,665 Taiwan days use the same US session as the day
  before; 1 of the 92 backtest fires was such a day). In Phase 2 this happens on Fri Nov 27: Thanksgiving
  closes the US on Nov 26, so Nov 27 reuses the Nov 25 session that Nov 26 already traded on. If Nov 25 is a
  big move, the gate fires twice on one piece of news. Suggested: no bet when the US session is unchanged.
- Only the last US session is used. On 400 days more than one US session had passed since the previous Taiwan
  session (Mondays, holidays).
- `--allow-stale` can still place an all-in bet on old US data. Suggested: force neutral when stale.
- Suspected: a run before the US close (05:00 Taiwan) passes the freshness check with a partial bar.
- A missed session is scored as all 0s, a full market short at today's volatility.

## 2. IC vs the competition score

Measured on `lgbm_res_bag` (1,168 days):

| target | Spearman IC | t | days positive | Pearson IC |
|---|---|---|---|---|
| r (= r - m within a day) | 0.105 | 16.4 | 68% | 0.097 |
| r - beta * m | 0.103 | 16.8 | 69% | 0.094 |

How IC maps to score:
- For a 25/25 split, score_t = dispersion_t * corr(sign(s - median), r - m), which is about
  0.8 * Pearson IC_t * dispersion_t. Check: 0.8 * 0.097 * 170 bps = 13.2 bps vs 12.8 measured.
- Daily score correlates 0.87 with daily Spearman IC and 0.92 with IC * dispersion.
- IC does not depend on dispersion (corr 0.008), but the score does: the top dispersion quintile (251 bps)
  earns 25 bps/day and 39% of the total; the bottom quintile (110 bps) earns 8.6 bps.
- Mean r - m by score decile (bps): -32, -21, -9, -3, +1, +6, +9, +12, +15, +22. The gain is mostly in the
  shorts. |r - m| is largest in the extreme deciles (179 and 138 bps vs about 100 in the middle).
- Hit rate on r - m is 53.6%; weighted by |r - m| it is 55.3%. The model captures 10.8% of the best possible
  25/25 score.

So IC is the right first-order diagnostic, but it is not the objective. The objective is the mean of r - m on
the long side minus the short side, which weights days by dispersion and stocks by move size. Squared error
on returns already has both weights; rank losses and per-day or per-stock standardising remove them.

Test: same inputs and hyper-parameters, quarterly refit, one seed, 922 days from 2023 (`redteam_objectives.py`).
"bn" = beta_neutral bps/day; differences are against the base, with paired t.

| variant | Spearman IC | bn | bn diff (t) | balanced diff (t) |
|---|---|---|---|---|
| base: MSE on clipped r_res | 0.099 | 12.12 | | |
| MSE on r_rel | 0.104 | 12.28 | +0.16 (0.2) | +0.58 (0.8) |
| MSE, no clip | 0.101 | 12.67 | +0.55 (1.1) | +1.22 (2.4) |
| MSE, clip 5% | 0.109 | 12.08 | -0.04 (-0.1) | +0.51 (0.8) |
| Huber | 0.112 | 11.72 | -0.40 (-0.5) | +0.38 (0.4) |
| MSE on r_res / vol_20 | 0.102 | 12.51 | +0.39 (0.5) | +0.01 (0.0) |
| MSE on r_rel / day dispersion | 0.106 | 12.24 | +0.12 (0.2) | +0.29 (0.4) |
| MSE, weight = day dispersion | 0.101 | 12.78 | +0.66 (1.1) | +1.15 (2.0) |
| classifier, weight |r_res| | 0.114 | 12.53 | +0.41 (0.6) | +1.65 (2.5) |
| classifier, unweighted | 0.110 | 11.87 | -0.26 (-0.3) | +0.84 (1.1) |
| LambdaRank (10 bins per day) | 0.108 | 11.35 | -0.77 (-1.1) | +0.26 (0.3) |
| rank-average base + weighted classifier | | 13.12 | +1.00 (2.6) | |

Reading:
- Higher IC did not mean a higher score. Huber, LambdaRank and the unweighted classifier all raise rank IC by
  0.01 and lower the beta_neutral score. Do not select models on IC.
- Nothing beats the current objective reliably under beta_neutral (all |t| < 1.2 for single models).
- The direction is consistent with the theory: variants that keep or add magnitude and dispersion weight
  (no clip, dispersion weight, |r|-weighted classifier) are the positive ones.
- The blend with the |r|-weighted classifier (+1.0 bps, t 2.6) is the only candidate worth a proper test. It
  is the best of about 16 comparisons, with one seed and quarterly refits, so it is not established.
  If real, it is worth about +0.003 on the 29-session total.
- Rank-averaging the cached model families does not help: lgbm+xgb+cat 12.85 vs 13.03 (t -0.5); adding ridge
  and MLP is worse (12.2, t -1.6).

## 3. What was not done

- No 5-seed monthly refit of the objective variants (compute budget).
- The count clip and the one-sided gate were not replayed with daily retraining beyond what is in
  `outputs/phase2_replay/predictions.csv` (the [18, 34] clip was not run on the practice sessions).
- The data vendor's publication times for institutional flows and foreign holdings were not checked.

## 4. Are we using the predictions correctly? (ideation)

Script: `scripts/redteam_decision.py` (cached predictions only, no refits; 1,168 backtest days). The practice
sessions were not re-scored for this section. "Default" below is the new `beta_neutral_cap` [18, 34], 13.19 bps.

### Bottom line

Yes. The rule keeps the part of the prediction that is informative (which stocks are better than which, on
the same day) and discards the part that is not (how high the whole day's predictions sit). Every rule I
tried that uses the level or sign of s scores lower. Nothing here is worth changing for Phase 2.

### 4.1 What a 0/1 rule can and cannot do (reasoning)

- Per stock, expected score is highest with 1 iff E[r] > 0. With E[r] = beta * mu + s (mu = the expected
  market move, s = predicted stock-specific move), that is: 1 iff s + beta * mu > 0.
- Weights are equal and there is no "no position", so the size of s can never change a position's size.
  It can only decide the side. A stock predicted +40 bps and one predicted +2 bps get the same 1.
- If all betas were 1, the rule is "1 iff s > -mu": sort by s and cut. Moving the cut is exactly the same as
  changing the market view mu. Cut at s = 0 means "no market view and I trust s's zero point".
- With different betas, the exact rule for a market view is a cut on s / beta, not on s.
- `beta_neutral` sorts by s and cuts where the 1s and 0s have equal summed beta. So it is a cut in s order,
  but the cut's place comes from the betas, not from the level of s. It answers "what is the market view?"
  with "none", and enforces that through exposure instead of through s's zero point.
- So the only real choices are the ordering and the cut. The cut is a market view, stated or not.

### 4.2 Does the level of s mean anything? (verified)

Within a day: yes, and it is well calibrated.
- 95% of the variance of s is between stocks on the same day.
- Slope of (r - m) on (s - day mean) is 0.94 (t 24.5). A stock predicted 10 bps above the day's average
  does end up about 9 bps above it.

Between days: no.
- The day's average s has sd 4.2 bps. Its correlation with the market move is -0.08 (t -2.9) and with the
  day's average r_res also -0.08. It is slightly wrong-signed, not informative.
- s > 0 on 62% of predictions, but r > 0 on only 45% (7% are exactly 0). Pooled fit: r = -4.9 bps + 0.82 * s,
  so E[r] > 0 needs s above about +6 bps, not 0. The zero point of s is off by the intraday drift.
- By year the pooled intercept is -6.7, -0.5, -4.7, -5.6, -7.3 bps; the within-day slope is 0.96, 0.71, 0.96,
  0.92, 1.16.

Between stocks: yes.
- Across the 50 stocks, corr(average s, average r) = 0.92. 17 stocks have s > 0 on more than 80% of days.
- Removing each stock's own trailing average of s costs 3.2 bps (10.01 vs 13.19, t -4.0). This level is
  real and the sort already uses it.

That explains sign(s): it adds a daily market bet driven by the day's average s, which has no skill.

### 4.3 Rules compared (verified)

| rule | bps/day | sd | slope on m | worst day | vs default (t) |
|---|---|---|---|---|---|
| beta_neutral_cap [18, 34] (default) | 13.19 | 35.1 | -0.03 | -101 | |
| beta_neutral, no cap | 13.03 | 35.1 | -0.03 | -101 | -0.16 (-1.0) |
| s > day mean | 13.02 | 36.1 | -0.02 | -153 | -0.17 (-0.4) |
| 25 / 25 (s > day median) | 12.80 | 36.5 | -0.11 | -147 | -0.39 (-0.6) |
| sign: s > 0 | 11.55 | 40.0 | +0.10 | -222 | -1.64 (-2.1) |
| s > +5 bps (roughly the calibrated zero) | 11.72 | 39.3 | -0.11 | -196 | -1.47 (-1.9) |
| s + beta * (-3 bps) > 0 (drift as the market view) | 12.21 | 39.1 | -0.04 | -222 | -0.98 (-1.4) |
| s + beta * (+3 bps) > 0 | 10.36 | 41.3 | +0.23 | -222 | -2.83 (-3.1) |
| walk-forward calibrated E[r] > 0 (a + b*s + c*beta) | 11.18 | 44.7 | -0.24 | -184 | -2.01 (-2.1) |
| count = number of s > 0, capped | 12.36 | 38.0 | +0.07 | -177 | -0.82 (-1.3) |
| sort by s / beta, beta cut, capped | 12.52 | 34.8 | -0.02 | -105 | -0.67 (-1.9) |
| sort by (s - day median) / beta, beta cut, capped | 12.45 | 32.9 | -0.04 | -89 | -0.73 (-2.2) |
| betas shrunk halfway to 1, capped | 13.01 | 35.7 | -0.08 | -151 | -0.17 (-0.4) |
| per-stock recentred s, beta cut | 10.01 | 33.6 | -0.04 | -126 | -3.18 (-4.0) |

- Every rule that reads the level of s (rows 5-10) is worse in mean and has a worse worst day.
- The s / beta orderings are the textbook-exact way to hold beta balance. They lower sd (32.9 is the lowest
  here) but cost 0.7 bps. Dividing by a noisy beta hurts the ordering more than it helps.

### 4.4 Using |s| as confidence (verified)

- Stocks near the cut are close calls: the 6 nearest are on average 1.5-4.6 bps of s from it. They earn
  5-8 bps each, against 18.5 bps for stocks 16+ places away, and supply 11% of the stock-picking total.
- Tie-breakers for those 6: all 0s gives 13.13 (t -0.2); all 1s gives 11.95 (t -2.7); low-beta 1 / high-beta 0
  gives 13.40 (t +0.6). No tie-breaker is better than just following s.
- The day's spread of s does predict a good day: score by quintile of the day's sd of s is 10.0, 9.5, 10.8,
  12.4, 23.2 bps. It cannot be used, because every day is fully invested at equal weight.

### 4.5 Classifier vs regression (verified on the cached 2023+ single-seed predictions)

| scores | "1 iff score > 0" | sd | slope on m | avg 1s | beta_neutral on the same scores |
|---|---|---|---|---|---|
| regression (base) | 11.22 | 37 | +0.04 | 30.9 | 12.12 |
| classifier weighted by size of r_res | 12.29 | 39 | +0.03 | 30.6 | 12.53 |
| classifier, unweighted | 12.29 | 48 | -0.31 | 21.7 | 11.86 |

- The unweighted classifier answers "is up more likely than down", which is the wrong question: it marks
  only 21.7 stocks up and carries a large market short (slope -0.31).
- The weighted classifier's 0.5 line estimates sign(E[r_res]), the right question, and its sign rule beats
  the regression's sign rule by 1.1 bps. Its zero point is somewhat better.
- It still loses to beta_neutral on its own scores (12.29 vs 12.53). So its earlier good showing came from a
  slightly better ordering, not from a usable level.

### 4.6 Ideas, and whether to try them

| idea | result | worth trying? |
|---|---|---|
| Cut by calibrated E[r] instead of beta balance | -2.0 bps, sd 45 | No |
| Per-day recentring (s > day mean) | -0.2 bps, worse tail | No, already equivalent in effect |
| Per-stock recentring | -3.2 bps | No, it removes real information |
| Near-cut tie-breaker (drift or beta) | -0.1 to +0.2 bps | No |
| Shrinking betas | -0.2 bps, more market exposure | No |
| s / beta ordering | -0.7 bps, sd 33-35 | Only if lower variance mattered more than mean |
| Count from the number of s > 0 | -0.8 bps | No |
| Predicted dispersion as day confidence | predictive, but unusable at equal weight | Only as a gate for a market bet, which is off |
