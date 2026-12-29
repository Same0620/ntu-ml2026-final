# Report experiments: plan (written 2026-12-29, before any new score was computed)

The amendments below were added the same day, in the order shown. (Clock times first noted here were wrong and have been removed.)

## Question
Four approaches for the course report, compared on the two contest stages and on a long backtest.

| # | Approach | Main configuration | Variants reported |
|---|---|---|---|
| A | Linear: ridge on daily ranks | `ridge_res` | target r / r_rel / r_res |
| B | Symbolic factor mining + ridge | `fridge_res_report` (18-factor pool) | hand pool only, looser gates (already run) |
| C | Gradient boosting | `lgbm_res_bag` (5 seeds) | XGBoost, CatBoost, one seed, target r, losses |
| D | Neural networks | `mlp_res` | 2 x 2: {MLP, attention across the day's stocks} x {MSE, soft-score loss} |

Decision layer (score -> 0/1), same for all in the main table: `beta_neutral_cap`.
Studied separately on C: balanced, beta_neutral, beta_neutral_cap, gated_up_cap.

## Data split
- **Walk-forward (development):** monthly refits, 2022-01 .. 2026-10. Used for choices, so it is not a clean test.
- **Stage 1 (Phase 1):** one fit on all rows before 2026-06-01, scored on Jun 1 .. Sep 30, 2026.
  Not clean: these months are inside the walk-forward window.
- **Stage 2 (Phase 2, graded sessions):** one fit on ALL rows before 2026-11-16, scored on Nov 16 .. Dec 24, 2026.
  No choice in this plan uses these sessions. What was already seen: the Nov 16 post-mortem and the Dec 10
  event study. Also reported: the same models refitted every day.
- 29 sessions with a daily sd of about 40 bps give a standard error of about 7-8 bps/day, so stage 2 can
  check "does it still work" but cannot rank the four approaches. The recommendation comes from the walk-forward.

## Black-swan rule
Day t is a black swan if |m_t| > k * sigma_t, where m_t is the average open-to-close return of the 50 scored
stocks and sigma_t = 1.4826 * MAD of m over the previous 250 trading days (at least 20), day t excluded.
- **k = 4 is the primary rule.** k = 3 and k = 5 are sensitivity checks.
- The flag needs only data up to day t, so removing flagged days from a TRAINING set is legitimate.
- **Test days are never removed from a headline score**: at 09:00 nobody knows the day will be a black swan.
  Scores without flagged test days are shown next to the full ones, for every model alike.

Test: walk-forward 2022-01 .. 2026-10, drop vs keep, paired daily difference with Newey-West t (lag 5):
- ridge and LightGBM bag, target r_res, k = 3 / 4 / 5;
- the same with target r (raw return), k = 4. Expectation: removal matters more for r, because r_res already
  subtracts beta * m and clips the target at the 0.5% / 99.5% quantiles;
- placebo for ridge: 20 draws of the same number of random days.
Adopt removal only if k = 4 on r_res has t >= 2 for LightGBM. Otherwise report it as tried, not adopted.

## Neural-network variants (fixed in advance, no tuning)
Attention: day's stocks as a set, linear embedding to 64, 2 encoder layers, 4 heads, dropout 0.2, feed-forward 128;
AdamW lr 1e-3, weight decay 1e-4; early stopping on the last 10% of training dates, patience 4, at most 40 epochs;
3 seeds averaged. Soft-score loss: minus the mean over stocks of tanh(z) * r_res, z = the score standardized
within the day (a differentiable version of the competition score).

## Also measured
Fit time, prediction time, how fit time grows with rows, feature importance.

## Amendment 1, 2026-12-29: stronger variants of approach C
Added after a teammate's comment that swapping the library or the loss is a weak set of variants. When this was
written, the only scores seen were the ridge-based models' (A and B) contest results; no walk-forward table of this
study had been computed. One configuration each, no tuning; same trees, seeds, months and rule as `lgbm_bag`.

| Variant | Hypothesis | Definition |
|---|---|---|
| `lgbm_recent` | Markets change, so recent days should count more | sample weight 0.5^(age / 250 trading days), scaled to mean 1 |
| `lgbm_on_ridge` | The signal is mostly linear; trees should learn only what a line misses | boosting starts from the ridge (approach A) prediction instead of the mean |
| `lgbm_mono` | With so little signal, trees fit noise; prior knowledge of each input's direction should help | monotone constraint on a per-stock input (raw and rank) if its daily rank correlation with r_res has abs(t) >= 3 on 2020-2021 only, i.e. before the walk-forward starts |

Also: `blend4`, the average of the daily z-scores of A (ridge_res), C (lgbm_bag) and D (mlp_mse, attn_soft).
Judged like the rest: paired daily difference against `lgbm_bag`, Newey-West t; adopt only at t >= 2.
With this many variants, one t of about 2 is expected by luck, so a pass would still need confirming.

## Amendment 2, 2026-12-29: the decision layer as a learning problem
Written before any of these rules was scored. Earlier studies in this repo already tested related rules (a market view
from a ridge, a count- and beta-neutral split) and they lost; that is known. The rankings are the finished walk-forward
scores of `lgbm_bag`. A second-stage model trains only on days whose LightGBM scores were themselves out of sample
(2022-01 on), refitted monthly, so **every rule is scored on 2023-01 .. 2026-10**. With stocks sorted by score,
S_t(k) is the contest score of day t if the top k get a 1 (k = 0..50); after the close it is known for EVERY k.

| Rule | Idea | Definition |
|---|---|---|
| `cut_ridge` | a teammate's design: LightGBM ranks, ridge picks the cut | ridge predicts the best share of 1s of the day, argmax_k S_t(k) / 50 |
| `cut_rawridge` | another reading of it | number of 1s = how many stocks approach A's raw-return ridge predicts above 0 |
| `cut_curve` | ours: learn from all 51 possible decisions, not only the best one | one ridge with 51 outputs predicts the whole curve S_t(0..50); choose its argmax |
| `binary_mv` | ours: choose all 50 signs jointly | x in {-1, 1}^50 maximizing mean(x s) - (lambda / 2) x' C x / 50^2, C = Ledoit-Wolf covariance of the previous 250 days; greedy flips and swaps from the default rule |

Ridge inputs (day level): the 22 market-wide inputs, and of that day's scores: mean, sd, share above 0, correlation with
beta, the default rule's share of 1s; and the market's trailing 20-day sd and 5-day mean. Standardized on the training days,
clipped at 5 sd. Penalty = number of training days (one value, not tuned). lambda from {30, 100, 300} by the highest
t-statistic in 2022, which is outside the scored window.
Compared with `beta_neutral_cap` (paired, Newey-West t). Adopt only at t >= 2. For `binary_mv` the question is stability:
also report sd, worst day and the score per unit of sd.

## Amendment 3, 2026-12-29: exploration of new ideas (explore, then confirm once)
- **Explore on 2022-01 .. 2024-12 only.** Quarterly refits, LightGBM with 2 seeds, all compared with the same-setup base.
- **Confirm on 2025-01 .. 2026-10**: at most three ideas, chosen from the exploration, one run each with the full setup
  (monthly refits, 5 seeds) against `lgbm_bag`. The contest sessions stay the last, separate check.
- Every idea tried is listed in the report, including the failures.

| Idea | Why it might work | What it is |
|---|---|---|
| E1 `denoise` | most of a stock's daily move is group noise that nobody can predict; removing it from the LABEL makes learning easier | target = r_res minus its projection on the 3 main co-movement factors (PCA of the previous 250 days) |
| E2 `smooth` | the day/night tendency is persistent, so nearby days carry the same signal | target = half today's r_res, half the average of the next 4 days (inside the training set only) |
| E3 `us_spill` | each Taiwan stock has its own US drivers (NVIDIA, Micron, TSMC ADR, ...) | per-stock ridge of the gap and of the intraday return on 17 US moves, 250 days; its two predictions become inputs |
| E4 `peers` | news spreads between related stocks with a delay | a graph linking each stock to the 5 most correlated ones; the neighbours' lagged returns become inputs |
| E5 `regime` | in a crash, learn from past crashes | ridge refitted every day with past days weighted by how similar their market state was to this morning's |
| E6 `state` | factor strength depends on the market state | ridge with every rank also multiplied by VIX, last night's Nasdaq move and recent volatility |
| E7 `pretrain` | the day/night tendency existed long before 2020 | LightGBM trained on price-only inputs of 2009-2019 (Yahoo); boosting on 2020+ data starts from its score |
| E9 `on_state` (added after seeing that E6 beat plain ridge) | combine E6 with trees | LightGBM boosting that starts from the E6 prediction |
| E10 `regime_state` (added after E5 and E6 both beat plain ridge) | combine them | daily similarity-weighted ridge with the E6 interactions |
| E8 `hedge` | nobody knows which model suits the coming regime | online learning: experts A, C and D are averaged with weights proportional to exp(eta x past score) |

Second round, added after the first scoreboard (E4 `peers` +1.66 t 3.1, E9 `on_state` +1.10 t 1.8, E3 `us_spill` +0.96 t 2.0;
E1, E2, E7, E8 did not help): controls `peers_random` (5 random neighbours, redrawn monthly) and `peers_industry` (all stocks of the
same industry); combinations `peers_us` (E4 + E3) and `peers_us_state` (E4 + E3 + E9). Still 2022-2024 only.

## Confirmation, frozen 2026-12-29, before any 2025+ score of these ideas was computed
Exploration used 16 runs on 2022-2024. The random-graph control gained +0.74 on its own, so differences below about 1 bp
in the exploration (2 seeds, quarterly) are noise. Frozen for one run each on 2025-01 .. 2026-10 (monthly refits, 5 seeds):
1. `peers_us_state` vs `lgbm_bag` (primary: the only candidate for the final recommendation)
2. `peers` vs `lgbm_bag`
3. `regime_state` vs `ridge_res` (is the adaptive ridge a better linear approach?)
Confirmed if the paired one-sided Newey-West test passes after Holm's correction for three tests (t of about 2.13, 1.96, 1.64).
If 1 is confirmed it becomes the recommendation; otherwise `lgbm_bag` stays. The contest (one fit before Nov 16) is reported
for all three whatever happens here, and decides nothing.

## Amendment 4, 2026-12-29 (evening): second search, until 20:00
Written before any of these was scored. Known by now: all results above, including the failed confirmations and the contest
scores of the main models. Explore on 2022-01 .. 2024-12 only, quarterly refits, one configuration each, no tuning.

| Idea | Why it might work | What it is |
|---|---|---|
| `chart` | a CNN can see patterns nobody wrote a formula for (Jiang, Kelly, Xiu 2023) | candlestick images of the last 20 days (price bars, average line, volume; 64 x 60 pixels), 3 convolution blocks, 2 seeds |
| `chart_pre` | charts look alike in every decade | the same CNN, first trained on 2009-2019 charts, then fine-tuned |
| `gru` | let a network build its own features from the raw sequence | GRU (64 units) on 60 days of 9 daily series per stock, 2 seeds |
| `mirror` | a stock that is weak on everything should be the exact opposite of one that is strong on everything | network forced to be odd in the ranks: f(x, g) = h(x, g) - h(-x, g); MSE and soft-score loss, 3 seeds |
| `sharpe` | train for a steady score, not only a high one | loss = - mean / sd of the daily soft scores in a batch of 32 days |
| `multitask` | related targets regularize a network when the signal is weak | the MLP also predicts the same day's overnight gap and the size of the move |
| `stumps`, `pairs` | where does LightGBM's edge over ridge come from? | trees with 2 leaves (purely additive, 2,000 trees) and 4 leaves (1,000 trees) instead of 15 leaves (300 trees) |
| `mirror_lgbm` | the symmetry idea for trees | training rows doubled with (-ranks, -target), score = f(x) - f(-x); control `ranks_lgbm`: same inputs, no mirror |
| `kalman` | fixed 60/250-day windows are a crude way to track a slowly changing tendency | per stock a local-level filter of the intraday and the overnight return; filtered means and their t-values become inputs |
| `windows` | nobody knows how much history is right | average of models fitted on the last 1 year (leaves of at least 500 rows), 2 years and all rows |

Each is measured (a) alone against its own base in the same setup and (b) averaged half and half (daily z-scores) with the
full `lgbm_bag`, against `lgbm_bag`: the question is whether it adds anything to the recommendation.
**Going on to confirmation:** at most two, only if (b) has t >= 2 on 2022-2024 and is positive in all three years; `stumps` and
`pairs` are for understanding, not candidates. The confirmation window 2025-01 .. 2026-10 was already used for three ideas, so a
new one must pass a one-sided p < 0.05 / 5 there (t >= 2.33). Contest scores are reported afterwards and decide nothing.

Added the same evening, before it was scored: **`tilt`**, a decision rule. Maximizing sum(x_i s_i) over x in {-1, 1} subject to
sum(x_i beta_i) = 0 gives x_i = sign(s_i - c - lambda beta_i), not one cut for all stocks. Two versions: `tilt0` (c = 0, lambda set so that
the 1s carry half the beta: the exact solution when s is the expected residual return) and `tilt_half` (s first centred on the day's
average, so only the slope in beta differs from the default). Same cap of 18-34 ones. Same bar as the other ideas (t >= 2 against the
default rule on 2022-2024 and positive in all three years) and the same confirmation test.

`tilt` failed (-0.67 and -0.32 on `lgbm_bag`). Three output corrections, added before they were scored; fixed settings, same bar:
- **`cs`** ("correct and smooth", Huang et al. 2021, graph of the 5 most correlated stocks): score = 0.7 own + 0.3 neighbours' average score.
- **`online`**: the model learns from its own mistakes: add k x the exponentially weighted (half-life 60 days) past error of each stock,
  k refitted every month by regression on the earlier out-of-sample days (0 in the first 3 months).
- **`memory`**: average of today's score and the two previous days' (weights 1, 1/2, 1/4), because the tendencies are slow and the noise is not.

The three output corrections failed too (-0.80, -0.15, -0.97 on `lgbm_bag`). Four more tree ideas, added before they were scored; same setup and bar:
| Idea | Why it might work | What it is |
|---|---|---|
| `linear_tree` | ridge and trees each catch something | trees with a linear model in every leaf |
| `extra_trees` | with this much noise, searching for the best split overfits; random split points do not | LightGBM with one random threshold per input and split |
| `clfw` | the score only rewards the sign, weighted by the size of the move | classifier of sign(r_res) weighted by abs(r_res). An older 2023+ test with one seed liked its average with the base (+1.0, t 2.6), so 2022 is the only fresh year here |
| `extra8` | new information instead of new mathematics | 8 more inputs (raw and rank) from after-close data: day-trade share (20 days), 5-day margin change, retail short balance, lending short sales (5 days), lending balance and its 5-day change (all over volume), order imbalance at the close, change of the foreign share of volume. A composite of such data was already looked at through Oct 2026, so its confirmation would not be clean |

Two more network ideas, added before they were scored (seen so far in this round: `mlp`, `mlp_soft`, `mirror`, `gru`, `kalman`, `ranks_lgbm`,
none of which adds to `lgbm_bag`); same setup and bar:
| Idea | Why it might work | What it is |
|---|---|---|
| `fusion_soft` | combine everything the networks can see | GRU on the raw 60-day series, joined with the ranks and market-wide inputs, then attention across the day's stocks; soft-score loss, 2 seeds |
| `dro_soft` | train for the worst quarter, not the average one, to survive regime changes | group distributionally robust training (Sagawa et al. 2020): quarters with a bad soft score get exponentially more weight; MLP, 3 seeds |

**Second route to confirmation (added after `extra8`, `kalman`, `ranks_lgbm` and `mirror_lgbm` were scored; `extra8` had +1.36, t 2.6 over its base).**
Averaging a quick 2-seed model with the full `lgbm_bag` dilutes ideas that change LightGBM itself. For those (`kalman`, `extra8`, `linear_tree`,
`extra_trees`, `clfw`, `windows`, `mirror_lgbm`): if the gain over the same-setup base has t >= 2 on 2022-2024 and is positive in all three years,
rerun the idea on 2022-2024 in the full setup (monthly, 5 seeds). It goes on if it then beats `lgbm_bag` there with t >= 2. Still at most two ideas in
total, still t >= 2.33 on 2025-01 .. 2026-10.

`clfw` had +1.59 (t 3.2) over its base in the quick setup, positive in all three years, so it takes the second route like `extra8`.
`extra_trees`: +0.82 (t 1.5), stops here. Added before it was scored: **`clfw_extra8`**, the two ideas that passed the quick round together (the weighted
classifier on 136 inputs). It may take one of the two confirmation places only if it passes the same second route; the places go to the ideas with the
highest t against `lgbm_bag` in the full setup on 2022-2024.
Found in `outputs/redteam/objectives_2023Q1.csv` while waiting: the older one-seed quarterly test of the weighted classifier on 2023-01 .. 2026-10 had
+0.41 (t 0.6) alone. So part of its confirmation window was seen before, in a weaker setup, and it was not promising there. `windows`: +1.01 (t 1.4),
averaged with C +0.45 (t 0.9), stops here. `chart`: 1.5 bps/day (t 1.5) alone, nearly nothing.
`linear_tree`: +0.13 (t 0.3), stops. `dro_soft` alone 10.2 against 10.8 for `mlp_soft`. In the full setup `extra8` is at -0.08 (t -0.1) after 2022-2023.
Added before it was scored: **`committee`**. Many ideas gain about 1 bp in the quick setup and nothing over the full bag, as if each only averaged
away noise. If so, averaging *different* models should beat averaging seeds of the *same* model. Equal average (daily z-scores), without picking, of
all LightGBM ideas of this round (base, kalman, ranks_lgbm, mirror_lgbm, windows, extra8, clfw, extra_trees, linear_tree), against `lgbm_bag`; and
`committee_all`, which adds the networks (mlp, mlp_soft, mirror, mirror_soft, sharpe, multitask, gru, dro_soft). Same bar.
`committee`: 12.57 against 12.57 for `lgbm_bag` (t 0.0; IC 0.113 against 0.109); `committee_all` with the networks -0.47 (t -0.7). Neither goes on.
Different models agree (average correlation of two tree models 0.90, of two networks 0.85) and end at the same score: the limit seems to be the
information in the inputs, not the learner.
Added before it was scored: **`wide_peers`**, new information rather than a new learner. We have price and flow files for the next 500 most traded stocks
(through 2023-12), used so far only as training rows. Now they are *inputs*: every stock is linked, monthly, to its 20 most correlated stocks among all 600
(250 days, returns minus the 600-stock average) and receives their average intraday, overnight, close-to-close and 5-day return and foreign net buying of
yesterday, plus their return minus its own; and 3 market-wide inputs: share of the 600 that rose, small minus large return, average intraday return.
The files end in 2023, so exploration is 2022-2023 only; bar: t >= 2 over the base and positive in both years; then the files would have to be extended first.
In the full setup `extra8` ends at +0.45 over `lgbm_bag` (t 0.9): it stops. `stumps` 10.9, base 11.5, ridge in the same quarterly setup 9.7: additive trees
already give 1.3 of LightGBM's 1.8 bps/day lead over ridge. `fusion_soft` alone 11.3, the best network of this round; averaged with C +0.16 (t 0.3), stops.
Three more ideas, added before they were scored; same bars:
| Idea | Why it might work | What it is |
|---|---|---|
| `rff` | "the virtue of complexity" (Kelly, Malamud, Zhou 2024): in return prediction, ridge on thousands of random non-linear features can beat small models | 8,192 random sine/cosine features of the MLP's inputs (three bandwidths), ridge penalty chosen on the last 10% of training dates from five values, 3 random draws averaged |
| `select40` | most of the 120 inputs may be noise | every quarter: rank inputs by gain in a first fit on the training rows, refit on the best 40 |
| `similar` | train more on days that look like the present | adversarial validation: a classifier separates the last 120 training days from the older ones; training rows weigh p/(1-p), clipped to 0.2-5 |
In the full setup `clfw` ends at +0.44 over `lgbm_bag` (t 0.9; IC 0.118 against 0.109): it stops too. `wide_peers` +1.06 (t 1.6), `select40` +0.66 (t 1.1),
`similar` +0.86 (t 0.9), averaged with C +0.96 (t 1.7, positive in all three years, the closest of all): all below the bar, all stop.
**Control added now:** nearly every idea beats the quick baseline (seeds 0 and 1) by about 1 bps/day, which is suspicious. `base_23`, `base_45`, `base_67`,
`base_89`: the same baseline with other seed pairs. If they also beat the first pair, part of every quick gain is just an unlucky baseline.
Control result: the five seed pairs score 11.46 (0-1, ours), 11.68, 11.71, 12.23, 12.28, mean 11.87. Our quick baseline was the unluckiest pair, so every
quick gain, including those of the first round, was flattered by about 0.4. Against the average pair `clfw` still has +1.17 (t 2.6), `extra8` +0.94 (t 2.1),
`clfw_extra8` +1.16 (t 2.1). `pairs` +0.38 (t 0.9).
`clfw_extra8` in the full setup: 13.44 against 12.57 for `lgbm_bag`: +0.87 (t 1.5), positive in all three years, IC 0.124 against 0.109. Best of the evening,
but below the bar of t >= 2, so it does not go on. **No idea of this round goes to confirmation so far.**
Added before they were scored: the weighted classifier is the one change that raised LightGBM's IC every time. Does it help other learners? **`logit`**: logistic
regression on the 49 ranks, sign of r_res weighted by abs(r_res), same penalty strength as A (against `ridge_q`); **`mlp_clfw`** and **`fusion_clfw`**: weighted cross-entropy
instead of MSE / soft score (against `mlp` and `fusion_soft`).
`logit`: +0.48 over ridge (t 1.3). `rff`: 11.51 against 9.67 for ridge in the same setup, +1.84 (t 2.65), positive in all three years (+1.8, +1.8, +1.9);
averaged with C -0.14 (t -0.2). It matches LightGBM's quick baseline but adds nothing to C.
**Decided now, before anything of `rff` after 2024 was computed.** `rff` is a better version of approach A, a question the two routes above do not cover. It gets a
confirmation against its own family: `rff` against `ridge_res`, monthly refits, 2025-01 .. 2026-10, t >= 2.33 needed to call it an improvement of A. Its difference
to `lgbm_bag` is reported next to it and could change the recommendation only with t >= 2.33 as well. In 32 of 36 fits the largest penalty was chosen, so the
grid is moved up to 1e3 .. 1e7 whatever that does to the exploration score. To see whether *complexity* is what helps, the same model with 128, 512 and 2,048
features is run on 2022-2024.
`chart_pre`: 6.69 bps/day (t 6.8, IC 0.06), +5.19 over the CNN trained on our own charts only (t 4.6); correlation with C 0.33, averaged with C -1.27 (t -1.6), stops.
Complexity curve of `rff` (new penalty grid): 128 features 9.06, 512: 11.32, 2,048: 10.33, 8,192: 11.51 (old grid); IC 0.095, 0.102, 0.105, 0.110 (ridge 0.093).
Pretraining helped the chart network more than anything else helped any model. Added before it was scored: **`gru_pre`**, the same step for the GRU: first trained on
2009-2019 (its five price and volume series; the four flow series, which we do not have for those years, set to 0 = middle rank), then fine-tuned like
`chart_pre`. Compared with `gru` (is the gain general?) and, for the bar, averaged with C.
`mlp_clfw` 11.56 against 10.67 for `mlp`: +0.89 (t 2.1). The weighted classifier now helps a linear model, trees and a network. As one question ("does this target
help whatever the learner?"), the average of the three daily differences is +0.85 (t 3.0) on 2022-2024 and positive in all three years (LightGBM measured against
the average of five seed pairs, not our unlucky one).
**Second and last confirmation of this round, decided before any of these three was computed after 2024 in this setup:** the average of `logit` - `ridge_res`,
`clfw` - `lgbm_bag` and `mlp_clfw` - `mlp` (both networks from `gpu2.py`, monthly refits, all full setups), 2025-01 .. 2026-10, t >= 2.33. If it passes, approach C is
recommended with this target; otherwise nothing changes. (Known: the older one-seed test over 2023-2026 was only +0.4, so this may well fail.)
**Confirmation of `rff`:** 12.43 against 9.78 for `ridge_res`: +2.65 (t 1.93). Larger than in exploration, but below the bar of 2.33: **not confirmed**. Almost all of
it comes from 2026 (2025: 0.0, 2026: +5.9). Against `lgbm_bag` -1.78 (t -1.27). The recommendation does not change.
**Pooled confirmation of the weighted classifier: failed.** -0.22 (t -0.4): linear -0.13, LightGBM -0.01, MLP -0.51. Both places are used; **`lgbm_bag` with squared error
stays the recommendation.** Anything explored from here on is for understanding and can only be named as a next step.
Added before it was scored: **`experts`**. Pretraining was the strongest effect of the evening, so hand the old decade to LightGBM as inputs: three models trained *only* on
2009-2019 (the chart CNN, the GRU on price and volume, and the LightGBM of `old_only`) score every stock-day from 2020 on; none has seen a later day, so
their scores are honest inputs for all training rows. C gets the three scores and their daily ranks as 6 more inputs. Quick setup, against the five seed pairs.
`gru_pre`: 9.26 against 8.47 for `gru`: +0.78 (t 1.0; IC 0.092 against 0.085). Pretraining helps the GRU a little, not like the chart network.
`rff` with the final penalty grid on 2022-2024: 10.74, +1.07 over ridge (t 1.6), IC 0.107; with the first grid it was +1.84 (t 2.65). The report quotes both.
Complexity curve with one and the same grid: IC 0.095, 0.102, 0.105, 0.107 for 128, 512, 2,048, 8,192 features (ridge 0.093).
Trained only on 2009-2019 and scored on 2022-2024: GRU 8.89 (t 7.4), chart CNN 6.50 (t 6.4), LightGBM 8.39 (t 6.9).
`experts` (scores of the three 2009-2019 models as inputs of C): 12.45, +0.58 over the average seed pair (t 1.3): stops.
Added before it was scored, for understanding only: **ablation**. C in the quick setup with 4 seeds (0-3), leaving out one of the eight input families of figure 4 at a
time, against the same with all inputs.
Added before scoring, for understanding only (2022-2024, quick setup; no confirmation place is left):
**Hierarchical ridge** (`hier.py`): every stock has its own 49 weights and level, w0 + v_s, with a penalty of 3e3 on the common w0 and b on each deviation v_s;
b from {1e2, 3e2, 1e3, 3e3, 1e4, 1e5}, chosen each quarter by the correlation on the last 250 training days. Question: do stocks react differently enough to be worth learning?
**Learning curve** (`curve.py`): A, C (2 seeds) and D trained on a random 1/8, 1/4, 1/2 of the training days, against all of them. Question: would more history help, and which approach?
Hierarchical ridge: 10.02, IC 0.093, +0.35 over ridge (t 0.9; 2022 +0.5, 2023 -0.4, 2024 +1.0). Stocks do not react differently enough. Solver checked: equals plain ridge for a huge b and a brute-force solution on four stocks.
Learning curve, ridge: 9.67 on all days; 1/2 -0.1, 1/4 -0.1, 1/8 -0.8 (t -1.7). MLP: 10.46; 1/2 -0.6 (t -1.1), 1/4 -1.6 (t -2.8), 1/8 -3.0 (t -3.6).
**Pretrained MLP** (`mlp_pre.py`), added before scoring because the learning curve says D is short of data: D first trained on 2009-2019 (daily ranks that exist there, everything
else at the middle), then trained on as usual from those weights, early stopping counting the pretrained state as epoch 0. Against D in the quick setup, same 3 seeds.
Pretrained MLP: 10.06, -0.40 against the same network from scratch (10.46; t -0.8): stops. The pretrained network itself, never shown a day after 2019 and only 28 of the 49 ranks: 9.52 (t 7.3), IC 0.094.
Ablation (4 seeds, all inputs 11.77, IC 0.108): without day/night tendency +0.7, recent returns -0.2, flows -0.8, volatility -0.4, volume +0.7, indicators -0.6, beta +0.1, market-wide -0.8;
no |t| above 1.6, but every removal lowers the IC (by 0.001 to 0.005). The families overlap; none is essential.
Learning curve, LightGBM (2 seeds): 11.46 on all days (equals `base` exactly); 1/2 -1.0 (t -1.7), 1/4 -1.1 (t -1.6), 1/8 -3.5 (t -4.3), where it is below ridge (8.0 against 8.8).
**Trees + ridge** (`leaves.py`, after He et al. 2014), the last idea, added before scoring: the trees of C stay, but a ridge relearns all leaf values together, shrunk toward
the old ones: (a) on all training days, (b) on the last 250 days only, so that the leaves follow the market while the splits keep the long memory. Penalty from
{1e2, 1e3, 1e4, 1e5, 1e6}, chosen each quarter by the correlation on the last 120 training days with trees that have not seen them. Same seeds 0-1 as the quick baseline.
Trees + ridge: relearning on all days +0.02 (t 0.1; IC 0.106); on the last 250 days +0.56 (t 1.97; 2022 +0.3, 2023 +0.3, 2024 +1.1; IC 0.108 against 0.107). The untouched trees equal `base` exactly.
Written before the next run: the same with seeds 2-9, everything else unchanged. If the gain of the ten-seed average is not positive with t >= 2 it was luck of two seeds.
No confirmation place is left, so even a pass is reported as "worth testing on new data", not as a recommendation.
Result with more seeds: seeds 2-9 12.09 -> 12.17, +0.08 (t 0.3); all ten 12.21 -> 12.10, -0.11 (t -0.4). The +0.56 (t 1.97) of seeds 0-1 was luck. Stops.
End of the search (2026-12-29, 19:47): 37 ideas in the second round, 49 in all, 5 confirmation tests, none passed. `lgbm_bag` with `beta_neutral_cap` stays the recommendation.

Contest scores promised above, one fit per stage, stage 1 / stage 2 (they decided nothing): random features 15.2 / 15.6 (A 13.1 / 12.5); weighted classifier as A 13.0 / 8.4,
as C 11.4 / 22.9 (C 11.0 / 21.1). C trained without black-swan days: 13.7 / 26.5, +2.6 (t 1.3) and +5.3 (t 1.3) against C; over the 1,168 backtest days -0.48 (t -1.3).
After an independent review of the draft the report also got: the correct GP settings (population 200, tournament 3, crossover 0.7), the fourth formula search (23,110 formulas, none accepted),
the rule "count from a raw-return ridge", C's last place in stage 1, and softer headings.

## Amendment 5, 2026-12-29 (21:55): mixing models by role
Written before any of these was scored. The user asked for more ways to combine *different* models, after "LightGBM ranks, ridge picks the cut"
(`cut_ridge`, a teammate's design) had matched the default rule but not beaten it. Known by now: everything above, including Table `decision.csv`
(all cut rules on `lgbm_bag`, 2023-2026) and every contest score.

**Part 1, a full grid: any model ranks, any model cuts.** Rankers (finished walk-forward scores): A `ridge_res`, C `lgbm_bag`, D `mlp_mse`, `attn_soft`, and `avg`
(mean of the daily z-scores of A, C, D). B is left out because its scores are out of sample only from 2024. Cuts: the default rule, 25/25, and learned ones, all trained on the same 29 day-level inputs as
`cut_ridge` and on days whose ranking was itself out of sample, refitted monthly, target = best share of 1s of the day:
| Cut model | Setting (one each, no tuning) |
|---|---|
| ridge | as `cut_ridge` |
| LightGBM | 100 trees, 4 leaves, learning rate 0.03, at least 50 days per leaf, half of the inputs per tree, 5 seeds |
| small network | 16 hidden units, L2 penalty 10, 10 seeds |
| nearest neighbours | mean best share of the 50 most similar earlier days |
| average | mean of the four shares |
| market model | LightGBM (same setting) predicts the market's own move from all days since 2020; stock i gets a 1 if beta_i x market + c x s_i > 0, c = slope of r_res on s on earlier out-of-sample days |
Read first as a design with two factors: the average effect of each cut over the five rankers, and of each ranker over the cuts, not the best cell of 40.

**Part 2, pipelines in which the models do different jobs.**
| Name | What it is |
|---|---|
| `stack_ridge` | ridge (alpha 3000) learns how to weigh the scores of six models (A, C, four networks) |
| `stack_lgbm` | LightGBM (100 trees) gets the six scores, their spread, beta and the 22 market-wide inputs: which model to trust, for which stock, when |
| `gate` | mixture of experts: a softmax gate on the 29 day-level inputs weighs the six models each morning, trained on the soft score, 5 seeds |
| `industry` | electronics, finance and all others each use the model with the best past score in that group |
| `vote` | majority of the 0/1 answers of A, C and D |
| `cascade` | C fixes its top 15 and bottom 15; the networks' average orders the 20 stocks in the middle |
| `dir_size` | one LightGBM predicts the direction of r_res (probability p), another its size; score = (2p - 1) x size. By-product: direction alone (`dir_only`) |
| `ridge_dir_size` | the same with a logistic regression on the ranks for the direction: a linear model and trees share the work |
| `winlose` | one classifier looks for the day's top 20% of stocks, another for the bottom 20%; score = the difference of the probabilities |
| `two_legs` | one LightGBM predicts the overnight gap, another gap + intraday; score = the difference |

Exploration only up to 2024-12. Part 1 and the first six pipelines need earlier out-of-sample scores to learn from, so they are scored on 2023-01 .. 2024-12 against `lgbm_bag` with the default rule. The last four are
new LightGBM fits: quick setup, 2022-2024, seeds 0-3 against the base with the same seeds.
**Confirmation:** at most two, 2025-01 .. 2026-10, once each. Bar to get there: t >= 2 against `lgbm_bag` with the default rule and positive in every year (the last four: t >= 2 over their base first,
then again in the full setup). Bar there: seven confirmation tests in all, so one-sided p < 0.05 / 7, t >= 2.45. After that decision the whole grid is computed for 2023-01 .. 2026-10 and the contest, for description only.
Expectation, said in advance: two years of days give a standard error of about 1 bps/day, and the perfect cut hardly correlates with anything known at 09:00, so most cells should be ties.

**Results of amendment 5, exploration (22:02).** Part 1: no cell beats C with the default rule at t >= 2 (best: attention ranks, LightGBM cuts, 13.2 against 11.7, t 1.3). Averaged over the five
rankers, no learned cut differs from the default (ridge +0.15, LightGBM -0.11, network -0.06, neighbours -0.01, average +0.13, all |t| < 0.3; market model -1.76, t -1.2). The learned shares hardly correlate with
the best share (-0.04 to 0.07). Part 2: `stack_ridge` +0.2 (t 0.4), `stack_lgbm` -0.9 (t -1.4), `gate` -0.6 (t -0.6), `industry` +0.1 (t 0.3), `vote` -0.3 (t -0.3), `cascade` +0.5 (t 0.9); `dir_size` +1.3 (t 1.7),
`dir_only` +1.0 (t 1.4), `ridge_dir_size` -0.8 (t -0.8), `two_legs` -0.3 (t -0.5): all stop. **`winlose` +1.46 (t 2.1), positive in all three years: takes the second step**, the full setup (monthly refits, seeds 0-4) on
2022-01 .. 2024-12 against `lgbm_bag`. It goes to 2025-01 .. 2026-10 only with t >= 2 there and a gain in every year. Written before that run.
Descriptive, asked by the user while the full setup was running (contest numbers, they decide nothing): C's one-fit total over the 29 sessions is 0.0613 = picking 0.0867 + market bet -0.0254. All 0s 0.1874, of which
0.1785 on five days (Nov 16, 19, 20, Dec 2, 4). C with all 0s on exactly those five days would have had 0.2121. In 29-day windows of the backtest C's total has median 0.035, best 0.087, below 0 in 1%; all 0s below 0 in 40%.

## Amendment 6, 2026-12-29 (22:07): a teammate's recency ridge, alone and as the cut
Written before any score of it was computed here. **What was seen first:** the teammate's own write-up. Their replay: 1.63 bps/day on 2023-01 .. 2026-08 (all 0s 3.19), 25.9 on Sep 1 .. Nov 12, 2026, 76.9 on the
29 contest sessions (all 0s 64.6). So this test is *prompted by a contest result*: its contest score is no evidence for it, only the backtest is.
**The model, as described there:** one ridge for the 50 stocks on the raw return, refitted every morning; weight of a day (1 + calendar days / 90)^-2; raw inputs standardized with the weighted mean and sd; penalty 1 on the
weighted mean squared error in percent, 0.1 of that on the recent-return inputs; answer 1 if the forecast is above 0. **Our rebuild** (`recency.py`) uses our 49 raw stock inputs and 22 market-wide inputs instead of their 63.
| Rule | Definition |
|---|---|
| `recency` | the rebuilt model alone |
| `cut_recency` | C ranks, number of 1s = how many stocks `recency` calls up (as `cut_rawridge`, with a market view that follows the last months) |
| `cut_recency_cap` | the same, kept between 18 and 34 like the default |
Scored like part 1 of amendment 5: 2023-01 .. 2024-12 against C with the default rule, bar t >= 2 and positive in both years, then 2025-01 .. 2026-10 with t >= 2.45. Settings as described by the teammate, no tuning.
Exploration, 2023-2024: `recency` 6.57 (against 11.65 for C; -5.1, t -2.4), `cut_recency` 8.41 (-3.2, t -1.7), `cut_recency_cap` 10.60 (-1.1, t -1.1). All stop: no confirmation. Later windows are computed from here on for description only.
Described afterwards. Rebuilt model, 2023-01 .. 2026-10: `recency` 5.37 (market part 0.00, picking 5.36), `cut_recency` 7.80 (-5.1, t -3.1), `cut_recency_cap` 10.97 (-1.9, t -2.2), C 12.87. Contest: 50.0 (market part 35.9), 42.5, 31.0, C 21.1,
all 0s 64.6. The rebuild is not a copy: on the teammate's windows it scores 5.1 / 9.2 / 50.0 against 1.6 / 25.9 / 76.9 in the write-up.
`winlose` in the full setup, 2022-2024: 13.24 against 12.57 for `lgbm_bag`, +0.68 (t 0.9; 2022 -0.7, 2023 +0.5, 2024 +2.3), IC 0.117 against 0.109; half and half +0.64 (t 1.4). Below the bar, stops. **Nothing of amendments 5 and 6 goes to
confirmation (22:11); C with the default rule stays.** From here on the grid and the pipelines are computed for 2023-01 .. 2026-10 and the contest, for description only.
Whole grid, 2023-01 .. 2026-10 (description): averaged over the rankers the seven cuts score 11.5 to 12.2 (|t| <= 1.1 against the default); averaged over the cuts A 10.5, C 12.2, D 12.0, attention 12.0, A+C+D 12.2. No pair beats C with the default rule
(12.87; A+C+D with the market model ties at 12.9, with sd 53). Contest: attention with the default rule 35.1, D with the network cut 37.8, C 21.1. End of this round (22:20): the recommendation does not change.

## Amendment 7, 2026-12-30 (01:20): the teammates' approaches on the same days; a new outline for the report
Written before any of this was scored here. The user asked for a new outline (0 terms, 1 the pool of inputs, 2 the approaches including the three
teammates', 3 analysis with day-to-day swings and a per-stock view, 4 recommendation). **Known by now:** everything above, and the teammates' own numbers:
per-stock SVM + Bayesian ridge 0.1029 (their validation) and 0.0162 (Phase 2); time-weighted grouped ridge 0.0103 (Phase 1, their selected setting) and 0.2193
(Phase 2 replay); two-layer ensemble 0.1322 and 0.0640; bagged network -0.0168 and 0.1249. So none of this can choose a model: it is description.

**Terms, fixed here.** *Train*: all days before the phase that is scored. *Validation* = Phase 1, 84 days (2026-06-01 .. 09-30), models fitted on days before
2026-06-01. *Test* = Phase 2, 29 sessions (2026-11-16 .. 12-24), models fitted on days before 2026-11-16 or refitted every morning, as each approach is defined.
*Black-swan day*: rule (2) above with k = 4. It flags Jun 9, Jun 26 and Jul 21 in validation and Nov 16, 19 and 20 in the test; the other days are *calm* days.
Scores on calm days are shown next to the full ones for every approach alike; the full score stays the headline.

**What is run.**
1. Every approach is scored from its 0/1 answers with one scoring code and our returns. E (per-stock linear committee, B13902047): the author's code, unchanged, with the
   author's data and date splits (three versions: per stock, pooled with three input groups, pooled with one group); for each version the vote rule with the highest
   validation total, which is how the author chose. F (time-weighted grouped ridge, B13901175): the author's daily scores from his repository; our rebuild (`recency.py`)
   only where answers per stock are needed. G (two-layer ensemble) and the bagged network (Cjien): the author's stored 0/1 answers. Check: our totals against theirs.
2. For every approach and both phases: total, sd of the daily score, worst day, share of days above zero, share of correct answers, the market bet and the stock-picking
   part of equation (1), the average number of 1s, and the total on calm and on black-swan days.
3. Roles with the teammates' models: C ranks and the number of 1s is taken from the answers of G, E or the bagged network. 113 days cannot rank rules; reported next to
   the grid of amendment 5, which stays the evidence.
4. Per stock: share of correct answers and total of each of the 50 stocks under every approach on the 113 days. One stock has a standard error of about 5 percentage
   points there, so the question "which stocks are predicted better by a model of their own" gets a longer test: E per stock against E pooled (same inputs, same learners),
   refitted at the start of every year 2022 .. 2026 on all earlier days, scored through 2026-10. Stated in advance: a stock counts as "better alone" only if its gain is
   stable, i.e. the gains of the 50 stocks in 2022-2023 correlate positively with their gains in 2024-2026 (Spearman, one-sided p < 0.05). Otherwise we report that the
   differences between stocks are noise. Our own earlier result points that way (hierarchical ridge, +0.35, t 0.9).
5. The recommendation is not reopened: the teammates' approaches have 113 out-of-sample days in common with ours, the backtest has 1,168.
Added 01:30, before it was scored: **black-swan removal for the teammates' models.** The earlier test covered A, C and D, whose target and rule already remove the market move. E and F predict the
raw return and answer by its sign, so they are the models that removal should matter for. Same rule (k = 4), flagged days removed from training only. E (all three versions): yearly refits 2022 .. 2026-10 and the
two phases, paired against keeping the days. F: our rebuild (`recency.py`), every morning from 2023-01, the two phases shown apart. Expectation, said in advance: little for E; for F removal should *hurt* in the test,
because its level is a time-weighted mean of recent market moves and the crash days of Nov 16, 19 and 20 are what turns that level negative. Reported whatever comes out; it decides nothing.

**Results of amendment 7 (2026-12-30, 02:00).** Totals in %, as in the report; all tables in `tables/team_*.csv`, the report's numbers are checked by `check_report.py`.
- *Check.* Our scoring gives each teammate's own totals to six decimals: E per stock 0.102881 (its 80 answered validation days) and 0.016197; G 0.132214 and 0.063956; H -0.016819 and 0.124883;
  all 0s -0.017129 and 0.187366. E has no answers on 4 validation days (its data file lacks them); they count as all 0s as on the contest site, which gives 9.07 on 84 days.
- *Totals, validation / test.* A 11.03 / 3.62, B 11.65 / 5.56, C 9.27 / 6.13, D 13.55 / 6.22; E per stock 9.07 / 1.62, E pooled with three groups 0.26 / 16.03, E pooled with one group 2.94 / 4.82;
  F (author's replay) 1.03 / 21.93, our rebuild 0.51 / 14.50; G 13.22 / 6.40; H -1.68 / 12.49; all 0s -1.71 / 18.74. Against C nothing is significant in validation (|t| <= 1.1); in the test
  F is ahead of C by 54.5 bps/day (t 2.1) and of all 0s by 11.0 (t 0.5).
- *Swings.* Daily sd: A to D 45 to 58 bps in both phases; E to H 72 to 114 in validation and 73 to 176 in the test; all 0s 116 and 199.
- *Parts of equation (1), test.* Picking: A to D +7.9 to +10.5, the others +0.8 to +6.1. Market bet: A to D -2.5 to -5.0; E pooled, F rebuild, G, H +3.2 to +13.8.
- *Black-swan days.* All 0s makes 11.9 of its 18.7 on the three flagged test days, F 10.3 of 21.9, H 9.0 of 12.5, G 7.0 of 6.4 (it loses 0.6 on the 26 calm days); A to D 0.3 to 1.1.
- *Black-swan removal for the teammates' models (the 01:30 addition).* E per stock +1.25 bps/day (t 2.3) over 1,083 days; E pooled -0.5 (t -0.4) and -0.8 (t -0.5); F rebuild -0.10 (t -0.1) over 922 days,
  +2.0 in validation and -2.0 in the test. **The expectation was half wrong:** we expected little for E and a loss for F in the test. E per stock gains, which fits its small per-stock training sets
  weighted by |r|; F loses in the test as expected, but not significantly.
- *Roles.* With C ranking and the number of 1s taken from another model, validation / test: fixed rule 9.27 / 6.13; E per stock 10.54 / 6.47; E pooled 2.21 / 15.10; G 7.75 / 8.41; F rebuild -2.32 / 12.31; H -3.29 / 10.37.
  Sums over both phases 7.1 to 17.3 against 15.4 for the fixed rule: no borrowed count is distinguishable from it.
- *Per stock, 113 days.* Accuracy of single stocks runs from 37% to 67%; the spread across stocks (sd 3.9 to 6.4 points) is about what coin flips give (4.7). Too short to say anything about single stocks.
- *Per stock, 1,083 days (yearly refits of E).* E per stock 7.01 bps/day (t 6.1), pooled with three groups 2.38 (t 1.3), pooled with one group 7.04 (t 3.9); C on the same days 13.45. Per stock against pooled-three-groups +4.63 (t 2.7),
  higher on 30 of 50 stocks. **The pre-stated test fails:** the gains of 2022-2023 and of 2024-2026 have a rank correlation of +0.10 (one-sided p 0.24), so we do not name stocks that are "better alone".
  Sensitivity, looked at afterwards: the split point matters (+0.06 at 2023, +0.49 at mid-2024, +0.45 at 2025); the report says so. The gain is the stock's own base rate (correlation 0.87 with the difference in the share of 1s
  times the stock's mean return). Against C the per-stock model is higher on 12 of 50 stocks, with no persistence (-0.07).
- *Fit times.* E 1.4 s for 300 models, F 0.24 s (author), G about 41 s and H about 16 s (the authors' estimators and settings, timed by us on our rows of the same shape).
- *Recommendation.* Not reopened, as planned: C with the fixed rule. The report was rewritten in the new outline; the old one is kept in `reports/final_report_backup_1229/`.

**Presentation of the report, 2026-12-30 (02:40). No new experiment.** The report is written as one team's work, so it no longer separates the approaches by who built them. The two ridges are
one approach now: the ridge on daily ranks stays (A), and the ridge on the 12 mined formulas is reported in the factor-mining paragraph only. The report therefore has seven approaches and new letters:
A ridge, B LightGBM (C above), C MLP (D above), D linear committee (E above), E daily ridge (F above), F two-layer ensemble (G above), G bagged network (H above). Everything above this note keeps the old letters.
Ranges quoted for the fixed-rule approaches were recomputed without the formula ridge (for example stock picking in the test +7.9 to +9.5 instead of +7.9 to +10.5). The recommendation is unchanged (LightGBM, now B).
The copy of the committee's code moved from `teammates/E/` to `committee/`.

**Presentation of the report, 2026-12-30 (03:05). No new experiment.**
- Section 0 now defines the words the report uses for market days: a black swan is a *crash* if the market falls and a *jump* if it rises, every other day is *calm*, and a phase is a *market without trend* or a *falling market*.
  Of the 23 black swans 15 are crashes and 8 are jumps. Validation has two jumps (Jun 9, Jul 21) and one crash (Jun 26), the test has three crashes.
- Sections 3 and 4 are rewritten so that each paragraph asks one question and answers it in its first sentence. Lists of single numbers became ranges where the single values are in a table
  (for example the six approaches on which leaving out black swans changes the backtest by less than 1 bps/day, |t| <= 1.3).
- One statement is new and was computed for it: paired against LightGBM in the test, only the daily ridge (t 2.1) and the per-stock committee (t -2.0) stand out, and every other approach has |t| below 1.6.
- The reference list went from 26 to 16 entries. It keeps the methods and packages the seven approaches use and drops the references behind side remarks and failed ideas.
- `check_report.py` finds a paragraph by its label (`\label{p:...}`) instead of by its heading, so headings can be reworded freely.

**Presentation of the report, 2026-12-30 (03:40). No new experiment.**
- Sections 1 and 2 are rewritten as running text. Each opens with a small worked example, has numbered subsections, says why an approach exists before its settings, and keeps only the settings needed to rebuild it.
  The numbers of the tried variants (other targets, XGBoost, CatBoost, attention network, soft-score loss) left the text. The text now says that none was significantly better,
  and `check_report.py` asserts this (the largest t against the plain version is +1.2, for the MLP with the soft-score loss).
- Table 1 lists the eight families of the 120 core inputs with their count, examples and share of LightGBM's SHAP values (`tables/importance_family.csv`, the year before the test). A new Table 2 lists the four sources of mined formulas and how many passed (9, 5, 3, 0).
- Section 5 is the repository link only. Package versions, seeds, the notes on joint scoring and the checks moved to `README.md` ("Versions, seeds and checks").
- Figure 1 names three lines (LightGBM, daily ridge, all 0s) and draws the other approaches in grey, with black swans as grey bands. Its third panel is now the test total split into market bet and stock picking.
  Figure 2 shows LightGBM's accuracy per stock, sorted, against the band that coin flips give, on 113 and on 1,083 days, next to the own-model gain in two periods.

**Presentation of the report, 2026-12-30 (03:55). No new experiment.**
- Section 0 says at its top that its names are our own. Data: each scored period states what its models are trained on (validation: the days before Jun 1, test: the days before Nov 16,
  backtest: for each month the days before that month, so a day is scored first and used for training only afterwards).
  Metrics: the list keeps only what a reader cannot guess (the bps unit with an example, how the total relates to the contest's average score, mean÷sd, the t-statistic).
  Kinds of days: black swan, crash, jump and calm day are marked as our own definitions, with the reason for setting black swans apart (we treat them as unpredictable).
- Section 3, "How much do black swans decide?", now answers first: a great deal. The three crashes carry about half or more of the test total of every sign-rule approach,
  the same bet lost on the black swans of validation, and only A to C do not depend on them. `check_report.py` asserts the "about half or more" (above 45% for D2, E, F, G and all 0s).
- Two paragraphs left the report because they are not about the seven approaches: black swans left out of training, and the 49 further ideas. Their numbers are still computed by `check_report.py`
  and printed as "paragraph not in the report". The text is in commit 52081cf.
- The fixed rule is written as three numbered steps. The title and the Workload section carry the four student IDs.

### 04:10 Dec 30: interpretability inside the analysis (presentation, plus one read-out of stored values)
The paragraph "Which approaches can be read?" is cut to a short answer and its facts move to the results they explain. One read-out, no refit and no new model: the level `a` of E* that `recency.py` already stored each morning (`cache/mix/recency_level*.pkl`). Fixed before looking: report its sign and size on validation and test days and how closely the day's count of 1s of E* follows it. Purpose: to show that the market bet of the daily ridge can be read from one number. No choice in the report depends on the result, and it is reported whatever it is.

### 04:20 Dec 30: Section 3 explains extremes from the design of each approach (presentation, plus read-outs of stored scores)
Each analysis paragraph now names the largest or smallest value of a metric and explains it from how the approach is built. Read-outs only, from `tables/team_daily.csv` and stored answers, no refit: (1) how closely each approach's daily score follows that of all 0s over the 113 scored days (correlation), as a measure of how much of it is a bet on the market, (2) the worst test day of each approach, the market move and the count of 1s on that day. Fixed before looking: both are reported as they come out, and no choice in the report depends on them.
Results of the two read-outs (04:10 and 04:20), as they came out. Intercept of E*: validation mean -5.6 bps (below zero on 74 of 84 days), test mean -17.4 bps (below zero on all 29 days), -2.1 bps on the morning of the first crash and -14.9 to -23.6 on every day after the third. Within the test its day-to-day link with the count of 1s is weak (correlation -0.09), so the report only says that it shifts all forecasts and reacted to the crashes. Correlation of the daily score with that of all 0s over the 113 days: A +0.18, B +0.20, C -0.05, D1 +0.57, D2 +0.98, D3 +0.73, E* +0.53, F +0.70, G +0.83. Worst test days: D2 -253 bps on a market rise of 253 (Nov 23), E* -208 on +208 with no 1 (Dec 3), G -264 on +294 with three 1s (Dec 16), F -344 on +253 with 17 ones (Nov 23, so F lost mostly on picking, which the report does not explain). Section 3 was then rewritten around extremes, Table 5 keeps only the counts copied from other approaches, four textbook-method references were dropped (scikit-learn stays cited), and spacing around floats was widened.

Dec 30, 04:50. Final read of Section 2 against the code (no experiment, no number changed). Each of the seven descriptions was compared with the code that produced its answers: `src/core/decisions.py` and `src/methods/` for A to C, `committee/src/` for D, the daily ridge repository (grid and replay scripts) for E, and `evalkit.GB2v5` and `nn.BaggedNN` for F and G. No fact was wrong. Wording that left the structure open was made explicit: what the fixed rule does outside 18 to 34 ones, which of C's inputs are standardized, how D's two models and three groups become one answer in each of D1, D2, D3 (D1 the group farthest from zero, D2 at least two of three, D3 its single merged group), that E is trained on the 50 scored stocks with 63 + 7 night-session inputs and an intercept equal to the weighted mean of past returns, that F is two layers with separate inputs and targets (two rows in Table 3) and that F and G are fitted once for validation and daily in the test. To stay within seven pages, optimizer settings of C, F and G were dropped from the text (they are in the code), reference [11] lists its authors as "et al.", and one sentence each in the scalability bullet and in the "Steady" bullet was shortened without changing a number.
