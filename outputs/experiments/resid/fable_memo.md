# Residual mining: red-team, diagnostic design, next experiments (Fable, Nov 12)

Read-only review. The only numbers computed here come from cached predictions in
`outputs/backtests/` (50 scored stocks, 2024-01..2026-10, 683 days), with small pandas scripts.
They are test-window numbers from about 60 comparisons: use them to design, not to claim.
No panel, backtest or miner was run. `data/factors/report_resid/control.pkl` did not exist yet
(the control job was at 2025-07), so nothing below uses the real control file.

## 0. Bottom line

1. **"IC beyond the control" is not zero for a redundant factor.** The control is a noisy
   estimate of what the 120 features know. Anything correlated with the true signal looks
   incremental against it. Evidence (test window, IC of model X's ranks after regressing out
   `lgbm_res_bag`'s ranks):

   | X | inputs | IC beyond `lgbm_res_bag` (NW t) | beyond lgbm + mlp + ridge on the 120 features |
   |---|---|---|---|
   | `mlp_res` | the same 120 features | 0.033 (4.2) | – |
   | `ridge_res` | the same 120 features | 0.019 (2.4) | – |
   | `xgb_res_bag` (score ρ 0.97 with control) | the same 120 features | 0.014 (2.1) | – |
   | LightGBM bag, official pool + 27 **noise** columns | pool | 0.029 (4.6) | 0.018 (2.9) |
   | LightGBM bag, official pool | pool | 0.035 (5.7) | 0.023 (3.8) |
   | ridge, official pool | pool | 0.034 (4.9) | 0.024 (4.2) |
   | ridge, official + 27 Phoenix | pool | 0.036 (5.1) | 0.024 (4.3) |

   A model on the same inputs scores 0.033 "beyond the control". So a gate, a miner target or
   a diagnostic built on that statistic will reward re-expressions of the existing features,
   and the diagnostic will label them "usable but unused". This is the main flaw in the design.
2. **What the factors add once that is controlled for is small.** Ridge on official + 27
   Phoenix, beyond {lgbm, mlp, ridge on features, ridge and LightGBM on the official pool}:
   0.009 (t 1.7). Official pool beyond {lgbm, mlp, ridge on features, ridge on the hand pool}:
   0.017 (t 3.1; 0.017 / 0.019 / 0.016 by year). An extra 0.017 on a base of about 0.105 is
   +1.3% IC, roughly +0.2 bps.
3. **The test window cannot resolve the gains at stake.** Paired bps differences have a
   standard error of about 0.75, so t 2.5 needs about 1.9 bps. Paired IC differences are about
   twice as sensitive: an equal rank blend of lgbm + mlp + pool-LightGBM has IC 0.1086 vs
   0.0985 (+0.010, t 3.5, positive every year), yet under a median-split rule its bps gain is
   +0.5 (t 0.7). The realistic payoff of residual mining is +0.2 to +0.5 bps. It will not be
   provable in bps, and over 28 Phase 2 days (daily score sd about 38 bps, so se about 7 bps)
   it is irrelevant to the outcome.
4. **Recommendation.** Keep Phase 2 on `lgbm_res_bag_cap`. Run residual mining as a report
   experiment whose question is "is there information beyond the features, and why can't the
   model use it", with the null calibrated on known-redundant columns (section 2) and a
   composite-level gate on 2023 instead of per-factor Bonferroni.

## 1. Red-team of the residual-mining design

### 1.1 Cross-fitting in the mining years
- **Not a label leak in the direction that matters.** A 2021–22 model scoring 2020 uses 2020
  rows' features, which only look back. The 250/500-day features of 2021 training rows contain
  2020 returns, but as inputs for 2021 targets, so they cannot reproduce 2020 targets. The
  21-day purge is enough for label overlap (the target is one day).
- **The real problem is mismatch, and it biases the gate towards admitting redundant factors.**
  (a) The cross-fitted copies train on about 46k rows; the walk-forward control trains on
  100k–165k. The mining-years control is therefore noisier, and by point 0.1 a noisier control
  leaves more "incremental" IC for every redundant factor. (b) It is non-causal: it knows each
  stock's 2021–22 behaviour when scoring 2020, so on slow, stock-identity-like signals it is
  stronger than a deployable model. The two errors have opposite signs and differ by factor
  speed: fast factors are over-credited, slow ones under-credited.
- **Stage 2 inherits the mismatch.** A ridge trained on rows where CTRL is the weak
  cross-fitted score and applied where CTRL is the stronger walk-forward score will
  under-weight CTRL and over-weight the factors.
- **Fixes, in order of value.**
  1. Measure it first: control IC by year and by `how` (crossfit / walk_forward) from
     `control_long.pkl`. If cross-fitted IC is below about 80% of the 2023 walk-forward IC, the
     mismatch is material.
  2. Use 12 quarterly folds instead of 3 yearly ones (each copy trains on about 2.75 years,
     about 64k rows, same purge). At about 5 s per fit this is cheap.
  3. Use a control *set*: `lgbm_res_bag` + `mlp_res` + `ridge_res` on the same 120 features,
     all cross-fitted, all regressed out. That removes a large part of the control noise (the
     placebo's 0.029 drops to 0.018) but not all of it, which is why section 2 calibrates the
     null empirically.

### 1.2 Trial count for the replay
- The 1,900 candidates are survivors of roughly 30k–46k evaluated formulas (GP 5,064,
  Phoenix 23,110 including tuning, Fable 179, hand 62, random 593). The earlier selection used
  the same mining-period returns, so it is correlated with the new statistic. Counting 1,900 is
  optimistic; pass `n_trials` explicitly as the sum of the original searches. The cut moves
  from about 4.2 to about 4.8, and fresh GP / Phoenix runs add to the same family.
- **Bonferroni per factor is the wrong tool here; it has almost no power.** Daily IC sd is
  about 0.21. With about 490 usable mining days (250-day windows) the standard error is 0.0095,
  so a cut of 4.8 needs an incremental IC of about 0.045 (0.037 with all 735 days). A factor
  with 0.045 of truly new IC on top of a 0.10 model would be worth more than 1 bps alone.
  Plausible new factors have 0.005–0.02 and can never pass. What can pass is a strong
  standalone factor whose "incremental" IC is control noise (a redundant factor with standalone
  IC 0.09 keeps about 0.02–0.03).
- **Written prediction:** from an empty pool, the first admissions will be gap-reversal and
  short-term-reversal re-expressions of the top features, and the pool will stay under about
  5 members.
- Gate the **composite** instead (section 4, E2): 30 factors with 0.01 of new IC each and low
  mutual correlation give a composite of 0.03–0.05, which 2023 can detect (se 0.013).

### 1.3 Empty pool or official pool
- For the scientific question (what do miners add beyond the model), the baseline must contain
  everything already known: control set + F0099, with the null calibrated as in section 2.
  Starting empty is then fine.
- For the stack, re-admitting known strong factors next to CTRL helps only because it
  de-noises CTRL (it is ensembling). That gain must not be credited to "new factors".
- The planned null arm "control + F0099 only" is too weak: it gets no de-noising. The right
  null arm is **control + a composite of known-redundant columns** (the hand library, which is
  the original features as formulas, or the 120 feature ranks), built by the same pipeline.
  Report "new factors" as arm B minus that arm A.

### 1.4 Pooled ridge on ranks as stage 2
Sensible in form, with four changes:
1. Do not shrink CTRL like the other columns. Either leave it unpenalized or fit the factors on
   the target minus b × CTRL.
2. Use `xs_CTRL` only. The raw score's scale changes with every retrain.
3. Keep the free parameters few. The effective sample is about 23 stocks × days, about 5.6k per
   year. Preferred form: score = rank(CTRL) + γ × rank(composite), with the composite's weights
   fitted on the mining years and one scalar γ chosen on 2023.
4. Because of 1.1, either train stage 2 only on walk-forward rows (2023 on; thin, so few
   parameters) or fix the cross-fit first.

### 1.5 Null and comparison set under test-window reuse
- Null for a factor: the beyond-control IC that known-redundant columns with the same
  standalone IC show in the same period (section 2). Not zero.
- Null for the stack: arm A above. Baseline: `lgbm_res_bag` with 20 seeds (a 5-seed bag still
  carries about 0.8 bps of seed noise, which is the size of the effects sought).
- 2023 is not clean for the stack if the per-factor gate also uses 2023 (members are selected
  on it). Use 2023 for exactly one thing: the composite gate.
- One test look, pre-registered: primary metric paired daily IC difference (NW t ≥ 2.5 and
  positive in each of 2024, 2025, 2026); bps difference must be ≥ 0 but is not required to be
  significant. Say in the report that IC is used because bps cannot resolve under 2 bps, and
  that IC and bps can disagree (e.g. `mlp_res` has IC 0.101 against the bag's 0.0985 but scores
  10.8 against 13.0 bps over 2022–26).

## 2. The decisive diagnostic for the user's question

The user's tree: the model can't learn it, or the factors don't work (decayed, or dead). Add:
redundant. Each branch has a measurable signature.

**Compute** (extend `scripts/factor_diagnostic.py`; all of it on mining 2021–22 and validation
2023; test years are filled in once, after the rule below is fixed):
- For every column in four groups: (i) the ~50 `xs_` feature ranks, which are redundant by
  construction; (ii) 27+ pure-noise columns; (iii) random-control formulas; (iv) each miner's
  candidates.
- S = standalone IC; R = IC beyond {F0099, control set}.
- Fit the **redundancy line** R = b × S on group (i), per period. b estimates the control's
  unreliability (expect 0.2–0.35). Excess E = R − b × S.
- Per miner: the composite's E (ridge weights from mining years, evaluated in 2023).

**Reading, fixed in advance:**

| branch | signature | what the existing numbers say |
|---|---|---|
| dead (never real) | S in 2023 ≤ 25% of mining S, or sign flips | No: 73–99% of candidates keep their sign in test |
| decayed by selection | a miner's retention (test S / mining S) clearly below the unselected hand library's | No: hand 0.62, random 0.67, GP 0.56, Fable 0.55, Phoenix 0.76. Everything lost 25–45% after 2020–22, features included, and the model on them still scores 13 bps |
| redundant | S > 0 but composite E in 2023 has t < 2.5, or is not above group (iii)'s | Mostly yes for Phoenix-27 (0.009, t 1.7 beyond the other models) |
| new information the model can't use | composite E ≥ 0.03 with t ≥ 2.5 in 2023, above groups (i) and (iii), while `lgbm_plus` gains nothing and a linear stack does | Small yes for the Fable + GP part of the official pool (0.017, t 3.1 on test) |

**The estimation cost, for the user's "complex enough to learn everything".** Capacity is not
the limit; sample is. Signal R² is about IC² = 1%. Effective rows are about 23 per day, so
about 25k in a 3–4 year window. Each fitted direction costs about 1/N_eff = 0.004% of variance,
which is 0.4% of the whole signal. 27 useless columns then cost about 11% of R², about 5% of
IC, about 0.7 bps; the placebo measured −0.88. A column pays for itself only if its new IC
exceeds about √(1/N_eff) ≈ 0.006, and in practice about 0.01 because trees fit linear effects
inefficiently. Most mined factors' excess IC is below that. So the answer is "all three, with
sizes": not dead, decayed about as much as everything else, mostly redundant, and what is new
is below the per-column price a tree pays.

## 3. Ideation, ranked by expected value per compute hour

### 3a. Letting trees use many weak linear signals
1. **One cross-fitted ridge composite as a single LightGBM input (120 + 1).** A column costs
   about 0.03 bps, so one is nearly free, and the linear aggregation is done where it is
   efficient. The composite must be out-of-fold in the training rows. Expected +0.2–0.5 bps.
2. **Linear first, trees on the remainder.** Ridge on feature ranks + factors, then LightGBM
   with that prediction as `init_score`. Trees then spend splits only on interactions. Same
   expected size; one extra fit.
3. **20-seed bag.** Mostly a measurement gain: seed noise 0.8 → 0.4 bps in every comparison.
   Do this before anything else is compared.
4. **`colsample_bytree` 1.0 or `feature_fraction_bynode`, larger `min_child_samples`,
   `extra_trees`.** Free to try; your own number is +0.1 to +0.5 (t ≤ 1.1). Tune on 2023 only.
5. **Rank blend of different learners on the same information** (lgbm + mlp + pool LightGBM):
   IC +0.010 (t 3.5) but bps +0.5 (t 0.7), and `ens_res` already scored below the bag in bps.
   Worth one paragraph in the report as the IC/bps gap, not a Phase 2 change.
6. **Monotone constraints on mined columns** (sign from mining years): removes half of the
   noise splits for those columns. Small, cheap.
7. **Low value:** `linear_tree` (120 coefficients per 1,000-row leaf: variance explosion unless
   `linear_lambda` is huge, at which point it is idea 2), early stopping on a time fold (the
   stopping point is itself noise at R² 1%), more column dropout (the placebo says column
   subsampling is part of the cost).
8. **Open question worth more than any of the above:** the loss. L2 on raw returns is driven by
   tail days, the score is sign × raw return, and IC and bps disagree across learners. A Huber
   or rank-target variant of `lgbm_res_bag` is a one-line change. Check whether it was among
   the 64 configurations already tried.

### 3b. Where new information is likely
The 120 features cover: bar shape, 5–60 day momentum, intraday and gap means over 5–500 days,
volatility, relative volume and trade count, four institutional flows (1 and 5 day), foreign
holding, RSI / MACD / ATR / Bollinger, market breadth, S&P / Nasdaq / KOSPI / TAIEX returns,
VIX, futures open interest, day of week, betas to the market and to Nasdaq.

- **The data has no margin, short-sale, securities-lending or day-trading fields.** The brief
  lists margin, but `src/core/fields.py` (F0001–F0040) and `data/live/market/*.csv` have none.
  These are the most likely source of information the features lack, day-trading share above
  all (day traders must close by the end of the session, which is the target interval). Needs
  a data pull, so not before Phase 2.
- **Industry-relative anything.** Features have no industry information; `ind_rel_ret2` and the
  industry-demeaned close-vs-VWAP both got in. Extend to industry-relative flows and volume.
- **Closing pressure (close vs VWAP).** New relative to the features, found by Fable; fix the
  ex-dividend distortion with a raw close.
- **Single-name US links.** Features have Nasdaq only. SOX, NVDA, AAPL, AVGO, MU, SMCI, DELL
  with stock-specific sensitivities are covered by a handful of Fable formulas; a multi-name
  version (rolling regression of the stock's intraday return on several US names, fitted value
  for last night) is one composite column rather than ten weak ones.
- **Calendar and events.** No date operator exists, so nothing here has been tried: futures
  settlement day, the monthly-revenue deadline (10th), ex-dividend days, month end. These are
  market-wide unless interacted with a stock sensitivity.
- **State-dependent fixed effect.** Each stock's average intraday rank conditional on the sign
  of last night's US move or of yesterday's market move. The fixed effect is the strongest
  signal and is used unconditionally.
- **Unlikely to add:** more 5–60 day transforms of price and volume (most of the 1,900
  candidates; Phoenix-27 adds 0.009 beyond the other models), foreign flows in any form,
  liquidity, lottery and volatility families (Fable's dead ends), peer lead-lag.

## 4. Next experiments, decision rules written first

**E1. Calibrate the null (minutes; no test data).** S and R for the feature ranks, 27 noise
columns, random-control formulas and the 1,900 candidates, in mining and 2023; control IC by
year and by `how`.
- If b (mining) > 1.5 × b (2023), or cross-fitted control IC < 80% of the 2023 walk-forward IC:
  switch to quarterly folds and the three-model control set before mining anything.
- If b ≥ 0.15 in 2023: the plain "beyond control" statistic is declared biased and every later
  rule uses excess E.

**E2. Composite gate on 2023 (the decisive one).** Per miner and for all candidates: take the
top 30 by mining-years E, ridge weights from mining years, evaluate the composite's IC beyond
the control set on 2023. Same pipeline for the feature ranks (null arm) and random-control
formulas.
- "New information exists" only if composite IC beyond control ≥ 0.03 with NW t ≥ 2.5 **and**
  it beats the null arm with paired t ≥ 2.
- Otherwise: conclude redundant, do not launch fresh GP / Phoenix runs on the residual target,
  write it up.

**E3. Stack, one test look (only if E2 passes).** score = rank(CTRL) + γ × rank(composite),
γ from {0.25, 0.5} chosen on 2023. Arm A: composite of the hand library. Arm B: residual-mined.
- Claim "stacking helps": B vs 20-seed `lgbm_res_bag`, paired IC t ≥ 2.5, positive each test
  year, bps difference ≥ 0.
- Claim "new factors help": B vs A, paired IC t ≥ 2.
- Phase 2 changes only if the bps difference itself has t ≥ 2. Expect that it will not.

**E4. Composite as one tree input (independent of E2).** 20-seed bags of 120 + 1 cross-fitted
composite (official-pool factors), 120 + 1 noise column, and 120 alone.
- Idea confirmed if (120 + composite) − 120 has paired IC t ≥ 2.5 and (120 + noise) − 120 is
  within ±0.3 bps.
- If the noise column alone costs more than 0.3 bps, the per-column cost model in section 2 is
  wrong and needs rethinking.

**E5. Prediction check on the strict replay (free, if the replay is run anyway).** If more than
half of the admissions from the empty pool have |ρ| ≥ 0.5 with one of the ten strongest feature
ranks, that confirms point 0.1 on the real gate and is a figure for the report.

## 5. Caveats on this memo's own numbers
- Test window, 50 stocks, ranks against raw open→close return (ranks equal those of the
  day-demeaned return, not exactly `r_res`); about 60 comparisons were looked at.
- bps figures use a median split (25 ones per day), not the beta-neutral rule: `lgbm_res_bag`
  is 13.3 under it against 13.1 officially.
- The per-column cost arithmetic is a back-of-envelope estimate that happens to match the
  placebo; E4 tests it.
