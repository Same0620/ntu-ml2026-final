# Red-team review: "the model has no market view" (2026-11-16)

Scope: is it a flaw that the Phase 2 file (`lgbm_res_bag_cap_up`: beta-residual target, beta-balanced
0/1 rule, one all-1s gate) cannot take a view on the day's market direction? Prompted by Nov 16
(market -4.6%; our file -52 bps, a teammate's ridge file with 6 ones +415 bps).

Scripts and outputs: `outputs/redteam/fable_2026-11-16/` (`PREREG.md` written before the look, `fit.py`,
`analyze.py`, `nov16_and_tournament.py`, `posthoc.py`; `results.txt`, `results_nov16_tournament.txt`,
`daily.csv`, `counts.csv`, `summary.csv`). No file outside that folder and this memo was changed.

**"Verified" = I computed it here. "Suspected" = reasoning only.** Unless marked otherwise, every
number below is verified on the walk-forward 2022-01..2026-10 (1,168 days, monthly refits), in bps
per day, with Newey-West t (lag 5).

## Verdict

**Not a flaw in expected score; a deliberate trade of tail outcomes for a higher and steadier mean.
It mattered a lot on one day and will matter little on average.**

- The prize is large in principle: a perfect daily market call is worth 56 bps/day, four times our
  whole score (14.3). So the user is right that the market term dominates the metric.
- The achievable forecast is weak: the best pre-09:00 market forecasts here correlate about 0.11 with
  the day's move. Used all-in, that earns 5.7 bps/day, less than the 13-14 bps of stock picking it
  replaces. Mixed with the stock picking, every form I tested, and every form the team tested
  before, scores between -4 and +0 bps/day against the default. None is better.
- A model built like the teammate's (ridge on raw returns, sign rule, market inputs included) scores
  **10.9 vs 14.3 bps/day** (difference -3.3, t -1.8), with daily sd 60 vs 42, P(28-session total < 0)
  14% vs 2.4%, and worst-10-day sum -1,777 vs -1,202. It does have a real market-timing part
  (+4.0 bps/day, t 2.7, positive in all five years), but it pays about 7 bps of stock picking for it.
- Nov 16 was not forecast by anything here. The same raw ridge, refit through Nov 13, puts 19 ones in
  the Nov 16 file (+227 bps) with an average predicted move of -5 bps: a routine short lean, not a
  crash call. Such a model has 10 or fewer ones on 27% of all days.
- Where the design does deserve criticism: (1) it is not neutral in a crash (59% ones on average; a
  count-long file on a day when everything falls); (2) its only market bet, the all-1s gate, makes
  crash days worse (12 vs 37 bps on days at or below -2%) and is itself unproven (+1.1 bps/day, t 1.5).
  Both were known; neither has a tested fix that keeps the mean.

**Recommendation: keep `lgbm_res_bag_cap_up` for Nov 17 and the rest of Phase 2.** Switching to a
raw-return file costs about 80-90 bps of expected total over 28 sessions and raises the chance of a
negative total from 2% to 14%. It only makes sense if the team's sole goal is a top-3 finish (section 4).

## 1. How much can a market view be worth?

score_t = m_t x (2 x share of 1s - 1) + stock picking. m_t has mean -3.3, sd 76.3, mean |m_t| 56.3 bps.

| | bps/day |
|---|---|
| Perfect sign of m_t, all 1s / all 0s every day | 56.2 |
| Perfect sign, 10 or 40 ones chosen by our ranking | 37.8 |
| Perfect sign, our capped file's count +-5 | 22.8 |
| Our default (no daily market view) | 14.3 |
| Our capped file without the gate | 13.2 |

A forecast that is not perfect (simulated: m_hat = rho x m + noise, only its sign used, a bet every
day, 30 draws per rho):

| rho = corr(m_hat, m) | sign right | all-in | 15 / 35 ones by our ranking | capped count +-5 |
|---|---|---|---|---|
| 0.50 | 65% | 28.3 | 20.4 | 17.3 |
| 0.30 | 59% | 17.5 | 16.9 | 15.5 |
| 0.20 | 56% | 11.5 | 15.0 | 14.2 |
| **0.10** | **53%** | **6.5** | **13.2** | **13.2** |
| 0.05 | 51% | 2.8 | 12.1 | 12.6 |
| 0.00 | 50% | 0.0 | 11.0 | 11.9 |

- Leaning the count on a coin flip costs 1-2 bps/day (stock picking is lost when the count is lopsided).
- Break-even against the neutral file (13.2) is at rho of about 0.10. A view pays +2 bps/day at rho 0.2
  and +4 at rho 0.3.
- What we can actually forecast (walk-forward, refit monthly):

| forecast of m_t | corr | rank corr | sign right | all-in on its sign | corr by year 2022..2026 |
|---|---|---|---|---|---|
| MarketRidge (12 overnight inputs) | +0.108 | +0.059 | 53.1% | +5.7 (t 2.6) | .12 .07 .07 .27 -.05 |
| us_rev (Nasdaq reversal) | +0.068 | +0.040 | 51.4% | +2.8 (t 1.3) | .11 .03 .02 .09 .07 |
| raw ridge with market inputs, daily mean prediction | +0.112 | +0.068 | 51.1% | +6.0 (t 2.7) | .12 .07 .13 .23 -.01 |
| our model's daily mean score | -0.084 | -0.035 | 51.1% | -2.6 (t -1.2) | all negative |

  Without the 10 biggest market days MarketRidge's correlation falls to 0.062 (all-in +4.5, t 2.3).
  The pre-open study's own regression had corr 0.06 out of sample (2020-26) and about 0.02 in 2023-26
  (their number, not recomputed).
- So the realistic rho is 0.06-0.11: at or below break-even. **Realistic value of a market view:
  about -1 to +1 bps/day, against a maximum of 56.** (The +1 end is suspected, from the table above; the
  tested forms in section 3 all came out at or below 0.)
- There is some predictability. The team's statement that the market cannot be predicted is too
  strong; the accurate statement is that it is predictable at about 1% of variance, which is not
  enough to pay for the stock picking a bet displaces.

## 2. A model like the teammate's, backtested

Pre-registered (`PREREG.md`): 4 refits and 3 derived variants, judged against the default on the same days.
Baseline check: my default reproduces 14.29 bps/day exactly.

- `ridge_r_xs`: the repo's RidgeMethod on target r (per-day rank inputs only), rule sign.
- `ridge_r_all`: ridge on r with all 120 inputs incl. the market-wide and US overnight ones
  (standardized, alpha 3e3), rule sign. My best guess at the teammate's setup.
- `ridge_r_all_hi`: the same with alpha 3e5.
- `lgbm_r_bag`: our LightGBM (5 seeds) on target r, rule sign.
- H1 / H2: our ranking with the count of 1s taken from `ridge_r_all` / `lgbm_r_bag`.
- H3: `ev+ridge` on our scores (1 iff beta x MarketRidge forecast + score > 0).

| | bps/day (t) | vs default (t) | sd | market part (t) | picking | ones: mean / sd | P(28-total < 0) | worst day | worst 10 | 2022 / 23 / 24 / 25 / 26 |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 14.29 (11.1) | | 42.0 | +1.0 (1.1) | 13.3 | 30.7 / 5.7 | 2.4% | -270 | -1,202 | 17.0 / 11.3 / 12.0 / 12.1 / 20.0 |
| cap, no gate | 13.19 (12.9) | -1.10 (-1.5) | 35.1 | -0.8 (-1.7) | 14.0 | 29.7 / 4.3 | 0.7% | -101 | -826 | 14.4 / 11.3 / 12.0 / 10.4 / 18.9 |
| ridge_r_xs, sign | 10.59 (8.0) | -3.70 (-2.3) | 49.0 | +0.3 (0.7) | 10.3 | 21.7 / 3.6 | 7% | -235 | -1,472 | 7.5 / 10.3 / 11.6 / 9.4 / 15.1 |
| **ridge_r_all, sign** | **10.95 (6.0)** | **-3.34 (-1.8)** | **59.6** | **+4.4 (2.9)** | **6.5** | **22.0 / 14.5** | **14%** | **-286** | **-1,777** | 13.6 / 8.3 / 13.0 / 9.6 / 10.0 |
| ridge_r_all_hi, sign | 10.14 (5.8) | -4.15 (-2.3) | 62.1 | +3.6 (2.6) | 6.6 | 20.7 / 11.3 | 15% | -314 | -2,058 | 8.7 / 8.4 / 11.8 / 11.3 / 10.4 |
| lgbm_r_bag, sign | 6.58 (3.4) | -7.71 (-3.9) | 63.0 | -0.6 (-0.3) | 7.2 | 23.2 / 17.0 | 30% | -286 | -2,171 | 9.6 / 5.6 / 6.1 / 9.6 / 0.9 |
| H1 our ranking + ridge_r_all count | 11.35 (6.6) | -2.94 (-1.7) | 56.9 | +4.4 (2.9) | 6.9 | 22.0 / 14.5 | 12% | -286 | -1,799 | 12.6 / 9.0 / 13.3 / 11.0 / 10.6 |
| H2 our ranking + lgbm_r count | 6.01 (3.2) | -8.28 (-4.2) | 60.8 | -0.6 (-0.3) | 6.6 | 23.2 / 17.0 | 29% | -286 | -2,092 | 9.2 / 5.3 / 7.2 / 8.4 / -1.5 |
| H3 ev+ridge on our scores | 12.63 (9.1) | -1.66 (-1.5) | 48.3 | +0.2 (0.2) | 12.4 | 29.8 / 7.4 | 6% | -224 | -1,593 | 13.7 / 10.3 / 14.0 / 10.4 / 15.2 |
| all 0s | 3.27 (1.6) | -11.0 (-4.2) | 76.3 | +3.3 | 0 | 0 | 40% | -511 | -2,706 | 3.7 / -0.5 / 3.4 / 4.5 / 5.7 |

By the day's market move (score, bps; days in brackets):

| | <= -2% (18) | -2..-1% (90) | -1..-0.3% (272) | flat (416) | +0.3..1% (301) | +1..2% (65) | >= +2% (6) |
|---|---|---|---|---|---|---|---|
| default | 12 | 16 | 10 | 12 | 16 | 23 | 172 |
| cap, no gate | 37 | 21 | 11 | 11 | 14 | 12 | 22 |
| ridge_r_all, sign | 158 | 55 | 26 | 5 | -10 | -24 | 40 |
| ridge_r_all_hi, sign | 169 | 73 | 35 | 5 | -19 | -49 | -80 |
| lgbm_r_bag, sign | 69 | 25 | 21 | 5 | -9 | -16 | 41 |
| share of 1s, ridge_r_all | 0.27 | 0.39 | 0.42 | 0.46 | 0.44 | 0.47 | 0.50 |
| share of 1s, default | 0.55 | 0.60 | 0.61 | 0.62 | 0.62 | 0.61 | 0.76 |

Reading, against the rules fixed in advance:

1. **No variant beats the default** (rule 1 needed +1 bps/day at t >= 2). All point estimates are
   negative; two of the three ridge variants are worse at t <= -2.3, the teammate-like one at t -1.8,
   LightGBM on raw returns at t -3.9 (6.6 bps/day, 0.9 in 2026).
   Every variant is worse in 2026 (ridge_r_all: 10.0 vs 20.0).
2. **No variant is safer** (rule 2): P(28-session total < 0) is 2.4 to 13 times the default's (6% to 30% against 2.4%), and the
   worst 10 days are worse.
3. **The raw ridge is what the user wants it to be on down days**: 158 vs 12 bps on the 18 crash
   days, 55 vs 16 on -1..-2% days. It pays for that on the 372 days above +0.3% (-10 to -24 vs +16 to
   +23) and on flat days (5 vs 12). The buckets are known only after the close; the model itself only
   gets from 46% ones on flat days to 27% on crash days.
4. **Its market timing is real but small.** Market part +4.4 = +0.4 from being short on average in a
   market that drifts down intraday, + 4.0 from timing (t 2.7; by year +5.6 / +1.9 / +4.3 / +4.3 / +4.0;
   +2.7, t 2.1, without the 10 biggest days). The cost is in stock picking: 6.5 vs 13.3. Part of that
   cost is mechanical: with 5 or 45 ones the picking term has almost nothing to work with, whatever
   the ranking (H1 uses our ranking with the ridge's counts and still gets only 6.9).
5. **A raw target does not by itself give a market view.** LightGBM on raw returns has the market
   inputs and no timing (market part -0.6, t -0.3; its daily mean prediction correlates +0.045 with m,
   rank correlation -0.01). Its count of 1s swings even more (sd 17; 10 or fewer ones on 31% of days,
   40 or more on 23%), so it is all swing and no signal: on Nov 16 it would have put 36 ones (-160 bps).
6. Without market inputs (`ridge_r_xs`) there is no timing at all (+0.3, t 0.7); the file is simply
   43% ones every day and loses 3.7 bps/day.

### Nov 16 (one day; reported, not a test)

Each model refit on all data through Nov 13; scored with the Yahoo open/close in `nov16/data/`.

| file | ones | score | market part | picking | same 0/1 as the teammate |
|---|---|---|---|---|---|
| submitted (default) | 31 | -52 | -110 | +58 | 50% |
| teammate | 6 | +415 | +348 | +67 | |
| ridge_r_xs, sign | 21 | +169 | +73 | +95 | 70% |
| ridge_r_all, sign | 19 | +227 | +110 | +117 | 70% |
| ridge_r_all_hi, sign | 24 | +154 | +18 | +135 | 64% |
| lgbm_r_bag, sign | 36 | -160 | -201 | +42 | 40% |
| our ranking + ridge_r_all's count (19) | 19 | +142 | +110 | +32 | 70% |
| all 0s | 0 | +458 | +458 | 0 | 88% |

- The raw ridges' average predicted move for Nov 16 was -4 to -6 bps; the raw LightGBM's was +5.6 bps
  (36 ones, worse than our file). MarketRidge's forecast was -0.1
  bps, us_rev's +4.3; the gate did not fire. **No model here saw the crash coming.**
- The raw ridges still scored +150 to +230 because (a) a slightly negative average prediction turns
  into 19-24 ones, and (b) raw-return models rank low-beta stocks higher, which is a short-beta
  position (the "picking" column measures against the day's mean and contains it; see
  `outputs/experiments/count_beta/README.md`).
- My reconstruction does not reproduce the teammate's file (19 ones vs 6; 70% agreement). The
  teammate's model differs in ways I cannot check without its code. Suspected: fewer or unranked
  inputs, or a lower intercept. For a raw-return ridge with market inputs, 6 ones is an ordinary day:
  `ridge_r_all` has 10 or fewer ones on 27% of days and 40 or more on 14%. On its 314 days with 10 or
  fewer ones the market averaged -11 bps and it scored +12, against +16 for our default.

## 3. Is any form of market view supported?

No. Evidence, newest first:

| form | result vs the comparable neutral file | source |
|---|---|---|
| Raw-return target, sign rule (ridge, 3 variants; LightGBM) | ridge -3.3 to -4.2 (t -1.8 to -2.3); LightGBM -7.7 (t -3.9) | this review |
| Our ranking with the raw ridge's daily count (H1) | -2.9 (t -1.7) | this review |
| ev rule with MarketRidge (H3) | -1.7 (t -1.5) vs default; -0.4 vs beta_neutral | this review; results.csv reproduced |
| Post hoc: default's cut shifted by beta x forecast, no tuning (MarketRidge / raw ridge's daily mean) | -1.1 (t -1.2) / -1.3 (t -0.9); sd 52 / 60 | this review, `posthoc.py` |
| Pre-open gate (US, SOX, VIX, Nikkei / KOSPI gaps), pre-registered | -3.5 (t -2.9), negative every year | `preopen/README.md` (not rerun) |
| 38 tilt / ev / gated strategies | none beats neutral; best gated +0.3 | `outputs/market_timing/strategies.csv` (read; `all_in|ridge` 5.67 matches my 5.7) |
| g90, both legs | +0.1 (t 0.1), sd 44 | `cap_vs_g90/README.md`; my default reproduces its 14.29 |
| All-1s gate only (the current default) | +1.1 (t 1.5), sd 42 vs 35, worst day -270 vs -101 | reproduced here |
| After-hours NQ / TSM / NVDA; opening gap | no usable market call | their READMEs (not rerun) |

- The principled way to add a forecast is the ev rule or the cut shift: a stock goes to 1 when its
  predicted residual plus beta x the market forecast is positive. With a forecast worth 1% of
  variance this should gain about +1 bps/day at best (suspected); measured, it loses about 1.
- The current gate is the best market view in the table and is still inside noise. It is also a
  bet in the wrong direction for the user's concern: it buys after US sell-offs. On the 18 crash days
  it lowers the score from 37 to 12 bps.
- What would change this: a forecast with rho of 0.2 or more. Nothing public before 09:00 has shown
  that here (pre-open, after-hours, opening gap, futures positioning all tested). News on the
  morning itself cannot be backtested. Suspected: this is where a human override could add value, and
  also where it most easily fools itself.

Trial count for the report: this review ran 4 refits + 3 derived variants (pre-registered) + 2 post hoc
variants = 9; none passed. Earlier: 38 market-timing strategies, 1 pre-registered pre-open gate, the
g90 family.

## 4. Does a higher-variance file make sense for the 28 remaining sessions?

How Phase 2 is graded (course/final.pdf, read here): teams are ranked by **total** score over the 29
competition days; "efforts/rank" on Phase 2 is worth 360 of 1,920 points; cash prizes at the top; a
missed day counts as all 0s. The mapping from rank to points is not published. The report is worth
1,440 points and asks for "stability across the two stages".

Totals over 28 sessions (all 1,141 contiguous windows of the backtest; bps):

| our file for 28 sessions | mean | sd | 5th pct | P(> 0) | P(> 400) | P(> 867) |
|---|---|---|---|---|---|---|
| default | 389 | 199 | +75 | 97.6% | 46% | 1.2% |
| cap, no gate | 358 | 169 | +91 | 99.3% | 35% | 0.2% |
| g90, both legs | 361 | 228 | +3 | 95.0% | 42% | 2.2% |
| ridge_r_all, sign | 311 | 319 | -170 | 86.0% | 35% | 6.1% |
| our ranking + ridge count (H1) | 318 | 299 | -126 | 87.7% | 37% | 3.9% |
| all-in on MarketRidge's sign | 161 | 400 | -414 | 61% | 26% | 5.0% |
| all 0s every day | 94 | 363 | -454 | 60% | 18% | 2.5% |
| lgbm_r_bag, sign | 186 | 364 | -443 | 70% | 26% | 4.6% |

867 = what we need to end level with a rival who is 467 bps ahead after Nov 16 (+415 vs -52) and then
earns our default's mean.

- **Catching a team that banked Nov 16 is unlikely with any file**: 1% with the default, 4-6% with
  the raw ridge. The raw ridge buys those 3-5 points of probability with 80 bps of expected total and
  a 14% chance of finishing below zero.
- **Those teams are not safe either.** A team that is all-in every day has a 28-session sd of about
  400 bps (verified for all 0s / coin flips: 363 / 435). Much of a 467-bps lead held by a daily market
  bettor will be given back by chance; a lead held by a no-show (all 0s by default) is a market short
  that earns 94 +- 363.
- Field simulation (**assumed field, so treat as suspected**: 58 rivals; stock-picking skill centred on
  ours; 70% with a constant market lean drawn from the 18 regular practice teams' measured betas, 30%
  daily all-in-ish bettors right 52% of days; for the "after Nov 16" rows 10% of rivals missed Nov 16):

| | fresh 28 sessions: mean rank / P(top 3) / P(top 10) / P(top half) / P(bottom 10) | after Nov 16 (we start at -52) |
|---|---|---|
| default | 25.7 / 2.3% / 14.7% / 62% / 4.5% | 34.4 / 0.2% / 2.7% / 36% / 9% |
| cap, no gate | 27.9 / 0.9% / 10.0% / 55% / 3.4% | 36.7 / 0.0% / 1.1% / 26% / 9% |
| g90, both legs | 27.6 / 3.6% / 13.1% / 59% / 8% | 35.8 / 0.4% / 3.6% / 31% / 13% |
| ridge_r_all, sign | 31.5 / 5.4% / 12.3% / 48% / 18% | 38.4 / 1.5% / 5.9% / 26% / 25% |
| lgbm_r_bag, sign | 36.8 / 4.6% / 8.5% / 37% / 33% | 42.6 / 1.1% / 4.8% / 19% / 41% |
| all-in on MarketRidge's sign | 38.6 / 6.3% / 12.8% / 32% / 43% | 43.3 / 1.2% / 5.4% / 20% / 49% |

- The default has the best average rank and the best chance of the top half in both cases. A
  high-variance file raises P(top 3) from about 0.2% to 1.5% and P(top 10) from 3% to 6% after Nov 16,
  and triples the chance of the bottom 10.
- **Answer:** only if the team values nothing but a top-3 / prize finish. For a grade that depends on
  rank across the whole field (suspected, from "efforts/rank"), and for a report that must argue
  stability, the lower-variance file is the better choice. Even for prize-chasing the gain is from a
  very small probability to a small one.
- Not checked: what the field actually scored on Nov 16 (no leaderboard copy for that day in the
  repo). Worth looking at before deciding how far behind we really are; teams that leaned long, as
  several did on 11/06, lost up to 458 bps.

## 5. Recommendation

**Phase 2**

1. **Keep `lgbm_res_bag_cap_up` unchanged for Nov 17 and after.** No tested alternative has a higher
   mean, and every market-view variant has a fatter left tail.
2. **Do not submit the teammate's file in place of ours on the strength of Nov 16.** A file like it
   is expected to score about 3 bps/day less (about 90 bps over 28 sessions) with 1.4 times the daily
   swing. If the team wants the teammate's model evaluated properly, run its code through the same
   walk-forward; my reconstruction is only 70% similar to it.
3. The gate is the one open choice. Dropping it (back to `lgbm_res_bag_cap`) is the consistent move
   if the team's main worry is another crash day: mean 13.2 vs 14.3 (difference inside noise), sd 35
   vs 42, P(28-total < 0) 0.7% vs 2.4%, crash days 37 vs 12 bps. Keeping it is the consistent move if
   the team wants a little more upside for the ranking (it ranks slightly better in the simulation).
   I would keep it: the team chose it with the same evidence and nothing new argues against it.
4. If the team decides it wants variance for a prize run (a decision about goals, not about models),
   the cheapest version in expected score is g90 with both legs (mean 361 vs 389 over 28 sessions),
   not a raw-return model (311).
5. Process risk now matters more than the model choice: a missed session is an all-0s file, i.e. a
   +-76 bps/day market bet. Keep the 05:30 routine and `--allow-stale` fallback.

**What the report should say**

- State the decomposition and the size of the prize: the market term is worth up to 56 bps/day, our
  score is 14. Say plainly that the design gives that up on purpose.
- Give the reason with numbers: pre-open forecasts of the market reach a correlation of about 0.1
  (1% of variance); break-even for leaning the file is about 0.1; a raw-return ridge with a sign rule
  gains +4 bps/day of market timing and loses 7 of stock picking (10.9 vs 14.3, sd 60 vs 42); LightGBM on raw returns gets no timing at all and scores 6.6.
  Do not write that the market is unpredictable; write that it is too weakly predictable to pay.
- Use the raw-return ridge as one of the four approaches. It is the natural contrast on accuracy
  (10.9 vs 14.3), stability (P(28-session total < 0) 14% vs 2.4%; worse in 2026) and
  interpretability (its count of 1s swings between under 10 and over 40 with the overnight inputs).
- Report Nov 16 as the cost of the choice, with the bucket table: on the 18 crash days the raw
  model earns 158 bps and ours 12 (37 without the gate); on the 372 up days it loses 10-24 and ours
  earns 16-23. One live day of -52 against +415 is that table's left column.
- Limits to state: the file is beta-balanced, not count-balanced (59% ones), so it is long on a day
  when everything falls; the all-1s gate is not statistically established (t 1.5); the backtest window
  has been used for about 50 market-timing comparisons, none of which passed.
- Count the trials (section 3).
