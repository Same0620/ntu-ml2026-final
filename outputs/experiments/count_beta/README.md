# A rule neutral in both count and beta (Nov 16)

Question: should the Phase 2 file hold exactly 25 ones, chosen so that the 1s and 0s also carry
equal beta, in place of the current rule (beta-neutral, 18-34 ones)?

Prompted by 2026-11-16. The current rule balances beta, not the count, so it averaged 59% ones in the
backtest and held 31 on Nov 16. That day returns were about -1.20% - 3.85% x beta: a zero-beta stock
still fell 1.2%, and the count tilt cost -110 bps while stock picking earned +58
(`../nov16/README.md`). `balanced` (exactly 25 ones) is count-neutral but net short beta (-0.18 per
stock, check below).
No rule tested so far is neutral in both. The idea comes from looking at Nov 16, so this is one new
trial on a window already used for many comparisons, and is stated as such.

Run from the repo root: `python outputs/experiments/count_beta/test.py` (writes results.txt,
daily.csv).

## Pre-registration (written before any outcome of the new rule was computed)

**Rule `count_beta_neutral`.** On each day, with n stocks:
- k = the number of ones `balanced` would take (25 when n = 50).
- beta_i = beta_mkt_250, missing -> 1, clipped to [0.2, 3.0] (the same betas as `beta_neutral`).
- Target: summed beta of the 1s = half the day's summed beta (as `beta_neutral`).
- For a penalty lambda, rank by s_i - lambda x beta_i and take the top k. Search every distinct top-k
  set along the lambda path (between consecutive pairwise breakpoints
  lambda_ij = (s_i - s_j) / (beta_i - beta_j), plus lambda = 0) and keep the one whose beta gap to
  the target is smallest; ties go to the smallest |lambda|.
- Each chosen set has the highest summed score of all k-sets with the same summed beta (Lagrangian
  sufficiency), so the rule gives up as little score as the beta balance allows.
- No tuned parameters. The 18-34 cap is moot (always k ones).

**Arms**, same model scores (`outputs/backtests/fresh_us/lgbm_res_bag.pkl`), same days:
- A, default: `gated_up_cap` (all 1s when the Nasdaq gate us_rev_g90 fires on a US sell-off,
  `beta_neutral_cap` otherwise). The gate is refit at each month start on prior days only, as in
  `../cap_vs_g90/evaluate.py`.
- B, new: the same gate days all 1s, `count_beta_neutral` otherwise.

**Window.** Walk-forward 2022-01..2026-10 (1,168 days). One look. Nov 16 is reported separately and
is not part of the decision.

**Adopt B for Phase 2 only if all three hold:**
1. mean(B - A) >= -0.5 bps/day (non-inferior);
2. P(28-session total < 0), over all contiguous 28-session windows, is lower for B than for A
   (28 = the graded sessions left after Nov 16);
3. the sum of the 10 worst days is higher (less negative) for B than for A.

Otherwise the default stays. Reported but not part of the decision: the paired NW t (lag 5), daily
sd, years, market-move buckets, the ungated rules (`beta_neutral_cap`, `balanced`,
`count_beta_neutral`), and Nov 16.

**Return-free check before the look:** the beta gap left after the search (it cannot always be 0
with 50 discrete stocks), as net beta per stock = (beta of 1s - beta of 0s) / n. If its median
|value| is above 0.02, the search is broken: fix it and rerun the check, still before the look.
`balanced` and `beta_neutral_cap` are printed on the same measure for comparison
(`python outputs/experiments/count_beta/test.py --check` computes no scores).

**Ledger.** Trial 1 of this group: one rule, one look.

## Check result (no returns used)

| Rule | net beta per stock, mean | median abs | 95th pct abs | share of 1s |
|---|---|---|---|---|
| beta_neutral_cap | -0.033 | 0.024 | 0.107 | 0.59 (0.36-0.68) |
| balanced | -0.184 | 0.209 | 0.408 | 0.50 |
| count_beta_neutral | +0.000 | 0.011 | 0.034 | 0.50 |

Passes (0.011 <= 0.02). The new rule agrees with `balanced` on 83% of stock-days and with
`beta_neutral_cap` on 80%.

## The look (one run of `test.py`; full output in results.txt)

Walk-forward 2022-01..2026-10, 1,168 days, the gate fired (all 1s) on 46 days in both arms.

| | A default (gated_up_cap) | B gate + count_beta_neutral |
|---|---|---|
| bps/day (NW t) | **14.29** (11.1) | 10.74 (9.9) |
| B - A, bps/day (paired NW t) | | **-3.55 (-5.1)** |
| daily sd / worst day, bps | 42 / -270 | 36 / -270 |
| P(28-session total < 0) | 2.4% | 4.8% |
| worst-10-day sum, bps | -1,202 | -1,166 |

Bar: 1 fails (-3.55 < -0.5), 2 fails (4.8% > 2.4%), 3 passes. **Keep the default.** B is lower in
every year (by 1.8 to 5.5 bps/day). Ungated: `beta_neutral_cap` 13.19, `balanced` 12.80,
`count_beta_neutral` 9.66.

Nov 16 (not in the decision): the submitted file -52 bps, `balanced` +61, `count_beta_neutral` -19.
Even fully neutral, the file would have lost that day.

## Why it fails (`explain.py`, after the look; explain.txt)

Split each day's cross-section as r = a + f x beta + e. Then a file's score is exactly
count (mean(2y-1) x a) + beta (net beta x f) + beta-residual picking.

- Open->close, a zero-beta stock rose **+10.3 bps/day** on average (NW t 4.3), and each unit of beta
  cost **-15.3 bps/day** (NW t -4.9). High beta lags in the day session. That is the US pattern of
  Hendershott, Livdan and Rosch (2020): beta is priced overnight, inverted intraday. Chang, Tseng and
  Yang (2026) report "the opposite pattern" for Taiwan, but the abstract does not give the sign
  convention or the sample (`research_notes/Intraday factor and ML literature/intraday_overnight.md`).
  On our 50 large stocks, 2022-26, it is the US pattern.
- Both existing rules harvest that. `beta_neutral_cap` holds extra 1s (count part +3.4 bps/day);
  `balanced` is net short beta (+4.4). The new rule is flat on both and gives up the premium.
- Beta-residual picking is about the same under all three rules: 9.2 / 8.4 / 9.7 bps/day.

| bps/day | total | count | beta | residual picking |
|---|---|---|---|---|
| beta_neutral_cap | 13.19 | +3.43 | +0.54 | 9.21 |
| balanced | 12.80 | 0.00 | +4.44 | 8.36 |
| count_beta_neutral | 9.66 | 0.00 | -0.02 | 9.68 |

The same split for Nov 16 (a = -0.99%, f = -4.00% per unit of beta) corrects `../nov16/README.md`:

| Nov 16, bps | total | count | beta | residual picking |
|---|---|---|---|---|
| model file (31 ones) | -52 | -24 | +2 | -30 |
| balanced | +61 | 0 | +89 | -28 |
| count_beta_neutral | -19 | 0 | +4 | -23 |
| all 0s | +458 | +99 | +359 | 0 |

The "count tilt -110 / stock picking +58" split there measures against the equal-weight mean, which
moves with beta. Its "picking" leg hid a short-beta position that paid on a crash. Against a
zero-beta stock, the count bet cost 24 bps and the ranking beyond beta cost 30. `balanced`'s +61 was
a short-beta bet that paid, not better picking.

**Ledger:** trial 1 of this group, one look, failed. Not allowed without a new trial: other
count/beta targets (e.g. 27 ones, net beta -0.1) chosen after seeing this table.
