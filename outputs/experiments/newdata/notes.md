# New raw fields (F0041–F0079): pre-registered library, decision rule, notes (Fable, Nov 12)

Written before `data/live/extra/` existed: no value of any new field was seen. Only syntax was
checked (`fx.parse`, `fx.size`, `fx.windows`): all 49 formulas parse, the largest has 13 nodes
(cap 20) and the longest window is 60 days (cap 250). Nothing was evaluated.

## 1. The library (`hypotheses.csv`)

49 formulas: 46 hypotheses + 3 negative controls.

| family | n | idea |
|---|---|---|
| daytrade | 10 | day-trade share of volume (level, surprise, 20-day, industry-relative), day traders' profit, where they traded vs VWAP, interaction with yesterday's intraday move, the suspension flag, margin/short same-day offsets |
| margin | 6 | margin balance change (1, 5 days, industry-relative), margin-buy surprise, balance / limit, deleveraging on a down day |
| short | 5 | short / margin ratio, short balance change (1, 5 days), days to cover, covering surprise |
| sbl | 8 | lending short sales (5-day, surprise), net of returns, balance change, days to cover, quota used, returns, institutional minus retail short change |
| flows | 8 | foreign share of volume, foreign and dealer conviction (net / own gross), trust conviction, foreign dealers' net, dealer hedging gross, participation × intraday move, margin vs foreign |
| book | 5 | closing depth imbalance (1 day, 5-day, in days of volume), close location in the spread, relative spread |
| fundamental | 3 | trailing EPS implied by raw close / PE (5 and 60-day change), dividend per share implied by yield × raw close |
| event | 1 | recent ex-dividend day from the raw / adjusted close ratio |
| control | 3 | PB, PE, dividend-yield levels |

Design choices:
- All fields are already lagged (row t = day t−1), so no formula needs an extra `delay`. The one
  `delay` (`sbl_quota`) lines up yesterday's lending sales with the quota that applied to them.
- Flows are divided by the same day's volume; balances and book sizes by `ts_mean(F0005, 20)`.
- No outer `cs_rank`: the evaluation ranks each column per day anyway.
- Fields not used in the library: F0046, F0047, F0051, F0052 (other legs of the balance change,
  which `delta` of the balance already nets), F0054 and F0058 (limit and adjustment; not signals),
  F0063/F0064 (their net F0065 is used). They enter through the raw group (section 2.4).
- The `sign` column is my prediction. It is also what the fit-free composite uses (section 2.2).

## 2. Decision rule (final)

### 2.1 Groups and trials
- **newdata** = the 46 non-control formulas. The 3 controls are reported next to it, never inside it.
- **newraw** = the 38 fields F0041–F0078, lightly normalized (2.4). Secondary; cannot trigger the
  test look alone.
- **Trials counted: 3** (P1, P2, newraw). At NW t ≥ 2.5 the one-sided family-wise error is about
  3 × 0.006 = 0.02. Any change to the library after values are seen makes a new group and a new
  trial count; the original result is still reported.

### 2.2 Two primary tests for newdata
Both use the rebuilt control set (quarterly folds; LightGBM + ridge + MLP on the 120 features)
and residualize on {F0099, control set}.

- **P1 (your proposal).** Ridge over the 46 columns' daily ranks, fitted on mining days 2021–22,
  penalty chosen by leave-one-quarter-out inside 2021–22 from {10, 100, 1000, 10000}. Evaluate on
  2023. Pass iff IC beyond the control set ≥ 0.02, NW t ≥ 2.5, **and** it beats the feature-rank
  null composite (same pipeline) with paired t ≥ 2.
- **P2 (added; what pre-registration buys).** Composite = mean of sign × rank over the 46
  columns, with the signs in `hypotheses.csv`. It has no fitted parameter, so all of 2021–2023
  is out of sample for it (about 730 days instead of 240). Statistic: excess
  E = R − b × S per day, with b the redundancy slope of the feature columns for that year under
  the new control (E1 rerun). Pass iff pooled E ≥ 0.015, NW t ≥ 2.5, and E > 0 in each of 2021,
  2022, 2023.

Why P2: the daily IC sd is about 0.21, so on 2023 alone the standard error is about 0.0135 and
t ≥ 2.5 needs IC ≥ 0.034. **The 0.02 threshold in P1 never binds; the t rule does.** P1 has
about 40% power if the true IC is 0.03 and about 15% if it is 0.02. P2's standard error is about
0.008, so it can see 0.02. P2 depends on my signs being right, P1 does not; that is why both run.

### 2.3 Outcomes
- **Pass** (P1 or P2 passes): one test-window look with the stack rank(CTRL) + γ × rank(composite),
  γ from {0.25, 0.5} chosen on 2023, using the composite that passed (P1's if both). Claims as in
  E3: paired IC t ≥ 2.5 against the 20-seed `lgbm_res_bag`, positive in each test year, bps
  difference ≥ 0; Phase 2 changes only if the bps difference itself has t ≥ 2. Then the new
  fields go into the miners (GP terminals, Phoenix `STOCK_FIELDS`) for a second round with its own
  trial count (every formula evaluated), gated by E2 as written (top 30, IC ≥ 0.03, t ≥ 2.5, beats
  the null arm). This look is in addition to any look E2 triggers; state the total in the report.
- **Fail** (P1 IC < 0.01 or not above the null arm's point estimate, and P2's E < 0.0075):
  report "the new data is redundant too". No test look, no miner round.
- **Unresolved** (anything else): report the estimates with confidence intervals and say 2023
  cannot resolve them. No test look. The miner round is allowed only if newraw passes (2.4),
  because that says information exists that my formulas missed.

### 2.4 Should the raw fields be a second group? Yes, as a diagnostic
Normalization, fixed now (all 38 parse): `fill0(F0041)`; F0042 / F0005; F0043 and F0044 / F0007;
daily flows F0045–47, F0050–52, F0055–58, F0061–71 / F0005; balances, limits and book sizes
F0048, F0049, F0053, F0054, F0059, F0060, F0073, F0075 / `ts_mean(F0005, 20)`; F0072 and F0074 as
price / F0079 − 1; F0076–78 as they are. Ridge as in P1, same pass rule.

How to read the pair:

| newdata | newraw | meaning |
|---|---|---|
| pass | pass | information is in the levels; miners will probably find more |
| pass | fail | the transformations (changes, surprises, interactions) carry it; give miners the operators, not only the fields |
| fail / unresolved | pass | my hypotheses missed it; the miner round is justified |
| fail | fail | redundant; see 2.5 |

### 2.5 What a fail would imply
Three kinds of raw data (price/volume, net flows, and now positioning, shorting, order book and
valuation) would all add nothing beyond the 120 features for this target. The likely reason is
the target itself: the return starts at the open, and the opening auction has already priced
everything published by 21:30 the evening before. What remains predictable is how intraday
trading behaves (gap and intraday reversal, stock fixed effects), which price and volume
features already describe. Then the report's conclusion is that after-close public data is
exhausted for open → close, and the remaining ideas are: information dated between 21:30 and
09:00 (US single names are already in; the futures night session and the 08:30–09:00 indicative
auction are not, if the rules allow them), a better loss, and ensembling. Fresh GP / Phoenix runs
on the residual target would not be worth their compute.

### 2.6 Checks before any IC is computed (allowed; they do not look at returns)
1. Coverage per field per month, TWSE and TPEx separately; a missing download must be NaN, not 0.
2. Identities: F0061 − F0062 = F0008; F0066 − F0067 = F0009; F0068 − F0069 = F0010;
   F0070 − F0071 = F0011; F0063 − F0064 = F0065; margin balance = previous + buy − sell − repay;
   short balance = previous + sell − cover − repay; F0072 ≤ F0079 ≤ F0074 on most days;
   F0042 ≤ F0005; (F0043 + F0044) / 2 ≤ F0007.
3. Same checks on the 9 TPEx stocks alone. Fix the parser, never the formulas, if one fails.

## 3. Priors (honest)

Probability that the family alone has composite excess IC ≥ 0.01 in 2023:

1. **Day trading, about 35%.** The only family whose mechanism lives inside the target window.
   Against it: day-trade share correlates with turnover, volatility and trade count, which the
   features have. Most likely survivors: `dt_x_intraday`, `dt_pnl`, `dt_share_z20`.
2. **Closing book, about 30%.** The only new kind of information (resting orders, not trades).
   Against it: one snapshot per day, and the open absorbs it. I am unsure of the sign of
   `book_imb` (leftover demand lifts the open, then fades: −; or it continues: +), which is why
   the 1-day and 5-day versions have opposite signs.
3. **Securities lending, about 25%.** Institutional shorts are informed, but over days, and part
   of the effect lands in the open.
4. Margin and retail shorts, about 20%: known contrarian signals at horizons of weeks.
5. Fundamental / event, about 10–15%: about four events per stock per year, so the daily
   cross-section is mostly noise.
6. Gross flows, about 10%: the nets are already features (my earlier memo: foreign flows in any
   form are unlikely to add). `dhedge_gross_z20` and `for_x_intraday` are the two that are not
   re-expressions of a net.

Overall: P(pass) about 25–30%, P(unresolved) about 40%, P(fail) about 30%. Expected composite
excess IC 0.01–0.02. A pass would be worth about +0.2 to +0.6 bps, so, as before, it is a report
result and not a Phase 2 change. Controls: if a control shows E above 0.01 with t above 2, the
control set is missing a slow stock characteristic and the whole comparison needs rethinking.

## 4. Pitfalls

**Regime flags, not signals**
- `dt_flag`: the parser sets 1 for any non-empty mark. List the distinct raw marks first. A stock
  absent from the day-trade table is NaN (not eligible), which `fill0` turns into 0.
- Limits (F0049, F0054, F0060) move with shares outstanding and with regulatory status
  (attention / disposition stocks). They are used only as denominators. A zero limit (trading on
  credit suspended) gives NaN through `div`, which is the right behaviour.
- Day-trade share has a strong time trend (retail boom in 2021, lower after). Level formulas
  trained on 2021–22 see a different distribution in 2023; daily ranks remove most of it, the
  surprise versions remove the rest.

**Calendar effects in margin and short data**
- Before the book-closure date for a shareholder meeting or a dividend, margin shorts must be
  covered and short selling is suspended. Short balances fall to about zero for a known calendar
  reason (meetings March–June, ex-dividend June–September). `ss_chg1`, `ss_chg5`, `ss_cover_z20`
  and `sbl_vs_ss` then fire mechanically, and `ss_ratio` / `ss_dtc` are about zero for many
  stocks at once. Report the short family with and without those windows.
- Margin buying is also suspended for a few days around some book closures.

**Raw and adjusted prices**
- Bid, ask and F0079 are raw and are only compared with each other.
- `exdiv_recent` fires on any corporate action that changes the adjustment factor (splits,
  capital reductions), not only dividends. It cannot flag today's ex-dividend day, only that
  yesterday or the two days before were one.
- The ratio F0079 / F0004 is otherwise constant, so the formula is zero on most days (ties).
- At a limit-up close the ask side is empty (limit-down: the bid side). `book_imb` and
  `book_imb_vol` use `fill0` so a lock counts as ±1; `book_close_loc` and `book_spread` are NaN
  there. Check whether an empty side is parsed as NaN or 0.
- Relative spread is mostly the tick size divided by price, which steps at 10, 50, 100, 500 and
  1000 TWD. `book_spread` is close to a price-level factor.

**Valuation fields**
- PE is empty for loss-making stocks: missing values are not random.
- PE is rounded to two decimals, so implied EPS jitters by up to about 0.05% a day. On non-event
  days the rank of `eps_rev5` is rounding noise; the 60-day version is less affected.
- Point in time: confirm that implied EPS steps near filing deadlines (end of March, 15 May,
  14 August, 14 November) and not earlier. If the archive serves recomputed history, the three
  fundamental formulas are lookahead and must be dropped.

**Other**
- Lending shorts include hedges (ETF market making, convertible arbitrage), so not all of it is
  directional.
- F0065 and F0058 are zero on most days: many ties, low rank information.
- `dself_conv`, `trust_conv_d5`, `for_conv` are NaN when the institution did not trade.

**The 9 TPEx stocks**
- Margin: the TPEx table has 20 columns in another order (short sale before covering), and
  its unit must be confirmed as lots; the parser multiplies by 1,000. The balance identity in 2.6
  settles both.
- Lending: the parser assumes the same 15-column layout as TWSE. Check with
  balance = previous + sell − return + adjustment.
- Day trading: confirm shares (not thousands) with F0042 ≤ F0005.
- Flows: 24 columns, trust at 11/12 and dealers at 14–18; the net identities check them.
- Quotes: confirm that bid and ask sizes are in lots, and raw close is column 2.
- Valuation columns are found by name; check that PE is not on a different update schedule.
- Robustness (not a gate): report the composite's IC on the TWSE stocks alone.
