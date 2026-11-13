# data/factors/ — the factor store

Every factor has an id `F####`. Ids F0001–F0040 are the **level-0 fields** (raw data, see
`src/core/fields.py`), F0099 is the built-in **fixed effect**, and F0100+ are formulas
over other ids, e.g. `cs_rank(ts_mean(F0008 / ts_mean(F0005, 20), 5))`.
Operators: `src/core/ops.py`. Code: `src/core/factors.py`. Commands: `scripts/factors.py`,
`scripts/mine.py`.

```
data/factors/
├── values/<id>_<name>.csv     date × stock values (market-wide factors: one "value" column)
├── live/                      pool used for Phase 1 / Phase 2
│   ├── registry.csv           level-0 fields + the pool: formula, metrics, path to values
│   ├── mining_log.csv         every candidate offered to the gate, with metrics and the decision
│   └── mining_runs.csv        one line per mining run: miner, formulas evaluated, admitted, rules
└── report/                    same, mined on older data so 2024 onward stays an honest test
```

**Row t of every value file = what is known before 09:00 on day t.** Taiwan fields hold the
previous trading day; US series hold the latest US session before t (it closes ~05:00 Taiwan
time). Any formula built from these is free of lookahead (operators only look back in time or
across stocks on the same day).

## Vintages
| Vintage | Mining period | Validation | Clean test | Used for |
|---|---|---|---|---|
| `live` | 2020–2023 | 2024–2025 | 2026 (already seen by other choices; pool-level check only) | Phase 1 / Phase 2 |
| `report` | 2020–2022 | 2023 | 2024-01 → now | honest backtests in the report |

## registry.csv columns
| Column | Meaning |
|---|---|
| id, name, level, kind | `level` 0 = raw field; `kind` stock (varies across stocks) or market (same for all) |
| status | `raw` (level-0), `pool` (in the factor pool), `retired` (replaced) |
| origin, vintage, formula, description | who proposed it, which pool, the formula, what it means |
| nodes, primary_field | formula size; the field it uses most (capped at 4 pool factors per field) |
| ic_train / ic_valid / ic_test | mean daily rank IC vs the market-adjusted return `r_res`, 100 stocks (market factors: Spearman with the day's average return) |
| icir_train | mean / sd of daily IC (daily, not annualized) |
| ic50_train | same, on the 50 scored stocks only (sign check) |
| inc_ic_train, inc_t_train, inc_t_valid | **incremental** IC: the factor's ranks after removing its 5 nearest pool factors and the fixed effect, vs `r_res` ranks |
| perm_z | z-score of the incremental IC against 200 random relabellings of stocks |
| r2_nearest | how much of the factor its 5 nearest pool factors explain (daily R², mining period) |
| max_corr, corr_with | largest \|daily cross-stock Spearman\| with another pool factor, and which |
| coverage, turnover, trials, path, updated | data coverage after 2020; 1 − day-to-day rank autocorrelation; candidates tried when admitted; value file |

## Admission procedure (src/core/factors.py `admit`)
All thresholds are fields of `AdmissionPolicy` and can be changed per run with
`scripts/mine.py ... --set corr_threshold=0.7`. The pairwise limit is **0.80** (loosened from 0.70 on Nov 11
after the second methodology review: a pairwise 0.84 equals the joint-R² rule below, so 0.70 was stricter
than it); 0.70 is kept as a sensitivity check.
Designed with a methodology review (Fable 5.2) that measured this dataset: daily IC sd ≈ 0.21
(≈ 23 effective stocks), and the strongest factors are largely a static "which stocks fade
intraday" effect.
1. Canonicalize the formula; reject duplicates, > 20 nodes, windows > 250 days.
2. Compute it on all 100 stocks; route market-wide factors (same value for every stock) to the
   market class: hand-curated only (hand and fable miners), \|corr with market move\| ≥ 0.05 in the mining period, same
   sign in validation, \|Spearman\| < 0.8 with other market factors, at most 15.
3. Orient: flip the sign so the mining-period IC is positive.
4. Quality: coverage ≥ 90% after 2020, ≥ 30 distinct values per day, not identical to a pool factor.
5. Redundancy: daily cross-stock Spearman with every pool factor; **two or more with \|ρ\| ≥ 0.80 →
   reject**; joint R² of the 5 nearest ≥ 0.70 → reject.
6. Signal beyond the pool: incremental IC t-stat and stock-label permutation z must both exceed a
   cut that grows with the number of candidates the miner tried (two-sided 5% Bonferroni,
   floor 3.0): about 3.35 for 62 tries, 4.06 for 1,000, 4.56 for 10,000. Positive in ≥ 75% of
   mining years; positive on the 50 scored stocks.
7. Validation: incremental t ≥ 2 and every validation year positive.
8. At most 4 pool factors per primary field; at most 60 stock factors.
9. One conflict (\|ρ\| ≥ 0.80 with exactly one pool factor): replace it only if the paired t of the
   daily IC difference is ≥ 2 in both mining and validation periods and the formula is no bigger.
10. Batches are frozen, ranked by fitness (incremental t − 0.05 × nodes above 10; ties: fewer
    nodes, then formula hash) and admitted greedily, so the pool doesn't depend on arrival order.

## Current pools (built Nov 11, 18 factors each)
Built as a fixed sequence, each batch mined against the pool the previous one left (methodology
review: don't pick a miner from test-period results). The same steps for both vintages; logs in
`outputs/logs/official/`, the pools before this build in `outputs/backups/factors_before_official_2026-11-11/`.

| step | miner | report: tried → admitted | live: tried → admitted |
|---|---|---|---|
| 1 | hand (62 formulas) | 9 + F0099 | 9 + F0099 |
| 2 | fable (179 probes, 34 proposals) | 5 | 5 |
| 3 | gp, seeds 0, 1, 2 (one batch each, budget 1,500) | 5,064 → 2 + 0 + 1 | 4,657 → 2 + 1 + 0 |
| 4 | phoenix (gate-ranked finalists; ~17k tuning formulas counted) | 23,110 → 0 (cut 4.74) | 17,607 → 0 |

- **Both pools:** F0099 fixed effect; hand F0101 `gap_mean_5`, F0104 `ret_1`, F0129 `trust_flow_1`,
  F0134 `dealer_self_flow_1`, market-wide F0100 `tx_oi_chg`, F0102 `spx_ret`, F0114 `taiex_ret`,
  F0119 `vix_chg`; Fable F0228 `gap_rank_decay20`, F0231 `ind_rel_ret2`, market-wide F0223
  `tsm_adr_ret`, F0224 `mkt_gap_1`.
- **Report only:** hand F0133 `ind_intra_rel_5`; Fable F0241 `corr_sox`; GP F0562, F0565, F0659.
- **Live only:** hand F0124 `kospi_ret`; Fable F0225 `cv_ind`; GP F0566, F0574, F0597.
- Phoenix admitted nothing. On the report pool 15 of 19 proposals fell under the cut. On live, its
  layer-0 pre-filter (permutation z ≥ 3.5 against the pool) passed no single-field candidate
  once the pool had 18 factors, so the layered search had nothing to build on
  (src/miners/phoenix/README.md, open issues).
- Rejections are in `mining_log.csv`. The main reasons: slow factors (volatility, long-run means)
  are proxies of the fixed effect (permutation z < cut), and many GP and Phoenix candidates are
  significant in the mining years but fail 2023 (report) / 2024–25 (live) validation.


**Backtests of the official pools** (5-seed LightGBM bags and ridge, beta-neutral, paired daily
differences with Newey-West t). Report pool, 2024-01 .. 2026-10 (clean test, ~690 days):

| model | bps/day | IC | vs | difference (t) |
|---|---|---|---|---|
| ridge, official pool (`fridge_res_report`) | 10.3 | 0.094 | hand pool 9.3 | +1.0 (1.3) |
| LightGBM bag, official pool (`flgbm_res_report_bag`) | 12.6 | 0.099 | hand pool 11.3 | +1.3 (1.5) |
| LightGBM bag, official pool | 12.6 | 0.099 | 120 hand-coded features (`lgbm_res_bag`) 13.1 | −0.5 (−0.5) |
| LightGBM bag, 120 features + pool (`lgbm_plus_report_bag`) | 13.6 | 0.104 | `lgbm_res_bag` 13.1 | +0.5 (0.6) |

Live pool, Jan–Oct 2026 only (~200 days): features + pool 17.2 vs 18.0 (−0.8, t −0.5); pool alone
16.6 (−1.3, t −0.5).
- The 18-factor pool (~30 model inputs) does about as well as the 120 hand-coded features, and
  adding it to them doesn't measurably help: **Phase 2 stays on `lgbm_res_bag`.**
- The 3 GP factors didn't help on the test years. Official pool vs hand + Fable alone: ridge −1.2
  (t −2.0, mostly 2026), LightGBM bag −0.2 (t −0.3). They stay, because removing them on test
  evidence would be selection on the test period.

Operators were corrected on Nov 11 after a code review (rolling covariance / correlation / beta now use
only rows where both inputs exist; ranks are centered; `decay_linear` needs enough observations);
both pools were rebuilt from scratch before this build.

## Looser admission rules (experiment, Nov 12)
Question: does the gate admit too few factors? `scripts/expand_pools.py` gathered every stock
formula the report-pool miners ever proposed, plus Phoenix's locally accepted list (1,900
candidates after removing duplicates). It then replayed them, best first, into copies of the
official report pool under three looser rule sets. Pools: `data/factors/report_expand_<level>/`.

| level | rules changed | admitted (pool size) |
|---|---|---|
| moderate | significance cut t ≥ 3.0 (instead of ~4.7), validation t ≥ 1.0 (instead of 2.0) | 6: 4 Phoenix, 2 GP (24) |
| loose | t ≥ 2.0, no validation cut, \|ρ\| < 0.90, joint R² < 0.85, up to 150 stock factors, 30 per field | 31: 21 GP, 6 Phoenix, 2 hand, 1 Fable, **1 random control** (49) |
| internship | the internship's archive rule: standalone IC ≥ 0.03, \|ρ\| < 0.60; Phoenix candidates only | 27 Phoenix (45) |

Paired differences, bps/day (Newey-West t), test 2024-01 .. 2026-10, 5-seed LightGBM bags:

| pool | ridge vs official pool | LightGBM on pool vs official pool | 120 features + pool vs 120 features | 0.75 `lgbm_res_bag` + 0.25 ridge vs `lgbm_res_bag` |
|---|---|---|---|---|
| official (18) | — | — | +0.45 (0.6) | +0.26 (0.5) |
| moderate (24) | +0.59 (0.8) | −0.02 (−0.0) | +0.14 (0.2) | +0.10 (0.2) |
| loose (49) | +0.91 (1.3) | −0.12 (−0.1) | +0.62 (0.7) | +0.08 (0.1) |
| internship (45) | +1.22 (1.7) | −1.25 (−1.5) | +0.22 (0.3) | +0.51 (1.0) |

- None of these beats the current Phase 2 model (`lgbm_res_bag`, 13.1) by a clear margin. The
  best is +0.6 bps with t < 1.1, and the test years have been reused for many comparisons.
- Ridge gains from more factors; LightGBM doesn't. Extra columns cost it about as much as
  pure-noise columns do (src/methods/factor_lgbm/README.md, "Why more factors didn't help").
- With the loose rules, a factor from the random-formula control miner got in: those rules
  admit noise.
- So the gate isn't what limits Phase 2. Continuous mining (`scripts/mine_loop.py`) was
  written but not started: its condition, that extra factors measurably help, wasn't met.

## Is anything left beyond the model? Residual check (Nov 12)
Question (after the looser-rules experiment): do mined factors carry information the current
model (`lgbm_res_bag` on the 120 features) lacks, and if not, why: dead, decayed or redundant?
Protocol pre-registered by Fable (outputs/experiments/resid/fable_memo.md); scripts
`control_scores.py` and `residual_check.py`; nothing after 2023 was used.

- **Control set:** out-of-sample scores of LightGBM bag + ridge + MLP on the 120 features
  (data/factors/report_resid/control*.pkl): cross-fitted by quarter in 2020–22, monthly
  walk-forward from 2023. A first single-model, yearly-fold control fired the pre-registered
  rebuild rule; it overstated what factors add (redundancy slope 0.24 → 0.10 with three models).
- **Per factor** (E1; IC with r_res, 2023): standalone vs beyond {F0099, control set}

  | group | standalone | beyond the model | share already in the model |
  |---|---|---|---|
  | Phoenix (1,430) | 0.050 | 0.006 | 89% |
  | Fable (31) | 0.036 | 0.009 | 77% |
  | GP (371) | 0.034 | 0.003 | 91% |
  | hand library (51) | 0.032 | 0.002 | 94% |
  | random-formula control (73) | 0.033 | 0.003 | 92% |
  | the 120 features themselves | 0.034 | 0.000 | 100% |

- **Composite gate** (E2; per group the 30 best by mining-period IC beyond the model, ridge
  weights from 2021–22; IC beyond the control set on 2023, NW t):

  | group | 2023 IC beyond the model | t | vs the feature composite (paired t) |
  |---|---|---|---|
  | GP | 0.039 | 5.7 | +0.015 (1.7) |
  | Fable | 0.035 | 5.1 | +0.012 (1.1) |
  | random formulas | 0.034 | 4.3 | +0.011 (1.5) |
  | hand library | 0.033 | 3.8 | +0.010 (**2.0**) |
  | 120 features (null) | 0.024 | 2.7 | – |
  | Phoenix | 0.018 | 2.3 | −0.006 (−0.5) |
  | noise | −0.002 | −0.3 | −0.025 |

- **Reading.** The factors are not dead (standalone IC holds up in 2023) and decayed no more than
  the features did; they are **redundant**. The only group over the pre-set bar is the hand
  library, which is the features rewritten as formulas (known-redundant; Fable's null arm
  for the stack). Its pass shows the feature-rank null is too weak, not that hand formulas know
  something new. Against the hand composite, no miner is ahead (GP +0.005, Fable +0.002, random
  +0.001, Phoenix −0.015), and random formulas reach the miners' level.
- **Phoenix:** the highest standalone IC and the least left beyond the model. It finds strong
  signals that the 120 features already contain.
- **Decision (pre-registered):** no fresh GP / Phoenix mining on the residual target. What is
  left is a stacking gain (~0.02–0.03 IC from a linear composite next to the three models); its
  one test-window look is held until the new-data check is in (data/live/extra/,
  outputs/experiments/newdata/notes.md), so both share one look.
- Caveat: with the three-model control the mining-years slope is still 2× the 2023 one
  (cross-fitted scores are stronger than walk-forward); decided beforehand to proceed, ranking
  by R since b_2023 = 0.05 < 0.15.
