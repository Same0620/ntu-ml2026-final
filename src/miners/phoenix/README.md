# phoenix — the Phoenix TPE-GP miner (ported from the internship codebase)

`python scripts/mine.py phoenix --vintage report [--budget N] [--dry-run]`

Phoenix is the layered TPE + GP factor searcher from the user's internship codebase
(ultra_foundry `arms/phoenix_tpe_gp`). Its search core is vendored in `vendor/`
(see [VENDORED.md](VENDORED.md)); `miner.py`, `data.py` and `translate.py` adapt it to our
factor store and formula language. Every adaptation is listed below.

## What Phoenix does
Factors are built in **layers**. A layer-0 factor is one field with an optional time-series
operator (window from 5..250), an optional unary operator and a final cross-sectional
normalization. A layer-k factor is an **interaction** (+, -, x, /, or the same on z-scores) of one
member of the layer k-1 pool and one member of the cumulative pool of layers 0..k-1, each side
optionally wrapped (cross-section / time-series / unary), optionally wrapped again, then
normalized cross-sectionally. Each layer runs up to three stages:

1. **TPE** (Optuna's Tree-structured Parzen Estimator). Every grammar choice (field or parent ids,
   operators, windows, on/off flags) is a categorical parameter. 80 random start-up trials, then
   TPE, with 5% of trials scheduled as pure random exploration. Trials are asked and told in
   synchronous waves of 100 that are evaluated together on the GPU; duplicates are pruned. After
   the baseline number of trials the stage keeps adding batches of 100 until it has as many
   locally accepted candidates as the layer's pool size, or reaches max trials.
2. **GP** (layer >= 1). Initial population: 35% the best TPE candidates (diversified), 45% fresh
   random combinations of pool members, 10% mutated combinations, 10% one-field mutations of the
   layer's pool from the previous cycle. Each generation keeps 10% elites, adds random immigrants
   (5%, growing with stagnation up to 25%) and fills the rest by tournament selection (size 5):
   55% subtree crossover, 35% mutation (operator, window, field, swap a branch for a pool member,
   insert / delete / shrink a wrapper), 10% copy. Depth is preserved; it stops early after 10
   stale generations.
3. **Select** (all but the last layer). The layer pool is chosen from the locally accepted
   candidates (all train and validation gates passed). Candidates whose validation long-short
   returns correlate >= 0.6 with the external archive are dropped. The rest are picked greedily
   by validation quality x diversity weight; a pick is refused if its return correlation >= 0.6
   or structural similarity >= 0.85 with what is already chosen (or lower pools), or if it breaks
   the caps of 6 per primary field / 12 per binary operator. Remaining slots are filled with the
   constraints relaxed.

**Search objective** (TPE and GP, train split only):
- *quality*: Central's five metrics on the train split (IC, ICIR, long-short Sharpe, annual
  return, max drawdown), each divided by its scale, with equal weights, minus a complexity
  penalty.
- *tiering*: the quality is squashed by softsign into a tier. Candidates that pass every train
  validity gate land in [0, 1); failing ones land in (-1, 0), so they can never outrank a valid one.
- *penalty*: the result is multiplied by a soft quality penalty (each metric rises from 0.1 at
  its floor to 1 at five times the floor).
- *novelty*: the result is multiplied by a novelty weight. It is set by the maximum |correlation|
  of the candidate's daily long-short series with the archive, with the lower layers' pools, and
  with a running quality-first set of current-layer representatives. The weight is 1 below 0.3 and
  falls linearly to 0 at 0.6.

**Proposals**: all locally accepted candidates, ranked by their train fitness, then chosen
greedily by fitness x diversity weight. The diversity weight comes from validation long-short
correlation (full weight below 0.3, hard limit 0.9) and counts correlation with the archive too.
Shortlists of 5x the limit are taken in turn, up to 50 proposals.

## Adaptations (what our setting required)
| Phoenix (internship) | Here | Why |
|---|---|---|
| parquet fields, adjusted prices | `store.fields.aligned(fid)`, F0001-F0019 (stock fields) | our data; market series (F0020-F0039) have no cross-section, so every depth-0 tree over them is invalid; F0040 exists for 4 stocks |
| target: 5-day return from t+1 | **same-row** `store.r_res` (1 day, open->close) | fields are already lagged (row t known before day t's open) |
| default target mode | **`pool_residual`**: r_res minus its same-day OLS projection on the z-ranked stock pool (incl. F0099) | admission tests incremental IC beyond the pool and the fixed effect; raw r_res IC rewards fixed-effect / pool-explained factors the gate rejects (smoke test: 0/50, best incremental t 4.0). `PhoenixMiner(target="r_res")` keeps raw r_res |
| splits train / validation / test over 2005-2019 | Phoenix train = mining period minus its last year; Phoenix validation = last year of the mining period; rows after the mining period are cut off before the evaluator | search only on `store.mask["train"]`; our validation/test stay unseen (report: 2020-21 / 2022) |
| 10 bps costs, linear demeaned weights | no costs; book = long top half / short bottom half, equal weight (`portfolio="linear"` keeps Phoenix's) | our score is mean (2y-1)·r |
| metrics averaged over the whole index (zeros outside the split) | Sharpe / return / drawdown over the split's own days | removes the dilution |
| coverage / IC-day ratios over the split | measured on rows after 2020 (as our coverage rule) | 250-day windows in a short history |
| limit-up-at-entry exclusion | dropped | our score counts every stock every day |
| gates: coverage, days, breadth, IC, ICIR, validation Sharpe, sign | same + **`min_perm_z` = 3.5** on the train split, using FactorStore.incremental's stock-label permutation test (5 nearest pool factors + F0099, on the GPU, identical numbers), + **`min_distinct` = 30** values per day | without the first the search fills its pools with static size/volatility "stock identity" factors that the permutation test rejects (3.5 ≈ the ~4.5 cut for ~10k tries x sqrt(2/3 of the years)); the second is our quality rule (sign(...) outputs were certain rejections) |
| Central weights/scales from the server | uniform weights (Central's rule below 100 archive factors), scales from system.yaml | no server |
| free nodes 15 of max 64 (Phoenix nodes) | free 10, cap 20, counted on the **translated formula** | the gate's cap and penalty |
| windows ... 252 | ... 250 | gate cap |
| max_depth 3 | 2 | 20 formula nodes; depth 2 already hits the cap often |
| operators (38 in Phoenix's built-in registry) | the 26 translatable ones (`vendor/operators.py`) | our language; dropped ones listed below |
| operator semantics (pandas, full-window min periods) | OUR semantics in the torch evaluator (min periods w//2, centered cs_rank, ...) | proposals are computed by `store.compute`; the run prints the parity check |
| optuna 4.9 (independent TPE) | optuna 5 with `multivariate=False` | optuna 5 changed the default |
| float32 CUDA | float64 (CUDA, or torch CPU fallback) | price/volume levels need float64 window sums |
| global archive: Central's | **our stock pool** (`store.pool("stock")`, incl. F0099): its train long-short series enter the novelty weight, its validation series the select-time check and the finalizer | avoid rediscovering the pool |
| continuous rounds, outbox, central admission | one run of `run.cycles` (default 1) cycles; proposals to `scripts/mine.py` (quality-diversity mode, max 50) | the gate is our admission |
| — | `n_tried` = distinct formulas actually computed | mine.py's significance cut |

Operators without an equivalent in `src/core/ops.py`: tanh, sigmoid, exp, cs_gaussian,
cs_mad_mean / cs_mad_median (need a cross-sectional median), cs_normalization (cs min/max),
cs_scale (only up to a factor n), cs_softmax, ts_kurt. cs_pct_rank and ts_pct_change are the
same as cs_rank (order) and ts_mtm (pct).

## Budget and run time
`--budget N` scales the stage sizes so the baseline run evaluates about N candidates (TPE trials
linearly; GP population, generations and, below the default, pool sizes with the square root).
No budget = Phoenix's configured sizes: TPE 500 / 600 / 700 trials (max 1000 / 1500 / 1500),
GP 200 x 10 at layer 1 and 300 x 15 at layer 2, pools 60 / 80 / 100. Fixed seed 423, so runs are
deterministic (checked: two identical runs give identical proposals).
Trees over 20 formula nodes are refused before evaluation (they show as `node_cap` errors; most
of them come from layer-2 GP). A default run takes about 5 minutes on the RTX 5070 laptop GPU
(~4 min search + ~1 min for the gate); `--budget 16000` or `PhoenixMiner(run={"cycles": 2})` is
~10 min. Small budgets (< ~1500) starve layer 0 under the permutation gate. Variants for
experiments: `PhoenixMiner(target="r_res")`, `PhoenixMiner(scoring={"quality_gates": {...}})`,
or any nested override of `DEFAULTS`.

## Open issues
- **Layer 0 starves on a rich pool.** The layer-0 pre-filter (permutation z ≥ 3.5 against the 5
  nearest pool factors + F0099) is applied to single-field candidates. With the 10-factor h2h base
  pool, layer 0 kept 43 candidates; with the 18-factor official report pool, 7; with the live pool,
  0 (best permutation z 2.9), so layers 1–2 never ran and the search stopped after 607 formulas.
  Building blocks don't need to be significant on their own. A possible fix is a lower layer-0
  threshold (e.g. 2.0) with 3.5 from layer 1 on, but that is a methodology change, so it waits
  for a review.
- **Tuning trials.** The defaults were chosen with ~17k read-only formulas on the report pool
  (table below), whose admission outcomes, including 2023 validation, guided the choices. They are
  recorded in `data/factors/report/mining_runs.csv` (a `dry_run` row), so Phoenix's cut on the
  report pool is ~4.6, not 4.35. Expect weak test results for borderline admissions.
- **Seeds.** `--param seed=N` sets Phoenix's `run.seed` (fixed Nov 11; before that it was ignored
  and every run used 423).
- **Finalists (changed Nov 11, after the head-to-head).** Phoenix's own finalizer offered 50 of
  ~1,400 locally accepted candidates ranked by its 2-year composite, and 42 of 50 then failed the
  gate's incremental t. Default now `finalists="gate"`: every locally accepted candidate is
  re-ranked by the gate's mining-period fitness (`store.search_fitness`, already counted in
  `n_tried`), kept if ≥ 3.0, and picked greedily with |ρ| < 0.80, as the GP miner does.
  On the h2h base pool (dry run): 1,386 accepted → 442 with fitness ≥ 3 → 28 decorrelated
  proposals → **3 admitted** (vs 2 of 50 before); the re-ranking adds ~18 min of CPU.
  `PhoenixMiner(finalists="phoenix")` restores the original finalizer. The h2h `phoenix` arm
  used the original.
- Layer 2 is mostly out of reach under 20 nodes (`ts_cv`-style translations repeat their
  subtree), so the terminal layer contributes few proposals.
- Search fitness is computed on 2020-21 only and proposals are ranked by it (Phoenix's rule).
  Several top candidates (incremental t ~5-7) fail 2023 validation.
- tanh, sigmoid, exp, cs_gaussian, cs_mad_*, cs_normalization, cs_softmax and ts_kurt are
  unavailable until src/core/ops.py has them.

## Files
`miner.py` (adapter, defaults, budget), `data.py` (store -> Phoenix bundle, pool-residual target),
`translate.py` (Phoenix AST -> formula text), `vendor/` (Phoenix), `VENDORED.md`.

## Test results (Nov 11, report pool: 5 stock factors + F0099, RTX 5070 laptop GPU)
**Default run** (no budget, seed 423), during the port: a read-only copy of `scripts/mine.py`'s
ranking (`store.search_fitness`) and `store.admit(..., log=False)`. (The real command is fixed and
now runs end to end; the head-to-head run below used it.)
- Phoenix: 5,603 candidates, **3,600 distinct formulas computed** (`n_tried`); 1,386 locally
  accepted; 2,103 refused (mostly the 20-node cap at layer 2); layer pools L0 43 / L1 80.
- Time: 246 s search, **300 s in total** with the gate. Significance cut: 4.35.
- **2 of 50 admitted**:

| formula | ic_train | ic_valid | inc_t | inc_t_valid | perm_z | max_corr |
|---|---|---|---|---|---|---|
| `cs_zscore(cs_demean(ts_mean(F0002, 5) / ts_std(F0002, 5)) * ts_zscore(F0004, 5))` | 0.048 | 0.036 | 6.68 | 2.16 | 7.25 | 0.33 |
| `cs_zscore(cs_zscore(abs(F0006 / ts_mean(F0006, 10) - 1)) + cs_zscore(ts_std(F0002, 5) / ts_mean(F0002, 5)))` | 0.058 | 0.054 | 5.60 | 2.05 | 5.03 | 0.31 |

  In words: a 5-day high-price signal-to-noise ratio times the 5-day close z-score, and an
  abnormal number of trades plus 5-day high-price volatility.
- The other 48 were rejected: 42 for incremental t below the cut, 4 for permutation z (4.0-4.3
  against 4.35), 1 for |rho| 0.80 with the first admission, 1 for validation t.
- Most proposals are layer-1 interactions of short-horizon (5-15 day) price features.

**Smoke test** (`python scripts/mine.py phoenix --vintage report --budget 300 --dry-run`, first
version of the port: raw r_res target, permutation gate on F0099 only at 2.5): 50 proposals,
0 admitted, best incremental t 4.0, 55 s.

**How the defaults were chosen** (budget 2000 unless noted, read-only harness):

| variant | proposals | admitted | typical failure |
|---|---|---|---|
| r_res target (smoke, budget 300) | 50 | 0 | incremental t (median ~1.5) |
| pool-residual target, gate 2.5 on F0099 only | 50 | 0 | permutation z: size/liquidity levels (F0007) |
| pool-residual, gate 3.5 with the gate's own construction | 21 | 0 | 2023 validation, t just under the cut |
| same, default size | 50 | 2 | incremental t |
| same, default size, `cycles=2` (9.4 min, 7,716 formulas, cut 4.51) | 50 | 2 (the same two) | incremental t |

One cycle was kept as the default: a second cycle doubled the run time and raised the cut
without adding admissions.

**Checks**
- *Parity.* Torch evaluator vs `src/core/formula.evaluate`:
  - 146 random trees covering every kept operator: 0 differ beyond 1e-6 relative, same NaN
    pattern (GPU and CPU).
  - On every run's proposals: same NaN pattern; mining-period IC equal to ~1e-5. The only
    differences are ties broken differently (one rank step) where pandas' compensated sums
    hit exact equalities.
- *Permutation gate.* `perm_z` on the GPU reproduces `FactorStore.incremental` exactly.
- *Determinism.* Two seeded runs gave identical proposals.
- *Live vintage.* Inner train 2020-2022, inner validation 2023; it runs. A budget of 300 yields
  no proposals because the strict gate leaves layer 0 empty; use budget >= ~1500.
