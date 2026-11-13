# Vendored Phoenix TPE-GP core

**Source:** the user's former internship codebase *ultra_foundry*, arm
`src/ultra_foundry/arms/phoenix_tpe_gp/` (Phoenix searcher version 0.1.0; the arm itself had been
vendored into ultra_foundry from `super_foundry` on 2026-07-29, per its own VENDORED.md).
Copied here on **2026-11-11** from the extracted copy `ultra_foundry_copy/` (the user gave
permission to copy and use it). Reference files also read: `docs/PHOENIX_TPE_GP_ARM.md`,
`config/arms/phoenix_tpe_gp.yaml`, `config/system.yaml` (Central fitness policy scales),
`uv.lock` (optuna 4.9.0).

Nothing from `src/ultra_foundry/services/` (in particular `factor_intake.py`) and no credential of
any kind was copied.

## File map
| here (`vendor/`) | from (`arms/phoenix_tpe_gp/`) | status |
|---|---|---|
| `config.py` | `mining/config.py` | trimmed + port defaults (marked `port:`) |
| `expression.py` | `mining/expression.py` | unchanged except a pluggable node-count function |
| `operators.py` | `mining/operators.py` | registry restricted to translatable operators; pandas kernels replaced by translation templates |
| `evaluation.py` | `mining/evaluation.py` | scoring/gates kept; pandas evaluator removed; `perm_z` gate added |
| `torch_evaluation.py` | `mining/torch_evaluation.py` | grouped-DAG evaluator kept; kernels re-implemented with OUR operator semantics; new target/book/perm z |
| `tpe.py` | `mining/tpe.py` | sampler, grammar, waves, adaptive stopping kept; storage/resume removed; `multivariate=False` |
| `gp.py` | `mining/gp.py` | GP kept; checkpoints and archive parents removed; size checks on our node count |
| `pool.py` | `mining/pool.py` | unchanged (numpy fast path in `return_similarity`) |
| `search_diversity.py` | `mining/search_diversity.py` | `TrainReturnReference`, `select_diverse_candidates` kept |
| `submission_queue.py` | `submission_queue.py` | unchanged |
| `diagnostics.py` | `mining/diagnostics.py` | only `numeric_summary` kept |
| `console.py` | `console.py` | unchanged + `VERBOSE` switch |
| `engine.py` | `existing_engine.py` (+ `scheduler.py`, `core_searcher._methods_by_layer`) | condensed to one in-process run |

## Removed (served only the central service / persistence)
`arm.py`, `core_searcher.py` (except the stage list), `host_adapter.py` (request -> config; replaced by
`../miner.py`), `evaluation_port.py`, `archive_port.py`, `ast_codec.py`, `budget.py`, `models.py`,
`state.py`, `state_store.py`, `scheduler.py` (stage order now in `engine.run`), `errors.py`,
`version.py`, `manifest.yaml`, `mining/data.py` (parquet loader, adjusted prices, 5-day target;
replaced by `../data.py`), `mining/parallel.py` (fork/thread pools; one torch device here),
`searcher.py`; and outside the arm `phoenix_runtime.py`, `phoenix_api.py`, `phoenix_submission.py`,
the HTTP API, outbox/SQLite submission queue, Optuna SQLite storage, checkpoints, archive, AWS docs.

## Changed, file by file
- **config.py** — DataConfig keeps fields, dates, listing and liquidity rules (catalog/discovery/
  limit-up removed); TargetConfig default `entry_lag=0, exit_lag=1`; SplitConfig test `None`;
  windows `(5,10,15,21,40,63,126,250)` (252 -> 250); `max_node_count=20` (counted on our formula);
  ScoringConfig: `transaction_cost_bps=0`, `free_nodes=10`, new `portfolio="half"`,
  `quality_gates={"min_perm_z": 3.5, "min_distinct": 30}`, Central weights (uniform) and scales (system.yaml
  `mining_policy.metric_scales`) as defaults; RuntimeConfig `dtype=float64`, backend auto/cuda/cpu;
  NoveltyConfig drops the writable-archive fields, adds `use_pool_archive`; RunConfig adds
  `cycles`; new SubmissionConfig (the arm YAML's `submission` section + `max_proposals=50`).
  Validation rules otherwise identical.
- **expression.py** — `FactorCandidate.node_count` comes from `set_size_function(...)`; the miner
  installs "size of the translated formula" (`src/core/formula.size`).
- **operators.py** — kept: abs, sqrt (signed), sign, square; cs_rank, cs_zscore, cs_center;
  ts_mean, ts_std, ts_sum, ts_max, ts_min, ts_zscore, ts_bias, ts_snr, ts_cv, ts_mtm, ts_rank,
  ts_delta; all seven interactions. Dropped: tanh, sigmoid, exp, cs_gaussian, cs_mad_mean,
  cs_mad_median, cs_normalization, cs_scale, cs_softmax, ts_kurt; duplicates cs_pct_rank (= cs_rank
  order) and ts_pct_change (= ts_mtm). `implementation` holds the template into our language.
- **evaluation.py** — removed `MatrixCache`, `factor_to_weight`, `evaluate_ast`, `_daily_ic`,
  `_metrics`, full-period metrics and the pandas `Evaluator`; added `SplitMetrics.perm_z` / `distinct_per_day` and the
  `min_distinct` / `min_perm_z` checks (last train gates, also in `_gate`). Scoring functions unchanged.
- **torch_evaluation.py** — kept the device-resident matrices, grouped DAG execution, Phoenix's
  rank/IC kernels, sign from the train long-short return, gate/quality/complexity calls. Changed:
  every operator follows `src/core/ops.py` (min periods `max(2, w//2)`, partial start windows,
  Kahan-compensated window sums in time order + pandas' exact constant-window mean/std, centered cs_rank, `div` mask 1e-12, NaN-preserving sign,
  pandas rolling-rank percentile); long-short book = top half vs bottom half (or Phoenix's linear
  weights); Sharpe/return/drawdown over the split's own days; coverage and day ratios after the
  warm-up year; no deciles/stability/full-period metrics; new `_perm_z` (FactorStore.incremental's
  permutation test, 5 nearest pool factors + F0099, on the train split); value-keyed subtree
  sharing within a wave and an LRU cache of candidate cores between waves; `evaluate_values` for
  the archive (our pool).
- **tpe.py** — removed SQLite storage helpers, lock retries, stale-trial recovery, resume
  rehydration, legacy re-evaluation, quantum limits, wave-size limiter, budget cancellation and the
  `study.optimize` path; in-memory study; `seed_offset` per cycle; `multivariate=False`.
- **gp.py** — removed checkpoint save/restore and `_make_with_archive_parent`; mutation/crossover
  validity uses `candidate.node_count` (our size); no wasted breeding after the last generation.
- **engine.py** — one class `LayeredEngine` with Phoenix's `_score_search_candidates` (global
  archive term restored with our pool), `_gp_seeds`, `_run_tpe`, `_run_gp`, `_select` (archive check
  on validation), `finalize_proposals` (quality_diversity, archive correlation passed through).
  Protocol objects, request ids, behavior rehydration, outbox and feedback handling removed.
