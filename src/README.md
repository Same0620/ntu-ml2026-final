# src/ — how the code fits together

```
src/
├── core/           toolkit ("API") every method and miner builds on  → core/README.md
├── data_sources/   downloads that keep data/live/ current            → data_sources/README.md
├── methods/        one folder per method (models: features -> 0/1)   → methods/README.md
└── miners/         one folder per factor miner (formulas -> pool)    → miners/README.md
```
Scripts in `scripts/` are the only entry points; they wire these pieces together. Two input
systems exist side by side: the hand-coded panel (`core/features.py`, used by the Phase 2
default `lgbm_res_bag`) and the factor store (`core/factors.py`, data/factors/README.md,
used by `methods/factor_lgbm` and filled by the miners). `tests/test_smoke.py` checks the
no-lookahead rule, the Phase 2 pipeline and that every method/miner imports.

## Data flow
```
data_sources/*  ──►  data/live/*.csv  ──►  core.features.build_dataset()  ──►  panel
                                                                               │
                         one row per (date, stock): ~120 inputs + targets  ◄───┘
                                                                               │
     method.fit(train rows, inputs) ; method.predict(test rows) ──► scores ◄──┘
                                                                               │
     core.decisions.decide(scores, rule) ──► 0/1  ──►  core.evaluation (backtest)
                                                   └──►  core.submission (files)
```

## Rules the toolkit guarantees
1. **No lookahead.** A panel row for (stock, day t) only contains information known before
   09:00 on day t. Stock factors are computed from day-t data and shifted one trading day in
   `core/features.py`; global data is merged as of the last date strictly before t.
2. **Training never sees the test period.** `core.evaluation.walk_forward` fits a fresh method
   on rows before each month and predicts that month; Phase 1 does the same per month;
   Phase 2 trains on everything before the session date.
3. **Files match the template byte for byte** (BOM, line endings, id order): `core.submission`.

## Adding a method
1. Copy a folder in `src/methods/` (e.g. `ridge/`) to `src/methods/<new_name>/`.
2. In `method.py`, subclass `core.method.Method`, implement `fit` and `predict`, and set
   `VARIANTS = {"<name>": YourClass}` (more entries for variants).
3. `python scripts/list_methods.py` shows it; `python scripts/backtest.py <name>` evaluates it;
   `--method <name>` works in `make_phase1.py` and `predict_day.py`. Nothing else changes.
4. Write its `README.md` (idea, inputs, parameters, results, references) for the report.

## Glossary
| Term | Meaning |
|---|---|
| panel | the table from `build_dataset()`: one row per (date, stock) |
| factor / input | any non-target column of the panel |
| `xs_<factor>` | that factor's rank among stocks on the same day, scaled to −0.5…+0.5 |
| `r` | open→close return of the row's day (what the score uses) |
| `r_rel` | `r` minus that day's average return |
| `r_res` | `r` minus beta × that day's average (beta from the previous 250 days) |
| score | for a method: its output per row (higher = more likely up). For a file: mean (2ŷ−1)·r |
| IC | daily rank correlation between scores and `r`, averaged over days |
| bps | 0.01%; scores in tables are usually shown in bps |
