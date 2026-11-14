# New raw fields F0041–F0079: do they add information beyond the model? (Nov 15)

Data: TWSE / TPEx after-close reports from 2020 (day trading, margin and short balances,
securities lending, gross institutional flows, closing order book, valuation), downloaded by
`scripts/backfill_extra.py`, parsed into `data/live/extra/` (not in git; `backfill_extra.py parse`).
Protocol, written before any value was seen: [notes.md](notes.md); library: [hypotheses.csv](hypotheses.csv)
(46 hypotheses + 3 valuation "controls"). Only 2021–2023 was used; the test window 2024-01..2026-10
has not been looked at.

Run from the repo root:
```
python scripts/newdata_check.py integrity               # -> integrity.txt
python scripts/newdata_check.py test --pool report_resid   # -> test.json, test_columns.csv
python outputs/experiments/newdata/followup.py          # -> followup.json (control alarm, robustness)
```

## Results
**Integrity (no returns looked at):** coverage 96–100% of stock-days per field, no month under 50%.
Identities hold: gross buy − sell = the old net fields on 99.97–100% of stock-days (TPEx trust
97.3%); margin / short / lending balance = previous + flows on 99.2–100%; bid ≤ close ≤ ask 98%.

**Pre-registered test** ("beyond" = per day, after regressing out F0099 and the scores of
lgbm_res_bag, ridge_res, mlp_res; E = R − b × S with redundancy slopes b = 0.10 / 0.18 / 0.05):

| Test | Result | Rule | Verdict |
|---|---|---|---|
| P1: ridge on 2021–22, evaluated on 2023 | IC beyond 0.041 (t 5.6); vs feature-rank null +0.017 (paired t 1.48) | paired t ≥ 2 | fail |
| P2: fit-free sign × rank composite, 2021–23 | E 0.0154 (t 4.4); 2021 +0.010, 2022 +0.025, 2023 +0.011 | E ≥ 0.015, t ≥ 2.5, > 0 every year | **pass** |
| Control alarm (notes §3) | PE E 0.013 (t 2.5), dividend yield 0.014 (t 2.9), PB 0.002 | E > 0.01 with t > 2 → rethink | **fires** |
| Robustness: P2 with the valuation levels also regressed out | E 0.0133 (t 3.9); +0.009 / +0.020 / +0.011 | (not a pass/fail test) | holds, below 0.015 |

By family (2023 excess E): securities lending +0.017, short +0.006, fundamental +0.004, flows 0.000,
day trading −0.001, book −0.002, margin −0.008.

Data note: the foreign-dealer gross / net fields (F0063–F0065) are zero for every stock in the
exchanges' own files (e.g. 2330 on 2023-03-15: 0 / 0 / 0), so `fdealer_net5` is empty and the
composite has 45 live columns, not 46. A source gap, not a parser miss.

## Rethink and the one test-window look (Nov 15)
The control alarm fired, so Fable re-designed the comparison before anything else was computed
([rethink_memo.md](rethink_memo.md), section 2): residualize per day also on PB, PE, a PE-missing
dummy, dividend yield, size / liquidity (`ts_mean(F0007, 60)`) and price level (F0079); keep the
composite frozen. Code: [rethink_run.py](rethink_run.py) (`step0`, `t1`), [rethink_stack.py](rethink_stack.py).

| Step | Window | Result | Rule | Verdict |
|---|---|---|---|---|
| Step 0 (trial 5) | 2021–23 | E 0.0136 (t 3.8); +0.011 / +0.020 / +0.0097 | ≥ 0.0075, t ≥ 2.5, > 0 every year | continue |
| **T1, primary (the one look)** | **2024-01..2026-10** | **E 0.0117 (t 3.3); 2024 +0.015, 2025 +0.014, 2026 +0.005** | same | **pass** |
| S1 stack, descriptive | same | γ = 0.25 (chosen on 2023). IC 0.0985 → 0.1035 (+0.0050, t 3.3; +0.003 / +0.009 / +0.002); score 13.42 → 13.61 bps/day (+0.19, t 0.45; +0.1 / +1.1 / −0.8) | paired IC t ≥ 2.5, > 0 each year, bps ≥ 0 | pass |

S1 deviations from the memo: CTRL is the cached 5-seed `lgbm_res_bag` walk-forward (not 20 seeds),
and the null arm A (feature-rank composite) was not computed, so "new data beats re-using our own
features" is not tested. Ledger: 5 trials on 2021–23, 1 look on the test window.

**Conclusion:** the new after-close data holds information the 120-feature model does not have,
confirmed out of sample (first time in this project: every mined-factor pool was redundant).
Securities lending carries most of it. Stacked on the model it raises ranking accuracy by about
5% (IC +0.005), worth about +0.2 bps/day, which the score cannot tell from noise (t 0.45). Phase 2
is unchanged (memo section 3: the bar is a bps gain with t ≥ 2, plus a daily download of six more
datasets before 09:00). Next, if there is time: a miner round on the new fields (its own trial
count) and the null arm A.
