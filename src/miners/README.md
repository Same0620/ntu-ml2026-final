# src/miners/ — factor miners (one folder each)

A miner **proposes** factor formulas; it never edits the pool. `scripts/mine.py <miner>` runs it,
scores its proposals against the current pool, and sends them best-first through the admission
gate (`FactorStore.admit`, documented in data/factors/README.md). Every decision is logged.

```
miners/
├── hand/      the hand-written library (original features as formulas + cross-market ideas)
├── gp/        genetic programming, fitness = the gate's own mining-period criteria
├── random/    random search with GP's generator and no evolution (baseline for comparisons)
├── fable/     hypothesis-driven proposals written by a Fable 5.2 researcher (mining-period evidence only)
└── phoenix/   the Phoenix TPE + GP miner from the user's internship codebase
```

## Comparing miners (`scripts/compare_miners.py`)
Each arm starts from the same base pool (the hand library) in its own pool directory
(`data/factors/report_<exp>_<arm>/`), mines under the same rules, and is judged on 2024-01 ..
2026-10, which no miner or gate saw. Protocol (from the methodology review, Nov 11):
- **Primary:** P1 = incremental IC of the arm's factors combined, over the base pool + fixed
  effect, on the test years (Newey-West t), also tested arm vs arm (paired daily difference);
  P2 = model on the arm's pool minus the same model on the base pool, paired daily bps (Newey-West
  t), for ridge (`fridge_`, deterministic) and a 5-seed LightGBM bag (`flgbm_bag_`). A single
  LightGBM seed is not enough: on one pool seed 0 vs seed 1 differ by 1.8 bps/day (t 2.8), and a
  5-seed bag still carries ~0.8 bps of seed noise that the t-stat does not include. The miner,
  not the seed, is the unit: `by_miner.csv` averages seeds, zero-admission ones included.
  With ~690 test days, gaps under ~1.5–2 bps/day or ~0.015 IC can't be resolved. Decision rule
  (second review): a winner needs a paired P1 t ≥ 2.5 against every other miner (Holm), a
  positive ridge gain, and a positive LightGBM-bag gain with t ≥ 2; otherwise "no single winner".
- **Secondary:** funnel (evaluated → proposed → failed mining gate / failed validation →
  admitted), decay (IC mining → validation → test, test sign hit rate), diversity (mean |ρ|,
  effective number of factors), uniqueness (each factor's largest |ρ| with another arm's factors:
  unique < 0.5, shared ≥ 0.8), compute per admitted factor.
- **Not equalized:** formula budgets differ by nature (GP 1,500 per seed, Fable 179 probes);
  each miner pays for its search through its own significance cut.
Output: `outputs/experiments/<exp>/summary.csv`, `by_miner.csv`, `p1_pairs.csv`, `factors.csv`,
`uniqueness.csv`.

## Head-to-head results (Nov 11, `--exp h2h`, base = hand pool, test 2024-01 .. 2026-10)
| miner | seeds | formulas tried | admitted | P1 inc. IC (t) | ridge gain bps (t) | LightGBM-bag gain bps (t) |
|---|---|---|---|---|---|---|
| fable | 1 | 179 probes | 5 | **0.025 (5.0)** | **+2.2 (2.9)** | **+1.6 (2.0)** |
| phoenix | 1 | 3,600 | 2 | 0.012 (2.9) | −0.1 (−0.2) | +1.0 (1.4) |
| gp (fixed fitness), 3 seeds | 3 | 1,582 each | 3 / 2 / 1 | 0.012 avg (3.3 / 4.4 / 0.4) | +0.6 avg | −0.1 avg |
| gp (first fitness), 3 seeds | 3 | 1,562 each | 0 / 2 / 0 | 0.007 avg | +0.4 avg | +0.0 avg |
| random search | 1 | 593 | 0 | – | 0 | 0 |
Base pool alone: ridge 9.3 bps/day, LightGBM bag 11.3.

- **Fable leads on every metric**, and its ridge and bag gains are positive in 2024, 2025 and 2026.
  It is still not a clean winner under the rule above: paired P1 vs Phoenix +0.013 (t 2.2), vs
  gpfix_s0 +0.010 (t 1.8), vs gp_s1 +0.003 (t 0.6). Caveats: (1) a model with a mid-2026
  knowledge cutoff has priors that overlap the test years; (2) 179 probes understates its
  effective search; (3) two of its five factors are market-wide, which GP and Phoenix can't make.
  The ridge gain doesn't use those two.
- **GP beats random search** (random admitted nothing from 593 formulas), but its seeds vary a
  lot (0–3 admissions, P1 0.002–0.021). One seed is an anecdote.
- **Phoenix finds different factors.** Its two (short-horizon high-price signal-to-noise ×
  close z-score; abnormal trade count + high-price volatility) have |ρ| < 0.5 with every other
  arm's factors. LightGBM gains from them (+1.0, mostly 2026); ridge doesn't.
- **Convergence:** the 20-day gap-reversal factor (−Σ rank(open / previous close − 1)) was found
  independently by Fable, gp_s1 and gpfix_s1 (|ρ| 0.69–0.93), and Fable's industry-demeaned
  2-day reversal ≈ gpfix_s0's (|ρ| 0.92).
- **Recommendation (methodology review):** don't pick one miner from the test years. Build the
  official pools as a fixed sequence, each batch mined against what the previous one left: hand →
  fable → fixed GP (3 seeds, one batch) → Phoenix (seed fix done; finalists ranked by
  `search_fitness`, done).
- **Official pools (built Nov 11 in that order):** report and live each gained 5 Fable + 3 GP
  factors and nothing from Phoenix; 18 factors each. Results and members: data/factors/README.md.

## Suggested reading (from the methodology review; verify page numbers before citing)
Harvey, Liu & Zhu (2016, RFS) on t > 3 for searched factors; White (2000) Reality Check and Hansen
(2005) SPA; Romano & Wolf (2005) stepwise testing; Bailey & López de Prado (2014) deflated Sharpe and
Bailey et al. (2017) PBO; McLean & Pontiff (2016) out-of-sample decay; Allen & Karjalainen (1999) and
Neely, Weller & Dittmar (1997) on GP trading rules; Kakushadze (2016) 101 Formulaic Alphas; Yu et al.
(2023, KDD) AlphaGen; Zhao et al. (2024) QuantFactor REINFORCE; Wang et al. (2023) Alpha-GPT; Tang et
al. (2025, KDD) AlphaAgent; Diebold & Mariano (1995); Politis & Romano (1994); Lou, Polk & Skouras (2019).

## Running and tuning the gate
`python scripts/mine.py <miner> --vintage report|live [--budget N] [--dry-run] [--set FIELD=VALUE ...]`
- `--set corr_threshold=0.8` (or any `AdmissionPolicy` field: `r2_threshold`, `max_per_field`,
  `valid_t`, `min_coverage`, ...) changes the admission rules for that run; the rules used are
  recorded with every decision in `mining_log.csv`.
- Each real run appends its search size to `data/factors/<vintage>/mining_runs.csv`. A miner's
  significance cut is based on everything it has evaluated in that vintage, so repeated or larger
  searches need stronger evidence.

## Contract (`src/core/miner.py`)
```python
from src.core.miner import Miner

class MyMiner(Miner):
    def run(self, store, budget=None):
        # store.compute(formula) -> date x stock values (row t known before day t's open)
        # store.evaluate(values)  -> raw metrics; store.quick_fitness(formula, values) -> fitness
        # Search only on the mining period (store.mask["train"]); validation is for the gate.
        self.n_tried = ...   # how many distinct formulas you evaluated (raises the bar)
        return [dict(name="...", formula="...", description="..."), ...]

MINERS = {"my_miner": MyMiner}
```
`__init__.py` is one line: `from .miner import MINERS`.

## Rules for miners
- Formulas use only ids and the operators in `src/core/ops.py` (`python scripts/factors.py try "<formula>"`
  checks one). Windows ≤ 250 days, ≤ 20 nodes.
- Don't build factors from raw price or volume **levels** (e.g. `cs_rank(F0004)`): they act as a
  stock identity and the permutation test rejects them. Use returns, ratios or changes.
- Market-wide formulas (same value for every stock) are only accepted from the hand miner;
  turn a market series into a stock factor through an interaction such as
  `ts_beta(<stock return>, delay(<series return>, 1), 250) * <series return>`.
- The gate's significance cut grows with the number of candidates a miner has tried in a vintage,
  so trying 10,000 formulas is fine; the bar just rises (about 4.6).
