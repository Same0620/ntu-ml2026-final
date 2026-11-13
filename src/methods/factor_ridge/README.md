# factor_ridge — ridge on the factor pool's daily ranks

**Idea.** The simplest way to combine a factor pool: a linear model on each stock factor's
daily rank. It has no random seed, so comparing two pools with it measures the pools, not
training noise. That is why `scripts/compare_miners.py` reports it next to the LightGBM bag.

- Inputs: the `xs_<id>` columns of the pool panel (daily ranks of every stock factor, including
  the fixed effect F0099). Market-wide factors are the same for every stock and can't change a
  linear ranking, so they are not used.
- Model: `methods/ridge` (`Ridge(alpha=3000)`, target `r_res` clipped at 0.5% / 99.5%, missing
  ranks → 0). Rule: `beta_neutral`.
- Variants: `fridge_res` (live pool), `fridge_res_report` (report pool), `fridge_<pool>` for every
  experiment pool in `data/factors/`.
- Results, Jan 2024 – Oct 2026 (miner head-to-head): the base hand pool scores 9.3 bps/day.
  The Fable pool scores 11.5 (+2.2, t 2.9), the best of all arms. See src/miners/README.md.
- Cost: under 0.1 s per fit (34 monthly fits in ~2 s).
