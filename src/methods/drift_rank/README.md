# drift_rank — baseline, no learning

**Idea.** Some stocks persistently rise during the trading session and others fall ("tug of
war" between overnight and intraday returns, Lou, Polk & Skouras 2019). Rank stocks each day by
their mean open→close return over the previous 250 days.

- Score: `xs_intra_mean_250` (the day's rank of that mean). Nothing is fitted.
- Target: `r_rel`. Rule: `balanced` (top 25 → 1).
- Result (Jan 2022 – Oct 2026): 7.2 bps/day, t 6.3, 78% of months positive, IC 0.074.
- Use: the reference any learned method must beat.

Reference: D. Lou, C. Polk, S. Skouras (2019), "A tug of war: Overnight versus intraday expected
returns", *Journal of Financial Economics* 134(1), 192–213.
