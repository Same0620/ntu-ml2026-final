# logreg_v1 — first baseline (kept for comparison)

**Idea.** Classify up vs down directly: logistic regression on raw factors, label = sign of the
full return, sample weight = |return| (so the classifier's 0.5 threshold matches the score's
"expected return > 0").

- Inputs: raw (non-rank) factors, median-imputed and standardized. `C = 0.01`.
- Target: `r` (the full return). Rule: `sign`.
- Results (Jan 2022 – Oct 2026): 7.3 bps/day, t 4.0, 71% of months positive; negative on
  Jun–Aug 2026 (−3.6 bps).
- Why it's weaker: predicting the full return makes it bet on the whole market's direction (its
  first Phase 1 file called only 21% of cells "up"), which is the noisy part of the score.
