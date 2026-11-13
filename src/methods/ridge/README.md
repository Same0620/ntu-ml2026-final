# ridge — linear model on per-day factor ranks

**Idea.** A linear combination of factors (the classic way to combine factors into one score),
using each factor's rank among stocks on the same day so outliers and scale don't matter.

- Inputs: every `xs_*` column (ranks of all per-stock factors and betas); missing ranks → 0.
- Model: `sklearn.linear_model.Ridge(alpha=3000)` on the target clipped at its 0.5% / 99.5%
  quantiles. Results barely change for alpha between 300 and 30,000.
- Variants: `ridge_res` (target `r_res`), `ridge_xs` (target `r_rel`). Rule: `beta_neutral`.
- Results (Jan 2022 – Oct 2026): `ridge_res` 10.3 bps/day, t 10.5, 93% of months positive.
- Training-window test: expanding window (all history) beat the last 2–3 years only.
- Feature ablation (leave one group out): long-run intraday/overnight means IC 0.088 → 0.066;
  institutional flows 9.8 → 7.7 bps; other groups small.
- Strengths: fast (< 1 s per fit), interpretable coefficients, stable. Weakness: no interactions.

References: A. Hoerl, R. Kennard (1970), "Ridge regression", *Technometrics* 12(1); scikit-learn
(Pedregosa et al. 2011, *JMLR* 12).
