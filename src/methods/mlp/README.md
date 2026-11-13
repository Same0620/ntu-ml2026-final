# mlp — small neural network

**Idea.** A non-linear model of a different family from trees, for comparison and for the
ensemble.

- Inputs: every `xs_*` rank (missing → 0) plus market-wide inputs standardized with training
  mean/std and clipped to ±5.
- Network: 2 hidden layers (64, 32), ReLU, dropout 0.2; AdamW (lr 1e-3, weight decay 1e-4),
  batch 4096, MSE on the target in percent units. Early stopping on the last 10% of training
  dates (patience 4, max 40 epochs). Average of 3 seeds (0, 1, 2). Uses the GPU if present.
- Variants: `mlp_res` (target `r_res`), `mlp_xs` (target `r_rel`). Rule: `beta_neutral`.
- Results (Jan 2022 – Oct 2026), `mlp_res`: 10.4 bps/day (10.8 with latest US session), t ~10,
  93–95% of months positive, IC ~0.099.
- Cost: ~4 s per fit on an RTX 5070 laptop GPU.

References: PyTorch (Paszke et al. 2019, *NeurIPS 32*); AdamW (Loshchilov & Hutter 2019, *ICLR*).
