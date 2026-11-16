# Nov 16, 2026: why ~120 inputs still lost 52 bps

`diagnose.py` (run from the repo root; `--teammate file.csv` adds a second file) writes results.txt,
feature_ic.csv (every input: historical IC, IC on crash days, IC on Nov 16) and buckets.csv. Its
inputs in `data/` are gitignored: they hold our submitted 0/1s and Yahoo's Nov 16 open/close (the
official TWSE quotes were not out yet; the score may differ slightly).

## Nov 16

The worst open->close day for our 50 stocks since at least 2020: **-4.58%** equal-weighted (the
previous worst, 2020-03-12, was -4.04%); 47 of 50 fell; TAIEX -6.0% close to close.

| File | ones | score (bps) | = count tilt | + stock picking |
|---|---|---|---|---|
| model (lgbm_res_bag_cap_up) | 31 | **-52** | -110 | **+58** |
| teammate | 6 | +415 | +348 | +67 |
| all 0s | 0 | +458 | +458 | 0 |
| same scores, rule `balanced` (top 25 = 1) | 25 | +61 | 0 | +61 |

Count tilt = (2 x share of 1s - 1) x the day's average return; stock picking = the rest.

**Correction (after `../count_beta/`).** The day's average return moves with beta, so this
"stock picking" leg hid a short-beta position that paid on a crash. Measured against a zero-beta
stock (r = a + f x beta + e; a = -0.99%, f = -4.00%), the model file's -52 = count -24 + beta +2 +
ranking beyond beta **-30**; `balanced`'s +61 = beta +89 + ranking -28. So the loss was about half
the count of 1s and half a wrong ranking, and `balanced` won by a short-beta bet, not by better
picking. A rule neutral in both would have scored -19. Points 1 and 2 below overstate the count's
share.

1. **Stock picking worked; the count lost.** Low-beta banks and telecoms (our 1s) fell 2-3%, the AI
   names (mostly 0s) 6-9%. The loss came from holding 31 ones against 19 zeros on a day when
   everything fell.
2. **Why the beta-neutral rule did not hedge.** It balances beta, not the count of 1s and 0s. Low-beta
   stocks are more often 1s, so it takes more of them to match the beta of the 0s: our files average
   59% ones. That is neutral only if returns are proportional to beta. On Nov 16 they were
   r = -1.20% - 3.85% x beta: a beta-0 stock still fell 1.2%, so every extra 1 cost money.
3. **Beyond beta the ranking was wrong.** The model score's rank IC with returns was +0.17, but
   -0.27 with beta-residual returns (the top picks 3653, 2059, 1303 and 2383 are high-beta and fell
   8-10%). The intraday-vs-overnight tendencies, our strongest family, were the most wrong that day
   (intra_mean_5..500: -0.28 to -0.37). 10-day momentum and foreign / dealer net buying helped.

## What sets the score in general (walk-forward 2022-01..2026-10, 1,168 days)

- **The score is what an IC of 0.10 delivers.** For a sign bet, the expected score is about
  IC x cross-sectional sd x sqrt(2/pi) = 0.097 x 1.68% x 0.80 = **13.3 bps/day**. The actual
  stock-picking part is 14.0 (total 13.2 after a -0.8 count tilt). Doubling the score needs about
  double the IC. More inputs of the same kind will not get there.
- **Many inputs, few independent bets.** The 49 cross-sectional inputs behave like **~7.7
  independent signals** (participation ratio of their daily-IC correlation matrix). The daily ICs of
  the intraday-tendency, volatility and beta families correlate 0.76-0.87: the intraday tendency is
  largely a low-volatility / low-beta signal. If the inputs were independent, the combined IC would
  be 0.30; the model reaches 0.105, against 0.088 for the best single input (intra_minus_gap_250).
- **The model is a defensive stock picker plus a long count tilt, and the two offset.** The model's
  score correlates negatively with beta (-0.37 on Nov 16). So its ranking earns most on down days
  and little on up days, while the count tilt does the opposite. Variance of the daily score: tilt
  28%, picking 125%, covariance -53%.

| day's market move | days | share of 1s | score | tilt | picking | daily IC |
|---|---|---|---|---|---|---|
| <= -2% | 18 | 0.52 | +36.9 | -4.9 | +41.8 | 0.151 |
| -2 to -1% | 90 | 0.58 | +21.0 | -19.4 | +40.4 | 0.204 |
| -1 to -0.3% | 272 | 0.60 | +11.4 | -11.3 | +22.7 | 0.162 |
| flat | 416 | 0.60 | +11.4 | +0.1 | +11.3 | 0.097 |
| +0.3 to +1% | 301 | 0.59 | +13.7 | +10.5 | +3.2 | 0.045 |
| +1 to +2% | 65 | 0.55 | +11.8 | +14.6 | -2.9 | 0.041 |
| >= +2% | 6 | 0.46 | +21.6 | -31.9 | +53.5 | 0.171 |

- **Crash days are normally good for us**: +36.9 bps on the 18 days at or below -2%. Nov 16 broke
  both legs at once: it was almost twice the size of the average crash day in the backtest, and the
  beta-residual ranking failed. Days with |market| >= 2% are 2% of days and 4% of the absolute score.
  The worst 10 days sum to -826 bps against a total of +15,402.
- **The rules trade off different risks.** `balanced` (25 ones) is count-neutral but net short beta
  (-0.11): 12.8 bps/day. `beta_neutral_cap` is beta-neutral but long on count: 13.2. Neither
  dominates. A rule neutral in both was tested in `../count_beta/` and failed: -3.5 bps/day
  (NW t -5.1). Open->close, a zero-beta stock rises +10.3 bps/day and each unit of beta costs -15.3,
  and the existing rules earn that premium (through the count, or by being short beta).

Literature behind these points: `reports/Intraday factor and ML literature.md`.
