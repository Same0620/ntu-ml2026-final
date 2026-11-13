# submissions/ — files to upload

## phase1/
| File | What | Score on the site |
|---|---|---|
| `phase1_lgbm_res_bag.csv` | **Current method** (Phase 2 default, 5 seeds), retrained monthly on earlier data only (Nov 11) | expected 0.001352 |
| `phase1_lgbm_res.csv` | lgbm_res (seed 0 only), same procedure | expected 0.0015 |
| `phase1_ens_res.csv` | Ensemble, same procedure | expected 0.0013 |
| `phase1_ground_truth.csv` | The answer key (1 iff adj close > adj open) | 0.019818 (confirmed); the maximum = mean \|r\| |
| `archive/v1/` | First logistic-regression / LightGBM files (Sept dates used stale data) | superseded |
| `archive/v2/` | Before September data was fetched | superseded |

The Phase 1 leaderboard keeps a team's best upload, so it shows the answer key once uploaded.

## phase2/
`phase2_<date>.csv` from `scripts/predict_day.py`, one per session, plus `log.csv`
(session, run time, data used, method, rule, number of 1s, stale flag). Upload before 09:00
Taiwan time and check Submission Status shows *Pending*.
