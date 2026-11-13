# course/ — files from the course (never edit)

| File | What |
|---|---|
| `final.pdf` | Project spec (NTU ML Fall 2026, final project) |
| `fin_pred_data.zip` | Training data as released; unzipped into `data/original/` |
| `sample_submission.csv` | Phase 1 template: 50 stock ids × 84 dates (2026-06-01 … 09-30). UTF-8 BOM, CRLF |

## Key rules (from final.pdf)
- **Task:** for stock i on day t predict ŷ ∈ {0, 1}; 1 = "up". Contribution (2ŷ − 1)·r with
  r = (adj close − adj open) / adj open. Score = mean over the file's cells.
- **Phase 1** (120 pts): one file, 84 dates. Best upload counts. Full credit above a TA baseline.
  Deadline 2026-12-24 23:59.
- **Phase 2** (360 pts): one file per session (columns `id`, `<date>`), due 09:00 Taiwan time that
  day; the latest valid upload counts. Practice sessions before Nov 15; **graded** Nov 16–20,
  Nov 23–27, Nov 30–Dec 4, Dec 7–11, Dec 14–18, Dec 21–24 (29 sessions). Missed graded day = all 0s.
  Ranked by total score.
- **Report** (1440 pts, the main part): ≤ 7 A4 pages; ≥ 4 machine-learning approaches compared
  (accuracy, stability across stages, efficiency, scalability, interpretability); pick one with pros
  and cons; reproducibility first; workload split. Due 2026-12-30 13:00 on Gradescope.
- Any public, reproducible data may be added. Keep source code until 2027-01-31.

## Clarifications from the course
- TA (2026-11-04): in the daily-updated `global_data.csv`, the US columns (^VIX, ^IXIC, ^GSPC) on
  a row dated 11/4 are the US close of 11/3; Taiwan/Korea columns are the 11/4 local close.
  The zip follows the same rule; see data/README.md for what happens after Taiwan holidays.
- The course runs a "Live Training Data" service (`https://140.112.31.182:8444/`, self-signed
  certificate) that needs the access key from the course website. Not wired into the code yet; the
  key belongs in a local file, never in the repo.
- Data sources other students mentioned: TWSE OpenAPI, FinMind, TAIFEX daily files, TWSE MIS,
  GDELT (news tone by company).
