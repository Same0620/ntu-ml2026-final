# Experiments of the final report

Everything the report (`reports/final_report/`) quotes comes from this folder. `PLAN.md` holds the plan written before the runs, its
seven amendments, and every result, including the failures. The report has five parts: 0 terms, 1 inputs, 2 the eight approaches, 3 analysis, 4 the final model.

Run from this folder with `python -X utf8 <script>`. Predictions and panels go to `cache/` (not in git), tables to `tables/`, figures to `figures/`.
Set the environment variable `REPORT_PANEL=_final` for anything that touches the contest days: it selects the panel built after the last session.

## Our four approaches, A to D (sections 1 to 3)

| Step | Command |
|---|---|
| 1. Data | unzip the course data (see the main README), `python scripts/update_data.py` from the project root |
| 2. Panels | `python build_panels.py`, and once more with `REPORT_PANEL=_final` |
| 3. Backtest | `python run.py wf <names>`; can be split with `--months 2022-01 2023-12` |
| 4. Contest stages | `REPORT_PANEL=_final python run.py static <names>` and `... run.py daily <names>` |
| 5. Tables | `python analyze.py wf`, `REPORT_PANEL=_final python analyze.py stages` |
| 6. Decision rules | `python decision.py`, `REPORT_PANEL=_final python decision.py contest` |
| 7. Inputs, fit time | `REPORT_PANEL=_final python explain.py importance`, `... explain.py scaling` (idle machine), `python ablate.py 0 1 2 3 4 5 6 7`, `python ablate.py table`, `python curve.py ridge\|lgbm\|mlp` |

`<names>` are the configurations of `models.py`: `ridge_res` (A), `fridge` (B), `lgbm_bag` (C), `mlp_mse` (D) and the variants;
`_drop3/4/5` leaves out black-swan days with k = 3, 4, 5, `_placebo0..19` as many random days.

`REPORT_PANEL=_final python figures.py` then draws the figures.

## New ideas (section 3, "What else we tried")

Explore on 2022-2024, confirm once on 2025-01 .. 2026-10.

| Script | Ideas |
|---|---|
| `fetch_old.py`, then `explore.py <idea>` | first search; `explore_table.py`, `hedge.py` (online weighting), `explore.py confirm`, `confirm.py`, `why.py` |
| `gpu.py`, `gpu2.py` | chart CNN, GRU, fusion net, symmetric net, other losses, pretraining |
| `cpu2.py`, `wide_peers.py`, `leaves.py` | LightGBM ideas; `cpu2.py full` / `confirm` for monthly refits with 5 seeds |
| `rff.py`, `rff_confirm.py` | ridge on random features |
| `logit.py`, `pooled.py` | classifier weighted by the size of the move, pooled over three learners |
| `hier.py`, `mlp_pre.py`, `experts.py` | own weights per stock; networks and trees trained on 2009-2019 |
| `tilt.py`, `post.py`, `committee.py` | other cuts, corrections of the output, averages of models |
| `seeds.py`, `seedcheck.py` | control: how lucky was the pair of seeds of the quick baseline |
| `round2.py`, `solo.py`, `full.py`, `second_table.py` | scoreboards (`table_second.tex` is no longer used) |

## Combining models (section 3, "Who ranks, who cuts?")

| Script | What |
|---|---|
| `mix.py grid <ranker>`, `mix.py stack`, `mix.py jobs <name>`, `mix.py full winlose 2022-01 2022-12` | any model ranks and any model cuts; stacking, gate, vote, cascade; pairs of LightGBMs with different jobs. `MIX_END=2026-10-31` or `MIX_END=contest` (with `REPORT_PANEL=_final`) for the later windows |
| `REPORT_PANEL=_final python recency.py run`, `... table all` | a teammate's daily refitted ridge with recent days weighted more, rebuilt on our inputs |
| `mix.py table`, `REPORT_PANEL=_final python mix_table.py` | scoreboards (the LaTeX table it writes, `table_rules.tex`, is no longer used) |

## All eight approaches on the same days (section 3)

E, F, G and H are the teammates' approaches. We score every approach from its 0/1 answers with one piece of code and our returns.

| Approach | Where its answers come from | Put them here |
|---|---|---|
| E: linear committee, three versions | the author's code, kept unchanged in `teammates/E/` (the scripts and `requirements.txt`); it needs the author's data folders next to `src/` | `python -I -X utf8 -W ignore team_e.py <folder with src/ and the data>` writes `cache/team/E_v1.pkl`, `E_v2.pkl`, `E_v3.pkl`; add `drop4` to leave black-swan days out of training |
| F: time-weighted ridge | `https://github.com/Yangray0124/html_fp`: `results/E7.7/grid29/by_day.csv` and `ranking.csv` (the author's replay of the 29 days), `results/E7.7/validation/validation.csv` and `history.csv` (his 180 settings and 872-day history), `report/team_metrics.csv` | `cache/team/F/` |
| F*: our rebuild of F | `REPORT_PANEL=_final python recency.py run` (and `... run drop4`) | `cache/mix/recency.pkl`, `recency_drop4.pkl` |
| G, H: two-layer ensemble, bagged network | `https://github.com/Cjien/ML_FinalProject` (commit 0afc1fe): the stored 0/1 answers in `predictions/` and the author's own totals | `cache/team/two_layer_ensemble.csv`, `neural_network.csv`, `metrics.csv` |

In the code and the CSV files H is called `D2` (its name in the author's repository).

| Step | Command | Writes |
|---|---|---|
| 1. Score everything | `REPORT_PANEL=_final python team.py` | `tables/team_main.csv`, `team_daily.csv`, `team_nup.csv`, `team_corr.csv`, `team_agree.csv`, `team_roles.csv`, `team_stock.csv`, `team_e_wf.csv` |
| 2. Long per-stock test, black swans | `REPORT_PANEL=_final python team.py long` | `tables/team_stock_long.csv`, `team_stock_splits.csv`, `team_swans.csv` |
| 3. Fit times of G and H | `REPORT_PANEL=_final python team_time.py` (idle machine) | `tables/team_time.csv` |
| 4. LaTeX tables | `REPORT_PANEL=_final python team_report.py` | `reports/final_report/table_team.tex`, `table_roles.tex` |
| 5. Figures | `REPORT_PANEL=_final python figures.py team stocks` | `figures/team.pdf`, `figures/stocks.pdf` |

`tables/swans_k4.csv` lists the 23 black-swan days (rule (2) of the report, k = 4). `check_report.py` stops if our totals differ from the
teammates' own (six decimals).

## Checks

`check_panels.py` (the backtest rows did not change with later downloads), `law.py` (picking = sqrt(2/pi) x correlation x dispersion),
`REPORT_PANEL=_final python check_report.py` (recomputes the numbers quoted in the report and looks for each in the LaTeX source).
