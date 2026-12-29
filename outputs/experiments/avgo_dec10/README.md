# Broadcom's report and the Dec 10, 2026 file

Question (from the team, Dec 10 at 01:45): Broadcom reports after the US close on Dec 9 (05:05 Taiwan
time on Dec 10). How did our 50 stocks trade open->close in the Taiwan session after its past
reports, leaving out reports the market judged clearly bad? Stocks the report does not concern keep
the model's 0/1.

Run from the repo root: `python outputs/experiments/avgo_dec10/analyze.py` (writes results.txt and
by_report.csv; downloads go to `data/`, not committed). Sources: SEC EDGAR (Broadcom's 8-K item 2.02,
the results release) and Yahoo daily AVGO prices; Taiwan prices from `data/live/market`.

Fixed before looking at the open->close results:
- **Clearly bad report:** AVGO opened at least 3% below its report-day close the next US day. On Dec 10
  the same verdict is known before 09:00 from AVGO's after-hours price, so conditioning on it uses no
  hindsight.
- **Broadcom chain among our 50** (by supply-chain role): 2330 TSMC (makes its chips), 3711 ASE
  (packaging), 2345 Accton (switches on Broadcom silicon), 2383 Elite Material (board laminate).
- **Affected session:** the first Taiwan trading day after the US report date.

## Results (27 reports with Taiwan data, 2020-03..2026-09; 5 clearly bad)

| Taiwan session after a report | n | 4 chain stocks, open->close | up | all 50 stocks | up |
|---|---|---|---|---|---|
| not clearly bad | 22 | +0.31% (t 0.7) | 64% | +0.20% (t 0.9) | 45% |
| same, without 2020-03-13 (COVID rebound) | 21 | +0.08% | 62% | -0.01% | 43% |
| big beat (AVGO opened >= +5%) | 5 | +0.83% | 80% | -0.06% | 40% |
| clearly bad | 5 | -0.73% | 20% | -0.25% | 40% |
| every other day 2020-26 | 1,641 | -0.04% | 50% | -0.04% | 51% |

- **The whole market does not rise from open to close after a good Broadcom report.** The good news is
  in the opening price; the all-50 average is flat and up on fewer than half the sessions. So the data
  does not support an almost-all-1s file.
- **The chain leans the report's way:** up on 64% of sessions after a not-bad report, 20% after a bad one.
  The evidence is weak (22 events, t 0.7), and per stock it is noisier still (2330 up 55%, 3711 59%,
  2345 50%, 2383 50%).
- **Broadcom's verdict barely reaches the Taiwan open:** the correlation of AVGO's next-day gap with a
  stock's opening gap is at most 0.23 (median 0.06; chain 0.12 / -0.02 / 0.12 / 0.10).

## The Dec 10 rule (`overlay.py`)

Start from the model's file (`predict_day.py`, run after ~05:30 so it has the Dec 9 US close). If AVGO's
after-hours price is more than 3% below its Dec 9 close, set the 4 chain stocks to 0; otherwise to 1. All
other stocks keep the model's 0/1. Expected effect on the score: small either way (4 of 50 stocks,
weak evidence). This is a one-day judgment overlay, not a tested change to the method.
