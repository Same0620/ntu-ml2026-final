# hand — the hand-written factor library

62 formulas over level-0 fields (`miner.py`): the original hand-coded features rewritten as
formulas (previous-day bar, momentum, long-run intraday/overnight means, volatility, liquidity,
institutional flows, indicators, betas), cross-market ideas (expected reaction to last night's
Nasdaq / SOX / NVIDIA / Apple move, own-ADR moves), industry-relative versions (TWSE/TPEx
industry codes), and curated market-wide series (US moves, VIX, TAIEX, KOSPI, futures positioning).

Run: `python scripts/mine.py hand --vintage live` (and `--vintage report`).

Result (both vintages): 4–5 stock factors and 4–5 market-wide factors admitted, on top of the
built-in fixed effect. Every decision and its reason: `data/factors/<vintage>/mining_log.csv`;
summary in data/factors/README.md.
