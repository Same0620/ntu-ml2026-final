"""Post hoc: why did the exploration mislead?  Same ideas and base, compared across setups on the days they share."""
import pandas as pd
from common import CACHE, daily, nw_t
g = lambda f: daily(pd.read_pickle(CACHE / f"preds/{f}.pkl"))
w = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob("lgbm_bag_20??-??_20??-??.pkl"))]).reset_index(drop=True)
full = daily(w).loc["2022":"2024"]; base = g("explore/base")
x = full - base; print(f"2022-2024: full base (monthly, 5 seeds) {full.mean():.2f} vs exploration base (quarterly, 2 seeds) {base.mean():.2f}: {x.mean():+.2f} (t {nw_t(x):.2f})")
for n in ("peers_us_state", "peers", "on_state", "us_spill", "peers_random"):
    d = g(f"explore/{n}"); a, b = d - base, d - full
    print(f"{n:15s} vs exploration base {a.mean():+.2f} (t {nw_t(a):.2f}) | vs the full base {b.mean():+.2f} (t {nw_t(b):.2f})")
