"""Does the weighted-classifier target help whatever the learner?  One pooled test (PLAN.md, amendment 4).   python pooled.py [confirm]"""
import sys

import pandas as pd

from common import CACHE, daily, nw_t

E, W, F = CACHE / "preds/explore", CACHE / "preds/wf", CACHE / "preds/confirm"
cat = lambda fs: pd.concat([pd.read_pickle(f) for f in sorted(fs)]).sort_values(["date", "sid"]).reset_index(drop=True)
if sys.argv[1:] == ["confirm"]:
    get = lambda new, old: (cat(F.glob(f"{new}_20*.pkl")), cat(W.glob(f"{old}_20??-??_20??-??.pkl")))
    same = lambda new, old: (cat(F.glob(f"{new}_20*.pkl")), cat(F.glob(f"{old}_20*.pkl")))
    P = {"linear": get("logit", "ridge_res"), "LightGBM": get("clfw", "lgbm_bag"), "MLP": same("mlp_clfw", "mlp")}
    lo, hi = "2025-01-01", "2026-10-31"
else:
    rd = lambda n: pd.read_pickle(E / f"{n}.pkl")
    P = {"linear": (rd("logit"), rd("ridge_q")), "LightGBM": (rd("clfw"), rd("base")), "MLP": (rd("mlp_clfw"), rd("mlp"))}
    lo, hi = "2022-01-01", "2024-12-31"
D = {k: (daily(a) - daily(b)).loc[lo:hi].dropna() for k, (a, b) in P.items()}
if "confirm" not in sys.argv:                        # LightGBM against the average of five seed pairs, not against our unlucky pair
    ref = sum(daily(rd(n)) for n in ("base", "base_23", "base_45", "base_67", "base_89")) / 5
    D["LightGBM"] = daily(P["LightGBM"][0]) - ref
D["pooled"] = sum(D.values()) / len(D)
for k, x in D.items():
    print(f"{k:9s} {len(x)} days {x.mean():+.2f} (t {nw_t(x):.2f})", x.groupby(x.index.year).mean().round(2).to_dict())
