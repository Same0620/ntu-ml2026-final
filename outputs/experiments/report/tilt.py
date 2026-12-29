"""Decision rule `tilt` (PLAN.md, amendment 4): the cut depends on each stock's beta.   python tilt.py [confirm]"""
import sys

import numpy as np
import pandas as pd

from common import CACHE, daily, nw_t


def tilt(p, centre):
    out = np.zeros(len(p), int)
    beta = p["beta_mkt_250"].fillna(1.0).clip(.2, 3.0).to_numpy()
    s = p["s"].to_numpy()
    for i in p.groupby("date").indices.values():
        b, x = beta[i], s[i] - (s[i].mean() if centre else 0)
        o = np.argsort(-x / b)                              # x > lambda b  <=>  x / b > lambda  (b > 0)
        k = int((np.cumsum(b[o]) <= b.sum() / 2).sum())
        out[i[o[:min(max(k, 18), 34)]]] = 1
    return out


def score(p, x):
    return 1e4 * ((2 * x - 1) * p["r"]).groupby(p["date"]).mean()


if __name__ == "__main__":
    lo, hi = ("2025-01-01", "2026-10-31") if sys.argv[1:] == ["confirm"] else ("2022-01-01", "2024-12-31")
    for n in ("lgbm_bag", "ridge_res", "mlp_mse", "attn_soft"):
        p = pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob(f"{n}_20??-??_20??-??.pkl"))])
        p = p[p["date"].between(lo, hi)].reset_index(drop=True)
        d = daily(p)
        for c in (False, True):
            x = tilt(p, c)
            t = score(p, x) - d
            print(f"{n:10s} {'tilt_half' if c else 'tilt0    '} {d.mean() + t.mean():6.2f} vs default {d.mean():6.2f}: {t.mean():+.2f} (t {nw_t(t):.2f})",
                  t.groupby(t.index.year).mean().round(1).to_dict(), f"ones {x.sum() / p.date.nunique():.1f}, sd {score(p, x).std():.1f} vs {d.std():.1f}")
