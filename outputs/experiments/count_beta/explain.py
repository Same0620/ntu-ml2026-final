"""After the look (not part of the decision): where does each rule's score come from?

Each day, a cross-sectional OLS r_i = a_t + f_t * beta_i + e_i (beta = beta_mkt_250 clipped to
[0.2, 3], as the rules use) splits a file's score exactly into
    c_t * a_t       count: mean(2y - 1) times the move of a zero-beta stock
  + b_t * f_t       beta: net beta per stock, mean((2y - 1) * beta), times the beta factor's move
  + mean((2y-1) e)  beta-residual stock picking.
Run from the repo root after test.py: python outputs/experiments/count_beta/explain.py -> explain.txt
"""
import sys

sys.path.insert(0, "scripts")
import _setup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from residual_check import nw_t  # noqa: E402
from src.core import paths  # noqa: E402
from src.core.decisions import decide  # noqa: E402

sys.path.insert(0, str(paths.OUTPUTS / "experiments" / "count_beta"))
from test import count_beta_neutral  # noqa: E402

OUT = paths.OUTPUTS / "experiments" / "count_beta"
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def xs_fit(df):
    """daily OLS of r on beta -> DataFrame of a, f by date, and residuals e (row-aligned)"""
    b = df["beta_mkt_250"].fillna(1.0).clip(0.2, 3.0)
    g = df.assign(b=b).groupby("date")
    bm, rm = g.b.transform("mean"), g.r.transform("mean")
    f = ((b - bm) * (df.r - rm)).groupby(df.date).sum() / ((b - bm) ** 2).groupby(df.date).sum()
    a = rm.groupby(df.date).first() - f * bm.groupby(df.date).first()
    e = df.r - df.date.map(a) - df.date.map(f) * b
    return pd.DataFrame({"a": a, "f": f}), e, b


def split(df, y, af, e, b):
    w = pd.Series(2 * np.asarray(y) - 1, index=df.index)
    c = w.groupby(df.date).mean()
    nb = (w * b).groupby(df.date).mean()
    return pd.DataFrame({"count": c * af.a, "beta": nb * af.f, "residual": (w * e).groupby(df.date).mean(),
                         "c": c, "net beta": nb})


def main():
    bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
    bt = bt[bt.month <= "2026-10"].reset_index(drop=True)
    af, e, b = xs_fit(bt)
    say(f"Walk-forward {bt.date.min().date()}..{bt.date.max().date()}, {len(af)} days; daily r = a + f x beta")
    say(f"  zero-beta move a: mean {1e4 * af.a.mean():+.1f} bps/day (NW t {nw_t(af.a.to_numpy()):+.2f})")
    say(f"  beta factor f:    mean {1e4 * af.f.mean():+.1f} bps/day per unit of beta (NW t {nw_t(af.f.to_numpy()):+.2f})")
    say("  (open->close: a zero-beta stock tends to rise and high beta to lag; cf. Hendershott, Livdan and Rosch 2020)")
    rules = {"beta_neutral_cap": decide(bt, bt.s, None, "beta_neutral_cap"),
             "balanced": decide(bt, bt.s, None, "balanced"),
             "count_beta_neutral": count_beta_neutral(bt, bt.s)}
    say("\nScore by source, bps/day (no gate; the gate days are identical in A and B):")
    rows = {}
    for k, y in rules.items():
        P = split(bt, y, af, e, b)
        rows[k] = {"total": 1e4 * P[["count", "beta", "residual"]].sum(1).mean(),
                   "count": 1e4 * P["count"].mean(), "beta": 1e4 * P["beta"].mean(),
                   "residual picking": 1e4 * P["residual"].mean(),
                   "residual NW t": nw_t(P["residual"].to_numpy()),
                   "mean c": P["c"].mean(), "mean net beta": P["net beta"].mean()}
    say(pd.DataFrame(rows).T.round(2).to_string())

    nd = OUT.parent / "nov16" / "data"
    f = pd.read_csv(nd / "features_2026-11-16.csv", dtype={"sid": str}).set_index("sid")
    q = pd.read_csv(nd / "quotes_2026-11-16.csv", dtype={"id": str}).set_index("id")
    d = f.reset_index().assign(date=pd.Timestamp("2026-11-16"))
    d["r"] = (q["y_close"] / q["y_open"] - 1).reindex(f.index).to_numpy()
    af16, e16, b16 = xs_fit(d)
    say(f"\nNov 16 (Yahoo prices): a {af16.a.iloc[0]:+.2%}, f {af16.f.iloc[0]:+.2%} per unit of beta")
    files = {"model file (31 ones)": f["yhat"].to_numpy(), "balanced": decide(d, d.s, None, "balanced"),
             "count_beta_neutral": count_beta_neutral(d, d.s), "all 0s": np.zeros(len(d), dtype=int)}
    for k, y in files.items():
        P = split(d, y, af16, e16, b16).iloc[0]
        say(f"  {k:22s} total {1e4 * (P['count'] + P['beta'] + P['residual']):+5.0f} = count {1e4 * P['count']:+5.0f} "
            f"+ beta {1e4 * P['beta']:+5.0f} + residual picking {1e4 * P['residual']:+4.0f}  "
            f"(c {P['c']:+.2f}, net beta {P['net beta']:+.3f})")
    (OUT / "explain.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
