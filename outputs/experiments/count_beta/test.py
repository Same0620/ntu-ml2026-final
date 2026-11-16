"""Count- and beta-neutral rule vs the Phase 2 default (pre-registered in README.md).

Run from the repo root:
    python outputs/experiments/count_beta/test.py --check   # return-free check of the beta gap, no scores
    python outputs/experiments/count_beta/test.py           # the one look -> results.txt, daily.csv
"""
import argparse
import sys

sys.path.insert(0, "scripts")
import _setup  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from residual_check import nw_t  # noqa: E402
from src.core import paths  # noqa: E402
from src.core.decisions import decide  # noqa: E402

OUT = paths.OUTPUTS / "experiments" / "count_beta"
N_SESS = 28            # graded sessions left after Nov 16
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def betas(test):
    return test["beta_mkt_250"].fillna(1.0).clip(0.2, 3.0)     # as rule beta_neutral


def cbn_day(s, b):
    """count_beta_neutral for one day: s, b arrays -> 0/1 array (see README)."""
    n = len(s)
    k = int((np.arange(1, n + 1) / n > 0.5).sum())             # as rule balanced
    T = b.sum() / 2
    i, j = np.triu_indices(n, 1)
    db = b[i] - b[j]
    ok = np.abs(db) > 1e-12
    br = np.unique((s[i] - s[j])[ok] / db[ok])
    L = np.concatenate([[0.0], (br[:-1] + br[1:]) / 2, [br[0] - 1.0, br[-1] + 1.0]]) if len(br) else np.array([0.0])
    A = s[None, :] - L[:, None] * b[None, :]
    top = np.argsort(-A, axis=1, kind="stable")[:, :k]
    gap = np.round(np.abs(b[top].sum(1) - T), 12)
    best = np.lexsort((np.abs(L), gap))[0]
    y = np.zeros(n, dtype=int)
    y[top[best]] = 1
    return y


def count_beta_neutral(test, s):
    s = pd.Series(np.asarray(s, dtype=float), index=test.index)
    b = betas(test)
    out = pd.Series(0, index=test.index)
    for _, idx in s.groupby(test["date"]).groups.items():
        out.loc[idx] = cbn_day(s.loc[idx].to_numpy(), b.loc[idx].to_numpy())
    return out.to_numpy()


def net_beta(test, y):
    """(beta of 1s - beta of 0s) / n, per day"""
    return ((2 * np.asarray(y) - 1) * betas(test)).groupby(test["date"]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="return-free check only")
    a = ap.parse_args()

    bt = pd.read_pickle(paths.BACKTESTS / "fresh_us" / "lgbm_res_bag.pkl")
    bt = bt[bt.month <= "2026-10"].reset_index(drop=True)
    Y = {"beta_neutral_cap": decide(bt, bt.s, None, "beta_neutral_cap"),
         "balanced": decide(bt, bt.s, None, "balanced"),
         "count_beta_neutral": count_beta_neutral(bt, bt.s)}

    say(f"Check (no returns): {bt.date.nunique()} days {bt.date.min().date()}..{bt.date.max().date()}")
    say("  net beta per stock = (beta of 1s - beta of 0s) / n; share of 1s")
    for k, y in Y.items():
        nb = net_beta(bt, y)
        sh = pd.Series(y).groupby(bt.date.to_numpy()).mean()
        say(f"  {k:20s} net beta mean {nb.mean():+.3f}, median |.| {nb.abs().median():.4f}, "
            f"95th pct |.| {nb.abs().quantile(0.95):.4f}, max |.| {nb.abs().max():.4f}; "
            f"share of 1s mean {sh.mean():.3f} (min {sh.min():.2f}, max {sh.max():.2f})")
    same = (Y["count_beta_neutral"] == Y["balanced"]).mean()
    say(f"  count_beta_neutral vs balanced: {same:.1%} of stock-days agree; "
        f"vs beta_neutral_cap {(Y['count_beta_neutral'] == Y['beta_neutral_cap']).mean():.1%}")
    med = net_beta(bt, Y["count_beta_neutral"]).abs().median()
    say(f"  bar: median |net beta| <= 0.02 -> {'pass' if med <= 0.02 else 'FAIL (fix the search before the look)'}")
    if a.check or med > 0.02:
        return

    # ---------------- the one look
    from src.core.data import load_info
    from src.core.market import MarketUsRevGated90, daily_market
    from src.core.panels import build_panel
    data = paths.data_dir()
    info = load_info(data)
    df, _ = build_panel("features", data, info["Top100@Y"], fresh_us=True)
    day = daily_market(df, info["Top50@Y"])
    dates = pd.DatetimeIndex(np.sort(bt.date.unique()))
    mh = pd.concat([MarketUsRevGated90().fit(day[day.index < per.start_time]).predict(day.loc[ds.index])
                    for per, ds in pd.Series(dates, index=dates).groupby(dates.to_period("M"))])
    gate = bt.date.map(mh).fillna(0.0).to_numpy() > 0
    arms = {"A default (gated_up_cap)": np.where(gate, 1, Y["beta_neutral_cap"]),
            "B gate + count_beta_neutral": np.where(gate, 1, Y["count_beta_neutral"]),
            "beta_neutral_cap": Y["beta_neutral_cap"], "balanced": Y["balanced"],
            "count_beta_neutral": Y["count_beta_neutral"]}
    ref = decide(bt, bt.s, mh, "gated_up_cap", "r_res")
    assert (ref == arms["A default (gated_up_cap)"]).all(), "arm A must equal the production rule"
    sc = lambda y: ((2 * np.asarray(y) - 1) * bt.r).groupby(bt.date).mean()
    S = pd.DataFrame({k: sc(y) for k, y in arms.items()})
    m = bt.groupby("date").r.mean()
    A_, B_ = S.iloc[:, 0], S.iloc[:, 1]

    def risk(x):
        tot = x.rolling(N_SESS).sum().dropna()
        return (tot < 0).mean(), np.sort(x.to_numpy())[:10].sum(), tot

    say(f"\nThe look: {len(S)} days; gate (all 1s) fired on {int(mh.reindex(S.index).gt(0).sum())} days")
    rows = {}
    for k in S:
        p0, w10, tot = risk(S[k])
        d = S[k] - A_
        rows[k] = {"bps/day": 1e4 * S[k].mean(), "NW t": nw_t(S[k].to_numpy()), "sd": 1e4 * S[k].std(),
                   "worst day": 1e4 * S[k].min(), "worst 10 sum": 1e4 * w10, f"P({N_SESS}-sess<0)": p0,
                   f"{N_SESS}-sess 5th pct": 1e4 * tot.quantile(0.05),
                   "vs A": 1e4 * d.mean(), "vs A NW t": nw_t(d.to_numpy()) if d.abs().sum() else 0.0}
    T = pd.DataFrame(rows).T
    say(T.round(3).to_string())

    d = B_ - A_
    pA, wA, _ = risk(A_)
    pB, wB, _ = risk(B_)
    c1, c2, c3 = 1e4 * d.mean() >= -0.5, pB < pA, wB > wA
    say(f"\nBar (all three needed):")
    say(f"  1. mean(B - A) = {1e4 * d.mean():+.2f} bps/day (NW t {nw_t(d.to_numpy()):+.2f}) >= -0.5: {'pass' if c1 else 'fail'}")
    say(f"  2. P({N_SESS}-session total < 0): B {pB:.2%} vs A {pA:.2%}: {'pass' if c2 else 'fail'}")
    say(f"  3. worst-10-day sum: B {1e4 * wB:+.0f} vs A {1e4 * wA:+.0f} bps: {'pass' if c3 else 'fail'}")
    say(f"  -> {'ADOPT B' if c1 and c2 and c3 else 'keep the default (A)'}")

    say("\nBy year, bps/day:")
    say(S.groupby(S.index.year).mean().mul(1e4).round(2).to_string())
    edges = [-np.inf, -0.02, -0.01, -0.003, 0.003, 0.01, 0.02, np.inf]
    labels = ["<= -2%", "-2..-1%", "-1..-0.3%", "flat", "+0.3..1%", "+1..2%", ">= +2%"]
    bk = pd.cut(m, edges, labels=labels)
    say("\nBy the day's market move (equal-weight open->close), bps/day:")
    G = S.groupby(bk, observed=False).mean().mul(1e4)
    G.insert(0, "days", bk.value_counts().reindex(labels))
    say(G.round(1).to_string())
    say("\nWorst 10 days of A, both arms (bps):")
    w = A_.nsmallest(10).index
    say(pd.DataFrame({"market %": 100 * m.loc[w], "A": 1e4 * A_.loc[w], "B": 1e4 * B_.loc[w]}).round(1).to_string())

    # Nov 16, reported separately (not in the decision); Yahoo open/close, gate did not fire
    nd = OUT.parent / "nov16" / "data"
    f = pd.read_csv(nd / "features_2026-11-16.csv", dtype={"sid": str}).set_index("sid")
    q = pd.read_csv(nd / "quotes_2026-11-16.csv", dtype={"id": str}).set_index("id")
    r = (q["y_close"] / q["y_open"] - 1).reindex(f.index)
    f["date"] = pd.Timestamp("2026-11-16")
    ft = f.reset_index()
    y16 = {"A as submitted": f["yhat"].to_numpy(), "balanced": decide(ft, ft.s, None, "balanced"),
           "count_beta_neutral": count_beta_neutral(ft, ft.s)}
    say("\nNov 16 (not in the decision; Yahoo prices):")
    for k, y in y16.items():
        tot = float(((2 * y - 1) * r.to_numpy()).mean())
        say(f"  {k:20s} ones {int(y.sum()):2d}, net beta {net_beta(ft, y).iloc[0]:+.3f}, score {1e4 * tot:+.0f} bps")

    S.to_csv(OUT / "daily.csv")
    (OUT / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
