"""A teammate's daily refitted ridge with recent days weighted more, rebuilt on our inputs (PLAN.md, amendment 6).
    REPORT_PANEL=_final python recency.py run     -> cache/mix/recency.pkl (every day from 2023-01-01 on)
    REPORT_PANEL=_final python recency.py run drop4   -> the same trained without black-swan days (amendment 7)
    REPORT_PANEL=_final python recency.py table [explore|all]"""
import sys

import numpy as np
import pandas as pd

from common import CACHE, HERE, KEEP, STAGE2, daily, nw_t, panel
from src.core.features import GLOBAL_FEATS

RECENT = ["r_intra", "r_gap", "r_cc", "range", "upper_shadow", "lower_shadow", "close_pos", "mkt_intra_1", "mkt_cc_1", "mkt_breadth_1"]


def run(lam=1.0, rho=.1, scale=90, drop=False):
    """drop=True: black-swan days (k = 4) get weight 0 in every fit (amendment 7); they are still predicted."""
    df, feats, sids, dayf = panel()
    df = df[df["sid"].isin(sids) & df["r"].notna()].sort_values(["date", "sid"]).reset_index(drop=True)
    use = [c for c in feats if not c.startswith("xs_")]
    X = df[use].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.groupby(df["date"]).transform("median")).fillna(0).to_numpy(float)
    first = (df["date"] < "2022-01-01").to_numpy()                       # fixed clipping limits from 2020-21 only
    mu0, sd0 = X[first].mean(0), X[first].std(0) + 1e-12
    X = np.clip((X - mu0) / sd0, -10, 10)
    y = 100 * df["r"].to_numpy()
    pen = lam * np.array([rho if c in RECENT or c.startswith("intra_mean") else 1.0 for c in use])
    print(len(use), "inputs, light penalty on", [c for c, p in zip(use, pen) if p < lam])
    days, at = np.unique(df["date"].to_numpy(), return_inverse=True)
    A = np.column_stack([np.ones(len(X)), X, y])
    M = np.stack([A[at == i].T @ A[at == i] for i in range(len(days))])   # moments of every day; a fit is a weighted sum of them
    if drop:
        from common import swan_days
        M[np.isin(days, swan_days(dayf["m"], 4).to_numpy())] = 0          # a fit is a weighted sum of daily moments: zero moments = day left out
    t = days.astype("datetime64[D]").astype(int)
    out = np.full(len(X), np.nan)
    b0 = pd.Series(np.nan, pd.DatetimeIndex(days))
    for i in np.flatnonzero(days >= np.datetime64("2022-01-01")):
        w = (1 + (t[i] - t[:i]) / scale) ** -2.0
        S = np.tensordot(w, M[:i], 1)
        S /= S[0, 0]
        m, C = S[0, 1:], S[1:, 1:] - np.outer(S[0, 1:], S[0, 1:])
        sd = np.sqrt(np.diag(C))[:-1] + 1e-12
        b = np.linalg.solve(C[:-1, :-1] / np.outer(sd, sd) + np.diag(pen), C[:-1, -1] / sd)
        z = (X[at == i] - m[:-1]) / sd
        out[at == i] = m[-1] + z @ b
        b0.iloc[i] = m[-1]
    p = df[KEEP].assign(s=out)
    tag = "_drop4" if drop else ""
    p[p["s"].notna()].to_pickle(CACHE / f"mix/recency{tag}.pkl")
    b0.dropna().rename("level").to_pickle(CACHE / f"mix/recency_level{tag}.pkl")


def table(end):
    from mix import line, load
    from decision import top_share
    rec = pd.read_pickle(CACHE / "mix/recency.pkl")
    c = load("lgbm_bag") if end <= "2024-12-31" else pd.concat([pd.read_pickle(f) for f in sorted((CACHE / "preds/wf").glob("lgbm_bag_20??-??_20??-??.pkl"))])
    st = pd.read_pickle(CACHE / "preds/static/lgbm_bag.pkl")
    if end > "2024-12-31":
        c = pd.concat([c, st[st["month"] == "stage2"]])
    c = c[c["date"] >= "2023-01-01"].sort_values(["date", "sid"]).reset_index(drop=True)
    rec = rec[rec["date"].isin(c["date"])]
    up = rec.assign(u=rec["s"] > 0).groupby("date")["u"].mean()
    sc = lambda p, y: (1e4 * (2 * np.asarray(y) - 1) * p["r"]).groupby(p["date"]).mean()   # noqa: E731
    D = pd.DataFrame({"C, default rule": daily(c), "recency": sc(rec, rec["s"] > 0), "cut_recency": sc(c, top_share(c, up)), "cut_recency_cap": sc(c, top_share(c, up.clip(.36, .68))),
                      "all 0s": -1e4 * c.groupby("date")["r"].mean(), "recency ranks, default rule": daily(rec.reset_index(drop=True))})
    m = 1e4 * c.groupby("date")["r"].mean()
    ones = {"recency": up, "cut_recency": up, "cut_recency_cap": up.clip(.36, .68)}
    wins = {"2023-24": ("2023-01-01", "2024-12-31")}
    if end > "2024-12-31":
        wins |= {"2025-Oct 26": ("2025-01-01", "2026-10-31"), "2023-Oct 26": ("2023-01-01", "2026-10-31"), "2023-Aug 26": ("2023-01-01", "2026-08-31"), "contest": STAGE2}
    rows = []
    for k, (a, b) in wins.items():
        for n in D:
            x = D[n].loc[a:b]
            mk = ((2 * ones[n] - 1) * m).loc[a:b].mean() if n in ones else np.nan
            rows.append(dict(window=k, rule=n, days=len(x), total=x.sum() / 1e4, market=mk, picking=x.mean() - mk, ones=50 * ones[n].loc[a:b].mean() if n in ones else np.nan, **{q: v for q, v in line(x, D["C, default rule"].loc[a:b]).items()}))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / f"tables/recency{'' if end <= '2024-12-31' else '_all'}.csv", index=False)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(drop=sys.argv[2:] == ["drop4"])
    else:
        table("2024-12-31" if sys.argv[2:] != ["all"] else "2026-12-31")
