"""How well do a method's scores line up with what actually happened, and how does that turn into points?

For each day: correlation between the scores s and the realized returns r over the 50 stocks
(rank = Spearman, linear = Pearson; "vs r-m" removes the day's market average first), the
cross-sectional spread of returns (sd_cs), and the day's score under the method's 0/1 rule.

Link to the score (stock-picking part, market move cancelled): with the 1s/0s split near the
middle and roughly normal returns, E[score] ~= IC * sd_cs * sqrt(2/pi) ~= 0.8 * IC * sd_cs.
So a day's points = how right the ranking is x how far apart the stocks moved that day.

Usage:
    python scripts/ic_report.py                         # lgbm_res_bag and the other cached methods
    python scripts/ic_report.py lgbm_res_bag ridge_res
Inputs: outputs/backtests/fresh_us/<method>.pkl (walk-forward, 2022-01..), outputs/phase2_replay/predictions.csv.
Outputs: outputs/ic/daily.csv, outputs/ic/summary.csv.
"""
import _setup  # noqa: F401

import argparse

import numpy as np
import pandas as pd

from src.core import paths, registry
from src.core.decisions import decide

DEFAULT = ["lgbm_res_bag", "lgbm_res", "xgb_res_bag", "cat_res_bag", "mlp_res", "ridge_res"]


def per_day(p):
    """One row per date: ICs, return spread, score of the rule, top-10 minus bottom-10 return."""
    rows = []
    for d, g in p.groupby("date"):
        s, r = g["s"].to_numpy(), g["r"].to_numpy()
        rm = r - r.mean()
        rs, rr = pd.Series(s).rank().to_numpy(), pd.Series(r).rank().to_numpy()
        o = np.argsort(-s)
        rows.append(dict(
            date=d,
            ic_rank=np.corrcoef(rs, rr)[0, 1],
            ic_lin=np.corrcoef(s, r)[0, 1],
            ic_lin_rm=np.corrcoef(s, rm)[0, 1],
            sd_cs=rm.std(),
            score=float(np.mean((2 * g["yhat"].to_numpy() - 1) * r)),
            stock_part=float(np.mean((2 * g["yhat"].to_numpy() - 1) * rm)),
            top10_minus_bot10=r[o[:10]].mean() - r[o[-10:]].mean(),
            best=np.abs(r).mean(),
        ))
    return pd.DataFrame(rows).set_index("date")


def summary(d):
    n = len(d)
    t = lambda x: x.mean() / x.std() * np.sqrt(len(x))
    hi = d["sd_cs"] >= d["sd_cs"].median()
    pred = np.sqrt(2 / np.pi) * d["ic_lin_rm"] * d["sd_cs"]
    return pd.Series(dict(
        days=n,
        ic_rank=d["ic_rank"].mean(), ic_rank_t=t(d["ic_rank"]), ic_rank_sd=d["ic_rank"].std(),
        days_ic_pos=(d["ic_rank"] > 0).mean(),
        ic_lin=d["ic_lin"].mean(), ic_lin_rm=d["ic_lin_rm"].mean(),
        ic_rank_hi_spread=d.loc[hi, "ic_rank"].mean(), ic_rank_lo_spread=d.loc[~hi, "ic_rank"].mean(),
        score_bps=d["score"].mean() * 1e4, stock_part_bps=d["stock_part"].mean() * 1e4,
        pred_from_ic_bps=pred.mean() * 1e4,
        corr_score_vs_pred=np.corrcoef(d["stock_part"], pred)[0, 1],
        corr_score_vs_ic=np.corrcoef(d["stock_part"], d["ic_rank"])[0, 1],
        top10_minus_bot10_bps=d["top10_minus_bot10"].mean() * 1e4,
        best_bps=d["best"].mean() * 1e4,
    ))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("methods", nargs="*", default=DEFAULT)
    args = ap.parse_args()
    out = paths.ROOT / "outputs" / "ic"
    out.mkdir(parents=True, exist_ok=True)

    daily, rows = [], {}
    for n in args.methods:
        f = paths.BACKTESTS / "fresh_us" / f"{n}.pkl"
        if not f.exists():
            print(f"skip {n}: no {f.relative_to(paths.ROOT)}")
            continue
        p = pd.read_pickle(f)
        m = registry.get(n)
        p["yhat"] = decide(p, p["s"], None, m.rule if not m.rule.startswith("gated") else "beta_neutral", m.target)
        d = per_day(p)
        daily.append(d.assign(method=n, period="2022-01..2026-10"))
        rows[(n, "2022-2026 all")] = summary(d)
        for y, g in d.groupby(d.index.year):
            rows[(n, str(y))] = summary(g)

    rp = paths.ROOT / "outputs" / "phase2_replay" / "predictions.csv"
    if rp.exists():
        r = pd.read_csv(rp, dtype={"sid": str}, parse_dates=["date"])
        for n in [x for x in args.methods if x in set(r["method"])]:
            g = r[(r["method"] == n) & (r["date"] >= "2026-10-12")]
            d = per_day(g)
            daily.append(d.assign(method=n, period="practice 10/12-11/11"))
            rows[(n, "practice 10/12-11/11")] = summary(d)

    res = pd.DataFrame(rows).T
    res.index.names = ["method", "period"]
    pd.concat(daily).to_csv(out / "daily.csv")
    res.to_csv(out / "summary.csv")
    pd.set_option("display.width", 250)
    show = ["days", "ic_rank", "ic_rank_t", "ic_rank_sd", "days_ic_pos", "ic_lin_rm",
            "ic_rank_hi_spread", "ic_rank_lo_spread", "stock_part_bps", "pred_from_ic_bps",
            "corr_score_vs_pred", "corr_score_vs_ic", "top10_minus_bot10_bps", "best_bps"]
    print(res[show].astype(float).round(3).to_string())
    print(f"\nsaved {(out / 'summary.csv').relative_to(paths.ROOT)} and daily.csv")


if __name__ == "__main__":
    main()
