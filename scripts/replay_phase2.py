"""Phase 2 replay: how methods would have scored on past sessions.

For every trading day in the range, a fresh copy of each method is trained on all rows
before that day and predicts the 50 scored stocks, i.e. exactly what
scripts/predict_day.py does each morning (daily retraining, latest US session as input).
The 0/1 predictions are then scored against what happened:
    score = mean over the 50 stocks of (2*yhat - 1) * r,  r = adj close / adj open - 1

Usage:
    python scripts/replay_phase2.py                                  # lgbm_res_bag, Oct 1 -> last day with data
    python scripts/replay_phase2.py lgbm_res_bag ridge_res ens_res --start 2026-11-02
    python scripts/replay_phase2.py --end 2026-11-10

Writes outputs/phase2_replay/scores.csv (one row per day: each method's score, plus the
best possible score, all 1s and all 0s) and predictions.csv (one row per day, method, stock).
Both are merged with what is already there: the methods and days of this run are replaced,
other methods' columns are kept. Each run refits every day (nothing is cached).
"""
import _setup  # noqa: F401

import argparse
import time

import numpy as np
import pandas as pd

from src.core import paths, registry
from src.core.data import has_us_daily, load_info
from src.core.decisions import decide
from src.core.market import MARKET_MODELS, daily_market
from src.core.panels import build_panel
from src.methods.ensemble.method import EnsembleMethod, combine

OUT = paths.OUTPUTS / "phase2_replay"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("methods", nargs="*", default=["lgbm_res_bag"], choices=registry.names(),
                    metavar="method", help="default: lgbm_res_bag (the Phase 2 default)")
    ap.add_argument("--start", default="2026-10-01", help="first session (YYYY-MM-DD)")
    ap.add_argument("--end", default=None, help="last session (default: last day with data)")
    ap.add_argument("--no-fresh-us", action="store_true", help="build the panel without us_daily.csv inputs")
    args = ap.parse_args()
    t0 = time.time()

    data = paths.data_dir()
    info = load_info(data)
    sids, universe = info["Top50@Y"], info["Top100@Y"]
    fresh = not args.no_fresh_us and has_us_daily(data)

    panels = {}

    def panel(m):
        key = (m.inputs, m.vintage if m.inputs == "factors" else None)
        if key not in panels:
            panels[key] = build_panel(m.inputs, data, universe, fresh_us=fresh, vintage=m.vintage)
        return panels[key]

    panels[("features", None)] = build_panel("features", data, universe, fresh_us=fresh)
    fdf = panels[("features", None)][0]
    day = daily_market(fdf, sids)
    known = fdf[fdf["sid"].isin(sids)].dropna(subset=["r"])
    end = pd.Timestamp(args.end) if args.end else known["date"].max()
    dates = sorted(d for d in known["date"].unique() if pd.Timestamp(args.start) <= d <= end)
    print(f"data {data.relative_to(paths.ROOT)} (fresh US {fresh}); {len(dates)} sessions "
          f"{dates[0].date()} .. {dates[-1].date()}; methods {', '.join(args.methods)}", flush=True)

    cache = {}   # (method, date) -> scores for that day's 50 test rows (ensemble members are fitted once)

    def test_rows(m, d):
        df, _ = panel(m)
        return df[(df["date"] == d) & df["sid"].isin(sids)]

    def scores(name, d):
        if (name, d) not in cache:
            m = registry.get(name)
            test = test_rows(m, d)
            if isinstance(m, EnsembleMethod):
                s = combine(test, [scores(x, d) for x in m.members])
            else:
                df, feats = panel(m)
                s = m.fit(df[df["date"] < d], feats).predict(test, feats)
            cache[(name, d)] = np.asarray(s, dtype=float)
        return cache[(name, d)]

    OUT.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []

    def save(final=False):
        """Merge into the files on disk: rerun methods/dates are replaced, the rest is kept."""
        new = pd.DataFrame(rows).assign(date=lambda x: x["date"].astype(str)).set_index("date")
        f = OUT / "scores.csv"
        if f.exists():
            new = new.combine_first(pd.read_csv(f, dtype={"date": str}).set_index("date"))
        lead = ["n", "best", "all_1", "all_0"]
        new[lead + [c for c in new.columns if c not in lead]].sort_index().to_csv(f)
        if final and preds:
            p = pd.concat(preds, ignore_index=True).assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d"))
            p = p[["date", "method", "sid", "r", "s", "yhat"]]
            f = OUT / "predictions.csv"
            if f.exists():
                old = pd.read_csv(f, dtype={"date": str, "sid": str})
                old = old[~(old["method"].isin(args.methods) & old["date"].isin(set(p["date"])))]
                p = pd.concat([old, p], ignore_index=True).sort_values(["date", "method", "sid"])
            p.to_csv(f, index=False)
    for d in dates:
        t1 = time.time()
        r = known.loc[known["date"] == d, "r"]
        row = dict(date=d.date(), n=len(r), best=np.abs(r).mean(), all_1=r.mean(), all_0=-r.mean())
        for name in args.methods:
            m = registry.get(name)
            test = test_rows(m, d).copy()
            if len(test) != len(sids):
                print(f"  WARNING {d.date()} {name}: {len(test)} of {len(sids)} stocks have a row")
            test["s"] = scores(name, d)
            m_hat = MARKET_MODELS[m.market]().fit(day[day.index < d]).predict(day[day.index == d])
            test["yhat"] = decide(test, test["s"], m_hat, m.rule, m.target)
            c = (2 * test["yhat"] - 1) * test["r"]
            row[name] = c.mean()
            row[f"{name}_n_up"] = int(test["yhat"].sum())
            preds.append(test[["date", "sid", "r", "s", "yhat"]].assign(method=name))
        rows.append(row)
        print(f"  {d.date()}  best {1e4 * row['best']:6.1f}  "
              + "  ".join(f"{n} {1e4 * row[n]:+6.1f}" for n in args.methods)
              + f"  bps  ({time.time() - t1:.0f}s)", flush=True)
        save()
    save(final=True)

    res = pd.DataFrame(rows).set_index("date")
    cols = ["best", "all_1", "all_0"] + list(args.methods)
    print("\nScore per session (raw units, as on the leaderboard):")
    print(res[cols].to_string(float_format=lambda x: f"{x:+.6f}"))
    print("\nSummary (bps = 0.01%):")
    summ = pd.DataFrame({
        "mean_bps": 1e4 * res[cols].mean(),
        "total": res[cols].sum(),
        "days_pos": (res[cols] > 0).mean(),
        "share_of_best": res[cols].sum() / res["best"].sum(),
    })
    print(summ.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nsaved {OUT.relative_to(paths.ROOT)}/scores.csv and predictions.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
