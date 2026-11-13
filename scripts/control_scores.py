"""Out-of-sample scores of a method for all 100 stocks, saved as a factor pool's "control".

When data/factors/<pool>/control.pkl exists, the admission gate and the miners measure each
candidate's information BEYOND these scores (as well as beyond the fixed effect F0099), so the
pool collects what the method misses instead of what it already knows.

How the scores are made (none is an in-sample fit):
- mining years (the pool's train period; our data starts in 2020, so there is no earlier
  history to train on): cross-fitted. Each quarter (--folds quarter, the default) or year is
  scored by a copy trained on the rest of the mining period, leaving out 21 trading days on
  each side of the scored fold. Nothing after the mining period is used, the same
  information the miners already see.
- later months: the usual monthly walk-forward, a fresh copy trained on every row before
  the month. These are the scores a deployed model would have had.

A pool can have several control models: the first goes to control.pkl (it is also the CTRL
input of stacked methods), further ones (--extra) to control_extra/<method>.pkl. All are
regressed out by the gate.

    python scripts/control_scores.py lgbm_res_bag --pool report_resid --through 2026-10
    python scripts/control_scores.py mlp_res --pool report_resid --through 2026-10 --extra
"""
import _setup  # noqa: F401

import argparse
import time

import pandas as pd

from src.core import paths, registry
from src.core.data import has_us_daily, load_info
from src.core.evaluation import KEEP, walk_forward
from src.core.factors import ROOT as FACTORS, VINTAGES, pool_vintage
from src.core.panels import build_panel

PURGE = 21   # trading days left out between a scored year and its training rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", help="a method on the 120 hand-coded features, e.g. lgbm_res_bag")
    ap.add_argument("--pool", required=True, help="experiment pool, e.g. report_resid")
    ap.add_argument("--through", required=True, help="last month (YYYY-MM)")
    ap.add_argument("--folds", choices=["quarter", "year"], default="quarter", help="cross-fit folds in the mining years")
    ap.add_argument("--extra", action="store_true", help="an additional control model (control_extra/<method>.pkl)")
    a = ap.parse_args()
    periods = VINTAGES[pool_vintage(a.pool)]
    m0, m1 = (pd.Timestamp(x) for x in periods["train"])

    data = paths.data_dir()
    fresh = has_us_daily(data)
    all100 = load_info(data)["Top100@Y"]
    t0 = time.time()
    df, feats = build_panel("features", data, all100, fresh_us=fresh)
    print(f"panel {df.shape}, rows from {df['date'].min().date()}; {len(feats)} inputs ({time.time() - t0:.0f}s)")

    parts = []
    days = pd.Index(sorted(df["date"].unique()))
    mine = df[(df["date"] >= m0) & (df["date"] <= m1)]
    inside = days[(days >= m0) & (days <= m1)]
    fold = inside.to_period("Q" if a.folds == "quarter" else "Y")
    for f in sorted(fold.unique()):
        held = inside[fold == f]
        lo, hi = days.get_loc(held[0]), days.get_loc(held[-1])
        gap = days[max(lo - PURGE, 0):hi + PURGE + 1]
        train = mine[~mine["date"].isin(gap)]
        test = mine[mine["date"].isin(held) & mine["sid"].isin(all100)]
        m = registry.get(a.method).fit(train, feats)
        parts.append(test[KEEP].assign(s=m.predict(test, feats), month=test["date"].dt.to_period("M").astype(str),
                                       how="crossfit"))
        print(f"  {f}: cross-fitted on the other mining {a.folds}s ({len(train)} rows; {time.time() - t0:.0f}s)",
              flush=True)
    for mo in pd.period_range(m1 + pd.Timedelta(days=1), a.through, freq="M"):
        parts.append(walk_forward(a.method, df, feats, all100, [mo]).assign(how="walk_forward"))
        print(f"  {mo} walk-forward ({time.time() - t0:.0f}s)", flush=True)

    p = pd.concat(parts, ignore_index=True)
    wide = p.pivot(index="date", columns="sid", values="s")
    wide.columns = wide.columns.astype(str)
    wide.attrs.update(method=a.method, mining=f"{m0.date()}..{m1.date()} cross-fitted by {a.folds}",
                      through=a.through, fresh_us=fresh)
    out = (FACTORS / a.pool / "control_extra" / f"{a.method}.pkl") if a.extra else (FACTORS / a.pool / "control.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    wide.to_pickle(out)
    p.to_pickle(out.with_name(out.stem + "_long.pkl"))    # long form, for the two-stage backtest
    print(f"saved {out.relative_to(paths.ROOT)}: {wide.shape[0]} days x {wide.shape[1]} stocks ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
