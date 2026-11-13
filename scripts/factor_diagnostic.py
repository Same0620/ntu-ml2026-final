"""Why don't mined factors help the model? Year-by-year IC of factor sets, three ways.

For each factor (sign fixed on the mining years) and each year 2020-2026:
  ic          standalone daily rank IC with r_res (100 stocks)
  ic_fe       IC of the part not explained by the fixed effect F0099
  ic_model    IC of the part not explained by F0099 AND the control model's score
              (data/factors/<pool>/control.pkl, scripts/control_scores.py)
Reading: ic ~ 0 in recent years -> the factor stopped working; ic falling year after year ->
decay; ic fine but ic_model ~ 0 -> the model already has it (redundant).
Caution (Fable review, Nov 12): ic_model is NOT zero for a redundant factor, because the
control model is only a noisy estimate of what its inputs know; even the model's own inputs
show ic_model ~ 0.15-0.25 x ic. Judge ic_model against that redundancy line, as
scripts/residual_check.py does (excess E), never against zero.

    python scripts/factor_diagnostic.py --pool report_resid --sets report report_expand_internship report_expand_loose
Output: outputs/experiments/resid/diagnostic_<pool>.csv (per factor and year) + summary table.
"""
import _setup  # noqa: F401

import argparse

import numpy as np
import pandas as pd

from src.core import paths
from src.core.factors import ROOT as FACTORS, FactorStore, daily_corr, zrank

OUT = paths.OUTPUTS / "experiments" / "resid"


def beyond(store, values, with_control):
    """Daily IC of the candidate's ranks after regressing out the baselines (F0099 [+ control])."""
    z, v = zrank(values)
    saved = store.control
    if not with_control:
        store.control = None
    try:
        res, rv, _ = store._residual(z, v, [], with_base=True)
    finally:
        store.control = saved
    sd = np.sqrt((res ** 2 * rv).sum(axis=1) / np.maximum(rv.sum(axis=1), 1))
    rz = np.nan_to_num(np.where(rv, res / np.where(sd > 0, sd, np.nan)[:, None], 0))
    return daily_corr(rz, rv, store.tz, store.tv)


def members(pool, exclude=()):
    reg = pd.read_csv(FACTORS / pool / "registry.csv", dtype=str, keep_default_na=False)
    reg = reg[(reg["status"] == "pool") & (reg["kind"] == "stock") & ~reg["formula"].str.startswith("builtin:")]
    return [(r.id, r.name, r.formula) for r in reg.itertuples() if r.formula not in exclude]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="report_resid", help="pool whose control model is used")
    ap.add_argument("--sets", nargs="+", default=["report", "report_expand_internship", "report_expand_loose"],
                    help="first: base pool; later: experiment pools (only their extra members are added)")
    a = ap.parse_args()
    store = FactorStore(vintage=a.pool)
    if store.control is None:
        raise SystemExit(f"{a.pool} has no control.pkl; run scripts/control_scores.py first")
    last = store.control.dropna(how="all").index.max()     # only days the control model covers
    years = np.where(np.asarray(store.r.index <= last), np.asarray(store.r.index.year), -1)
    tr = store.mask["train"]

    todo, seen = [], set()
    for k, pool in enumerate(a.sets):
        for fid, name, form in members(pool):
            if form not in seen:
                seen.add(form)
                todo.append((pool if k == 0 else pool.replace("report_expand_", "+"), fid, name, form))
    rows = []
    cz = store.control.where(store.control.notna())
    ctrl_ic = daily_corr(*zrank(cz), store.tz, store.tv)
    for y in sorted(set(years) - {-1}):
        rows.append(dict(set="control model", id="CTRL", name="lgbm score", year=y,
                         ic=np.nanmean(ctrl_ic[years == y]), ic_fe=np.nan, ic_model=np.nan))
    for i, (group, fid, name, form) in enumerate(todo):
        v = store.compute(form)
        ic = store.ic_series(v)
        if np.nanmean(ic[tr]) < 0:
            v, ic = -v, -ic
        fe, mo = beyond(store, v, False), beyond(store, v, True)
        for y in sorted(set(years) - {-1}):
            s = years == y
            rows.append(dict(set=group, id=fid, name=name, year=y, ic=np.nanmean(ic[s]),
                             ic_fe=np.nanmean(fe[s]), ic_model=np.nanmean(mo[s])))
        print(f"  {i + 1}/{len(todo)} {group} {name}", flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f"diagnostic_{a.pool}.csv", index=False)

    period = pd.cut(d["year"], [2019, 2022, 2023, 2026], labels=["mining 2020-22", "valid 2023", "test 2024-26"])
    pd.set_option("display.width", 200)
    for col in ("ic", "ic_fe", "ic_model"):
        t = d.pivot_table(index="set", columns="year", values=col, aggfunc="mean")
        print(f"\n{col}: mean over the set's factors, by year")
        print(t.round(4).to_string())
    s = d.groupby(["set", period], observed=True)[["ic", "ic_fe", "ic_model"]].mean().unstack()
    print("\nby period")
    print(s.round(4).to_string())
    pos = d[d["year"] >= 2024].groupby(["set", "id"])["ic_model"].mean().gt(0).groupby("set").mean()
    print("\nshare of factors with ic_model > 0 on 2024-26:")
    print(pos.round(2).to_string())
    print(f"\nsaved {(OUT / f'diagnostic_{a.pool}.csv').relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
