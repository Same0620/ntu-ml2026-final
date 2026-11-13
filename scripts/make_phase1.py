"""Build the Phase 1 file (50 stocks x 84 dates) with one method, walk-forward.

For each month in the template, a fresh copy of the method is trained only on
rows before the month's first day, then predicts that month's dates. Any
template date after the data ends reuses each stock's first such prediction.

Usage:
    python scripts/make_phase1.py                        # lgbm_res, its own rule
    python scripts/make_phase1.py --method ens_res
    python scripts/make_phase1.py --method ridge_res --rule balanced
Writes submissions/phase1/phase1_<method>[_<rule>].csv in the template's exact format.
"""
import _setup  # noqa: F401

import argparse

import pandas as pd

from src.core import paths, registry
from src.core.data import has_us_daily, load_info
from src.core.decisions import RULES, decide
from src.core.market import MARKET_MODELS, daily_market
from src.core.panels import build_panel
from src.core.submission import read_template, validate, write_like_template


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="lgbm_res", choices=registry.names())
    ap.add_argument("--rule", default=None, choices=RULES, help="default: the method's own rule")
    ap.add_argument("--market", default=None, choices=list(MARKET_MODELS), help="for --rule ev")
    ap.add_argument("--no-fresh-us", action="store_true", help="build the panel without us_daily.csv inputs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    probe = registry.get(args.method)
    rule = args.rule or probe.rule
    market = args.market or probe.market

    tpl, newline, bom = read_template(paths.PHASE1_TEMPLATE)
    dates = pd.to_datetime(tpl.columns[1:])
    sids = list(tpl["id"])
    data = paths.data_dir()
    info = load_info(data)
    assert set(sids) == set(info["Top50@Y"])

    fresh = not args.no_fresh_us and has_us_daily(data)
    df, feats = build_panel(probe.inputs, data, info["Top100@Y"], pred_dates=list(dates), fresh_us=fresh,
                            vintage=probe.vintage)
    data_end = df.dropna(subset=["r"])["date"].max()
    first_after_end = dates[dates > data_end].min()
    mdf = df if probe.inputs == "features" else build_panel("features", data, info["Top100@Y"],
                                                             pred_dates=list(dates), fresh_us=fresh)[0]
    day = daily_market(mdf, sids)

    parts = []
    for month, mdates in pd.Series(dates).groupby(dates.to_period("M")):
        start = month.start_time
        train = df[df["date"] < start]
        test = df[df["date"].isin(mdates) & df["sid"].isin(sids)].copy()
        test["s"] = registry.get(args.method).fit(train, feats).predict(test, feats)
        mkt = MARKET_MODELS[market]().fit(day[day.index < start])
        test["m_hat"] = test["date"].map(mkt.predict(day[day.index.isin(mdates)]))
        parts.append(test)
    test = pd.concat(parts)

    # No data after data_end: carry each stock's first post-data prediction forward.
    stale = test["date"] > first_after_end
    if stale.any():
        last = test[test["date"] == first_after_end].set_index("sid")
        test.loc[stale, "s"] = test.loc[stale, "sid"].map(last["s"]).to_numpy()
        test.loc[stale, "m_hat"] = test.loc[stale, "sid"].map(last["m_hat"]).to_numpy()

    m_hat = test.groupby("date")["m_hat"].first()
    test["yhat"] = decide(test, test["s"], m_hat, rule, probe.target)
    preds = {(s, d.strftime("%Y-%m-%d")): y for s, d, y in zip(test["sid"], test["date"], test["yhat"])}
    missing = [(s, d) for s in sids for d in tpl.columns[1:] if (s, d) not in preds]
    assert not missing, f"{len(missing)} stock-date pairs have no prediction, e.g. {missing[:3]}"

    paths.PHASE1_OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_{rule}" if args.rule and args.rule != probe.rule else ""
    out = args.out or paths.PHASE1_OUT / f"phase1_{args.method}{suffix}.csv"
    out = write_like_template(tpl, preds, out, newline, bom)
    shape, pct_up = validate(out, paths.PHASE1_TEMPLATE)
    print(f"wrote {out}  (method {args.method}, rule {rule}, data {data.relative_to(paths.ROOT)}, fresh US {fresh})")
    print(f"shape {shape}, {shape[0] * (shape[1] - 1)} predictions, {pct_up:.1%} predicted up")
    if stale.any():
        print(f"  {int(stale.sum())} cells after {first_after_end.date()} reuse that day's prediction (no data yet)")
    known = test.dropna(subset=["r"])
    c = (2 * known["yhat"] - 1) * known["r"]
    print(f"walk-forward score on the {known['date'].nunique()} Phase 1 dates with known outcomes: "
          f"{c.mean():.6f} ({1e4 * c.mean():.2f} bps)")


if __name__ == "__main__":
    main()
