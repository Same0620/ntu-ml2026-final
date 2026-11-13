"""Phase 2: make one session's file.

Run each trading morning after ~05:30 (US markets closed) and before 09:00 Taiwan time:
    python scripts/predict_day.py path/to/sample_submission.csv
    python scripts/predict_day.py path/to/sample_submission.csv --method ens_res

Steps:
  1. update data/live/ from public sources through the previous trading day
     (if a download fails, it warns and continues with the data already on disk)
  2. stop if the previous trading day or last night's US session is missing, or if the
     calendar can't be checked, unless --allow-stale (a stale file beats a missed session)
  3. train the method on all history, predict the template's date
  4. write submissions/phase2/phase2_<date>.csv in the template's exact format,
     check it like the site does, and append a line to submissions/phase2/log.csv
"""
import _setup  # noqa: F401

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd

from src.core import paths, registry
from src.core.data import load_global, load_info, load_us_daily
from src.core.decisions import RULES, decide
from src.core.market import MARKET_MODELS, daily_market
from src.core.panels import build_panel
from src.core.submission import read_template, validate, write_like_template
from src.data_sources import exchanges, markets

# NYSE full-day closures (no US session that day), 2026-2027.
NYSE_HOLIDAYS = {pd.Timestamp(d) for d in [
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15"]}


def previous_us_session(date):
    d = date - pd.Timedelta(days=1)
    while d.weekday() >= 5 or d in NYSE_HOLIDAYS:
        d -= pd.Timedelta(days=1)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template", help="the session's sample_submission.csv (columns: id, YYYY-MM-DD)")
    ap.add_argument("--method", default="lgbm_res_bag_cap_up", choices=registry.names(),
                    help="default: lgbm_res_bag_cap_up (lgbm_res_bag, count of 1s kept within 18-34; all 1s after a "
                         "big US sell-off, never all 0s)")
    ap.add_argument("--rule", default=None, choices=RULES, help="default: the method's own rule")
    ap.add_argument("--market", default=None, choices=list(MARKET_MODELS), help="for --rule ev")
    ap.add_argument("--no-fetch", action="store_true", help="skip the data update")
    ap.add_argument("--no-fresh-us", action="store_true", help="build the panel without us_daily.csv inputs")
    ap.add_argument("--allow-stale", action="store_true", help="predict even if the previous day is missing")
    ap.add_argument("--out", default=None, help="write the file here instead (a test run: no log entry)")
    args = ap.parse_args()
    t0 = time.time()
    method = registry.get(args.method)
    rule, market = args.rule or method.rule, args.market or method.market

    tpl, newline, bom = read_template(args.template)
    assert len(tpl.columns) == 2, f"expected 2 columns (id, date), got {list(tpl.columns)}"
    date = pd.Timestamp(tpl.columns[1])
    sids = list(tpl["id"])
    print(f"session {date.date()}, {len(sids)} stocks, method {args.method}")

    src = exchanges.Source(verbose=False)
    problems = []          # reasons the file may be stale; any of them stops the run unless --allow-stale
    if not args.no_fetch:
        print("updating data/live/ ...")
        try:
            exchanges.extend(exchanges.BASE, exchanges.LIVE, src, end=date - pd.Timedelta(days=1))
            if method.inputs != "features":   # the factor store also needs the cross-market series
                markets.update(src, end=date - pd.Timedelta(days=1))
        except Exception as e:
            print(f"WARNING: data update failed ({e}); continuing with the data already on disk")

    data = paths.LIVE
    info = load_info(data)
    assert set(sids) == set(info["Top50@Y"]), "template stock ids differ from info.json Top50"
    df, feats = build_panel(method.inputs, data, info["Top100@Y"], pred_dates=[date],
                            fresh_us=not args.no_fresh_us, vintage=method.vintage)
    last = df.dropna(subset=["r"])["date"].max()
    try:
        gap = exchanges.trading_days(src, last + pd.Timedelta(days=1), date - pd.Timedelta(days=1))
        if gap:
            problems.append(f"data ends {last.date()} but {len(gap)} Taiwan trading day(s) before "
                            f"{date.date()} are missing: {[d.date().isoformat() for d in gap]}")
    except Exception as e:
        problems.append(f"could not check the Taiwan trading calendar ({e}); data ends {last.date()}")
    if (date - last).days > 7:   # independent of the calendar: no Nov-Dec holiday is that long
        problems.append(f"data ends {last.date()}, more than a week before {date.date()}")
    print(f"features use data through {last.date()}")
    glast = load_global(data)["date"].max()
    if glast < last:
        print(f"  note: global data ends {glast.date()}; the {last.date()} row appears once US markets close "
              f"(~05:00 Taiwan time). For the freshest file, rerun after that.")
    if not args.no_fresh_us:   # the fresh-US inputs would silently fall back to an older session
        us_last = load_us_daily(data)["us_date"].max()
        expected = previous_us_session(date)
        if us_last < expected:
            problems.append(f"latest US session on file is {us_last.date()}, expected {expected.date()} "
                            f"(run after ~05:30 Taiwan time)")
    if problems:
        msg = "; ".join(problems)
        if not args.allow_stale:
            sys.exit("STOP: " + msg + "\nRerun later, or pass --allow-stale to submit with the data on disk "
                     "(better than missing a graded session).")
        print("WARNING (--allow-stale): " + msg)

    train = df[df["date"] < date]
    test = df[(df["date"] == date) & df["sid"].isin(sids)].copy()
    assert len(test) == len(sids), f"only {len(test)} of {len(sids)} stocks have a feature row"
    test["s"] = method.fit(train, feats).predict(test, feats)
    mdf = df if method.inputs in ("features", "both") else build_panel(
        "features", data, info["Top100@Y"], pred_dates=[date], fresh_us=not args.no_fresh_us)[0]
    day = daily_market(mdf, sids)
    mkt = MARKET_MODELS[market]().fit(day[day.index < date])
    m_hat = mkt.predict(day[day.index == date])
    test["yhat"] = decide(test, test["s"], m_hat, rule, method.target)
    if rule in ("gated", "gated_up_cap"):
        mh = float(m_hat.iloc[0]) if len(m_hat) else 0.0
        if rule == "gated":
            bet = "ALL 1s (market up)" if mh > 0 else "ALL 0s (market down)" if mh < 0 else "none (beta_neutral)"
        else:
            bet = ("ALL 1s (market up)" if mh > 0 else "none (US rally: no all-0s bet; beta_neutral_cap)" if mh < 0
                   else "none (beta_neutral_cap)")
        detail = ""
        base = getattr(mkt, "base", None)
        if base is not None and hasattr(base, "b"):   # us_rev: show last night's US move and the trigger
            x = float(day.loc[day.index == date, base.col].fillna(0).iloc[0])
            detail = f"; last night's Nasdaq {x:+.2%}, bets when |move| >= {mkt.threshold / abs(base.b):.2%}"
        print(f"market bet ({market}): {bet}{detail}")

    paths.PHASE2_OUT.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else paths.PHASE2_OUT / f"phase2_{date.date()}.csv"
    col = tpl.columns[1]
    out = write_like_template(tpl, {(s, col): y for s, y in zip(test["sid"], test["yhat"])}, out, newline, bom)
    validate(out, args.template)

    ranked = test.sort_values("s", ascending=False)
    print(f"rule {rule} | fresh US {not args.no_fresh_us} | {int(test['yhat'].sum())} of {len(test)} predicted up")
    print("  most likely up:  ", " ".join(ranked["sid"].head(5)))
    print("  most likely down:", " ".join(ranked["sid"].tail(5)))
    print(f"wrote {out} (checked against the template) in {time.time() - t0:.0f}s")

    if args.out:
        return
    log = paths.PHASE2_OUT / "log.csv"
    row = pd.DataFrame([dict(session=date.date(), run_at=dt.datetime.now().isoformat(timespec="seconds"),
                             data_through=last.date(), method=args.method, rule=rule,
                             n_up=int(test["yhat"].sum()), stale=bool(problems), file=out.name)])
    try:
        row.to_csv(log, mode="a", header=not log.exists(), index=False)
    except PermissionError:
        print(f"WARNING: could not append to {log} (open in another program?); the submission file is fine")


if __name__ == "__main__":
    main()
