"""Monthly walk-forward backtest of methods in src/methods/.

For each month, a fresh copy of the method is trained on every row before the
month's first day, then predicts that month. Each method is scored with every
decision rule (core/decisions.py) so they can be compared.

Usage:
    python scripts/backtest.py                       # every method (reuses cached predictions)
    python scripts/backtest.py lgbm_res ridge_res    # only these
    python scripts/backtest.py lgbm_res --refit      # recompute (do this after editing a method)
    python scripts/backtest.py --no-fresh-us         # panel without the latest-US-session inputs
    python scripts/backtest.py --start 2023-01 --through 2026-10

Predictions are cached in outputs/backtests/<fresh_us|base>/<method>.pkl and the
table is saved to outputs/backtests/<fresh_us|base>/results.csv (default period) or
results_<start>_<through>.csv (other periods). Rows of methods not in this run are kept.
"""
import _setup  # noqa: F401

import argparse
import hashlib
import time

import pandas as pd

from src.core import paths, registry
from src.core.data import has_us_daily, load_info
from src.core.decisions import decide
from src.core.evaluation import daily_ic, summarize, walk_forward, walk_forward_market
from src.core.market import MARKET_MODELS, daily_market
from src.core.panels import build_panel


def pool_stamp(vintage):
    """Hash of a factor pool's members (id + formula): cached predictions made on another
    version of the pool are refit instead of reused."""
    from src.core.factors import ROOT as FACTORS
    reg = pd.read_csv(FACTORS / vintage / "registry.csv", dtype=str, keep_default_na=False)
    pool = reg[reg["status"] == "pool"].sort_values("id")
    text = "|".join(pool["id"] + " " + pool["formula"])
    controls = [FACTORS / vintage / "control.pkl"] + sorted((FACTORS / vintage / "control_extra").glob("*.pkl"))
    for c in controls:                                    # the pool's control model(s), if any
        if c.exists():
            text += f"|{c.name} " + hashlib.sha1(c.read_bytes()).hexdigest()
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def cached_or_fit(name, df, feats, sids, months, cache_dir, refit, stamp=None):
    path = cache_dir / f"{name}.pkl"
    want = [str(m) for m in months]
    if path.exists() and not refit:
        p = pd.read_pickle(path)
        if set(want) <= set(p["month"]) and p.attrs.get("stamp") == stamp:
            return p[p["month"].isin(want)].reset_index(drop=True)
        if p.attrs.get("stamp") != stamp:
            print(f"  {name}: the factor pool changed since the cached predictions; refitting")
    t0 = time.time()
    p = walk_forward(name, df, feats, sids, months)
    p.attrs["stamp"] = stamp
    p.to_pickle(path)
    print(f"  fitted {name} over {len(months)} months ({time.time() - t0:.0f}s)")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("methods", nargs="*", help="method names (default: all; see scripts/list_methods.py)")
    ap.add_argument("--refit", action="store_true", help="ignore cached predictions for these methods")
    ap.add_argument("--no-fresh-us", action="store_true", help="build the panel without us_daily.csv inputs")
    ap.add_argument("--start", default="2022-01", help="first test month (YYYY-MM)")
    ap.add_argument("--through", default=None, help="last test month (default: last complete month)")
    args = ap.parse_args()

    data = paths.data_dir()
    fresh = not args.no_fresh_us and has_us_daily(data)
    tag = "fresh_us" if fresh else "base"
    cache_dir = paths.BACKTESTS / tag
    cache_dir.mkdir(parents=True, exist_ok=True)

    info = load_info(data)
    top50, all100 = info["Top50@Y"], info["Top100@Y"]
    names = args.methods or registry.names()
    methods = {n: registry.get(n) for n in names}
    # Ensembles last; their members are computed (or loaded) first.
    singles = [n for n, m in methods.items() if not hasattr(m, "members")]
    for n, m in methods.items():
        for member in getattr(m, "members", []):
            if member not in singles:
                singles.append(member)

    panels = {}   # the market models always use the features panel
    def key(n):
        m = registry.get(n)
        return m.inputs if m.inputs == "features" else f"{m.inputs}_{m.vintage}"
    for kind in ["features"] + sorted({key(n) for n in singles} - {"features"}):
        t0 = time.time()
        panels[kind] = build_panel(kind.split("_")[0], data, all100, fresh_us=fresh,
                                   vintage=kind.split("_", 1)[1] if "_" in kind else "live")
        print(f"{kind} panel {panels[kind][0].shape}, {len(panels[kind][1])} inputs ({time.time() - t0:.0f}s)")
    df = panels["features"][0]
    last = df.dropna(subset=["r"])["date"].max()
    through = args.through or str(last.to_period("M") - 1)
    months = pd.period_range(args.start, through, freq="M")
    print(f"data {data.relative_to(paths.ROOT)} ({tag}); testing {months[0]}..{months[-1]} ({len(months)} months)")
    for k in panels:
        if k.startswith("factors_"):
            from src.core.factors import VINTAGES, pool_vintage
            print(f"note: the {k[8:]} factor pool was chosen with data through "
                  f"{VINTAGES[pool_vintage(k[8:])]['valid'][1]}; "
                  f"only later months are out of sample for its methods")

    preds = {}
    for n in singles:
        kind = key(n)
        pdf, pfeats = panels[kind]
        cdir = cache_dir if kind == "features" else paths.BACKTESTS / kind
        cdir.mkdir(parents=True, exist_ok=True)
        refit_set = set(names) | {x for m in methods.values() for x in getattr(m, "members", [])}
        stamp = None if kind == "features" else pool_stamp(kind.split("_", 1)[1])
        preds[n] = cached_or_fit(n, pdf, pfeats, top50, months, cdir, args.refit and n in refit_set, stamp)
    for n, m in methods.items():
        if hasattr(m, "members"):
            from src.methods.ensemble.method import combine
            base = preds[m.members[0]]
            preds[n] = base.assign(s=combine(base, [preds[x]["s"] for x in m.members]))

    day = daily_market(df, top50)
    m_hat = {k: walk_forward_market(day, cls, months) for k, cls in MARKET_MODELS.items()}
    rows, ics = [], {}
    base = next(iter(preds.values()))
    rows.append(dict(setup="all 0", **summarize(base.assign(yhat=0))))
    rows.append(dict(setup="all 1", **summarize(base.assign(yhat=1))))
    for n in [x for x in names if x in preds] + [x for x in preds if x not in names]:
        p, m = preds[n], registry.get(n)
        ics[n] = daily_ic(p)
        gated = [k for k, cls in MARKET_MODELS.items() if getattr(cls, "gated", False)]
        rules = ["sign"] if m.target == "r" else (["balanced", "beta_neutral", "beta_neutral_cap"]
                                                   + [f"ev+{k}" for k in m_hat if k not in gated]
                                                   + [f"gated+{k}" for k in gated]
                                                   + [f"gated_up_cap+{k}" for k in gated])
        for rule in rules:
            r, mk = (rule.split("+") + [None])[:2]
            yhat = decide(p, p["s"], m_hat.get(mk), r, m.target)
            star = " *" if (r == m.rule and (r not in ("ev", "gated", "gated_up_cap") or mk == m.market)) else ""
            rows.append(dict(setup=f"{n} | {rule}{star}", **summarize(p.assign(yhat=yhat))))
    res = pd.DataFrame(rows).set_index("setup")
    pd.set_option("display.width", 250)
    print(f"\nScores in bps (0.01%). * = the method's own rule (used for submissions).")
    print(f"stock_part + mkt_part = bps; months_pos = share of {len(months)} months with a positive score.\n")
    print(res.round(2).to_string())
    print("\nAverage daily rank correlation between scores and returns (IC):")
    print(pd.Series(ics).round(4).to_string())
    # one table per period; a run over some methods updates their rows and keeps the others
    default = args.start == ap.get_default("start") and args.through is None
    out = cache_dir / ("results.csv" if default else f"results_{months[0]}_{months[-1]}.csv")
    if out.exists():
        old = pd.read_csv(out, index_col=0)
        res = pd.concat([old[~old.index.isin(res.index)], res])
    res.to_csv(out)
    print(f"\nsaved {out.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
