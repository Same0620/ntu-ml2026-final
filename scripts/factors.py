"""Inspect and maintain the factor store (data/factors/).

Usage:
    python scripts/factors.py list               # the pool, best first
    python scripts/factors.py list --all         # also level-0 fields and retired factors
    python scripts/factors.py show F0105         # one factor: formula, metrics, file
    python scripts/factors.py try "cs_rank(ts_mean(F0008 / ts_mean(F0005, 20), 5))"
                                                 # metrics + closest pool factors, nothing saved
    python scripts/factors.py try "<formula>" --train-only --vintage report
                                                 # mining-period metrics only (for researchers / miners)
    python scripts/factors.py build              # recompute metrics and value files (after new data)
"""
import _setup  # noqa: F401

import argparse

import pandas as pd

from src.core import formula as fx
from src.core.factors import COLUMNS, VINTAGES, FactorStore, policy_from


def probe(store, reg, form, name=""):
    v = store.compute(form)
    m = store.evaluate(v)
    head = f"== {name} " if name else "== "
    print(head + fx.canonical(form))
    if m["kind"] == "market":
        print(f"   market-wide (same for every stock): corr with the market's move, mining period "
              f"{m['ic_train']:+.4f}; market factors are hand-curated")
        return
    oriented = v if (m.get("ic_train") or 0) >= 0 else -v
    inc = store.incremental(oriented)
    cs = {fid: store.correlation(v, store.get(fid)) for fid in store.pool("stock")}
    top = sorted(cs.items(), key=lambda kv: -abs(kv[1]))[:3]
    print(f"   coverage {m['coverage']:.3f} | distinct/day {m['distinct']:.0f} | turnover {m['turnover']:.3f} | "
          f"nodes {fx.size(fx.canonical(form))}")
    print(f"   mining period: rank IC {m['ic_train']:+.4f}, ICIR {m['icir_train']:+.3f}, on the 50 scored "
          f"{m['ic50_train']:+.4f}")
    print(f"   incremental (vs 5 nearest pool factors + fixed effect, sign-oriented): t {inc['inc_t_train']:.2f}, "
          f"permutation z {inc['perm_z']:.2f}, R^2 of nearest {inc['r2_nearest']:.2f}, "
          f"positive in {inc['train_year_share']:.0%} of years")
    print("   closest pool factors:", ", ".join(f"{k} {reg.loc[k, 'name']} {c:+.2f}" for k, c in top))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "show", "try", "build"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--vintage", default="live", choices=list(VINTAGES))
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE",
                    help="admission rules for 'try', e.g. --set corr_threshold=0.8")
    ap.add_argument("--train-only", action="store_true",
                    help="'try' shows mining-period metrics only (no validation/test numbers, no decision)")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 70)
    store = FactorStore(vintage=args.vintage, policy=policy_from(args.set))
    reg = store.reg

    if args.command == "list":
        r = reg if args.all else reg[reg["status"] == "pool"]
        r = r.assign(abs_ic=r["ic_train"].abs()).sort_values(["status", "kind", "abs_ic"],
                                                            ascending=[True, False, False])
        print(r[["id", "name", "kind", "status", "ic_train", "ic_valid", "ic_test", "inc_t_train", "inc_t_valid",
                 "perm_z", "max_corr", "corr_with"]].round(3).to_string(index=False))
    elif args.command == "show":
        row = reg.loc[args.arg]
        for k in COLUMNS:
            print(f"{k:12s} {row[k]}")
    elif args.command == "try" and args.train_only:
        # Mining-period metrics only: what a miner (or a researcher) may look at while searching.
        # "@file.txt" evaluates one formula per line ("name: formula" or just the formula).
        items = [args.arg]
        if args.arg.startswith("@"):
            lines = [x.strip() for x in open(args.arg[1:], encoding="utf-8") if x.strip() and not x.startswith("#")]
            items = lines
        for item in items:
            name, _, form = item.rpartition(": ") if ": " in item else ("", "", item)
            try:
                probe(store, reg, form, name)
            except Exception as e:
                print(f"{name or form[:60]}: error {e}")
    elif args.command == "try":
        v = store.compute(args.arg)
        m = store.evaluate(v)
        for k, x in m.items():
            print(f"{k:12s} {x:.4f}" if isinstance(x, float) else f"{k:12s} {x}")
        cs = {fid: store.correlation(v, store.get(fid)) for fid in store.pool(m["kind"])}
        top = sorted(cs.items(), key=lambda kv: -abs(kv[1]))[:5]
        print("closest pool factors:", ", ".join(f"{k} {reg.loc[k, 'name']} {c:+.2f}" for k, c in top))
        decision, m2 = store.admit(args.arg, "try", values=v, log=False)
        print("incremental:", {k: round(m2[k], 3) for k in ["inc_t_train", "inc_t_valid", "perm_z", "r2_nearest"]
                               if k in m2})
        print("would be:", decision, "(nothing saved)")
    elif args.command == "build":
        store.build()
        print(f"rebuilt {int((reg['status'].isin(['raw', 'pool'])).sum())} factors ({args.vintage})")


if __name__ == "__main__":
    main()
