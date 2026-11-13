"""Update data/live/ from public exchange data (see src/data_sources/README.md).

Usage:
    python scripts/update_data.py                # through the latest complete trading day
    python scripts/update_data.py --end 2026-11-10
    python scripts/update_data.py --validate     # rebuild Aug 2026 from public data, compare with the zip
    python scripts/update_data.py --offline      # use cached raw responses only
"""
import _setup  # noqa: F401

import argparse
import datetime as dt

import pandas as pd

from src.data_sources import exchanges, markets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--end", default=None, help="last date to include (default: today, Taiwan time)")
    ap.add_argument("--offline", action="store_true", help="use cached raw files only")
    args = ap.parse_args()
    src = exchanges.Source(offline=args.offline)
    if args.validate:
        exchanges.validate(src)
        return
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp(dt.datetime.now(exchanges.TZ_TW).date())
    exchanges.extend(exchanges.BASE, exchanges.LIVE, src, end)
    try:
        markets.update(src, end)        # US indices / stocks / ADRs, stock info
    except Exception as e:
        print(f"WARNING cross-market update failed ({e}); previous files kept")
    from src.core.factors import ROOT, VINTAGES, FactorStore
    for v in VINTAGES:                  # refresh factor values and metrics of existing pools
        if (ROOT / v / "registry.csv").exists():
            try:
                FactorStore(vintage=v).build()
                print(f"rebuilt data/factors/{v}/")
            except Exception as e:
                print(f"WARNING factor store {v} not rebuilt ({e})")


if __name__ == "__main__":
    main()
