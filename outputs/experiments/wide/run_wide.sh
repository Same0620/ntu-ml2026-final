#!/bin/bash
# waits for the backfill's expansion datasets, then builds and tests the wider universe
cd "$(dirname "$0")/../../.."   # repo root
until grep -q "exrights done" outputs/logs/backfill_twse.log 2>/dev/null && grep -q "exrights done" outputs/logs/backfill_tpex.log 2>/dev/null; do sleep 300; done
O=outputs/experiments/wide
python scripts/_memwait.py 6 > /dev/null && python -u -W ignore scripts/build_wide.py --through 2023-12-31 > $O/build.log 2>&1; echo "build exit $?"
tail -22 $O/build.log
python scripts/_memwait.py 8 > /dev/null && python -u -W ignore scripts/breadth_test.py --wide > $O/breadth_wide.log 2>&1; echo "breadth exit $?"
tail -30 $O/breadth_wide.log
