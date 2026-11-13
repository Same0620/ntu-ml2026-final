#!/bin/bash
# remaining expansion steps, one at a time, each after waiting for >= 6 GB free commit
cd "$(dirname "$0")/../../.."   # repo root
W="python scripts/_memwait.py 6"
for l in moderate loose; do
  $W > /dev/null && python -u -W ignore scripts/expand_pools.py build $l
  grep -E "admitted|^saved|Traceback" outputs/experiments/expand/build_$l.log | tail -2
done
$W > /dev/null && python -u -W ignore scripts/backtest.py lgbm_plus_report_expand_internship --start 2024-01 --through 2026-10 > outputs/experiments/expand/bt_internship_plus.log 2>&1; echo "internship plus exit $?"
for l in moderate loose; do
  p=report_expand_$l
  [ -f data/factors/$p/registry.csv ] || continue
  $W > /dev/null && python -u -W ignore scripts/backtest.py fridge_$p flgbm_bag_$p --start 2024-01 --through 2026-10 > outputs/experiments/expand/bt_$l.log 2>&1; echo "$l pool exit $?"
  $W > /dev/null && python -u -W ignore scripts/backtest.py lgbm_plus_$p --start 2024-01 --through 2026-10 > outputs/experiments/expand/bt_${l}_plus.log 2>&1; echo "$l plus exit $?"
done
echo ALLDONE
