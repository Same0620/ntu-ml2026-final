#!/bin/bash
# residual mining, part 1: diagnostic, replay of past candidates into an empty pool, backtests
cd "$(dirname "$0")/../../.."   # repo root
while [ ! -f data/factors/report_resid/control_long.pkl ]; do sleep 30; done   # wait for scripts/control_scores.py
W="python scripts/_memwait.py 6"
O=outputs/experiments/resid
$W > /dev/null && python -u -W ignore scripts/factor_diagnostic.py --pool report_resid > $O/diagnostic.log 2>&1; echo "diagnostic exit $?"
# restack baseline: control + F0099 only
mkdir -p data/factors/report_residbase && cp data/factors/report_resid/control.pkl data/factors/report_residbase/
python -W ignore -c "import sys; sys.path.insert(0, 'scripts'); import _setup; from src.core.factors import FactorStore; FactorStore(vintage='report_residbase').save_registry()"; echo "base pool exit $?"
$W > /dev/null && REPLAY_CANDIDATES=outputs/experiments/expand/candidates.csv python -u -W ignore scripts/mine.py replay --vintage report_resid > $O/replay.log 2>&1; echo "replay exit $?"
grep -E "admitted|^saved" $O/replay.log | tail -2
for p in report_residbase report_resid; do
  $W > /dev/null && python -u -W ignore scripts/backtest.py fridge_$p flgbm_bag_$p --start 2024-01 --through 2026-10 > $O/bt_$p.log 2>&1; echo "$p backtest exit $?"
done
echo ALLDONE
