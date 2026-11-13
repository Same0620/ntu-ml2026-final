#!/bin/bash
# E1 fired the rebuild rule: control = lgbm bag + ridge + mlp on the 120 features, quarterly folds
cd "$(dirname "$0")/../../.."   # repo root
W="python scripts/_memwait.py 6"
O=outputs/experiments/resid
A="--pool report_resid --through 2026-10"
$W > /dev/null && python -u -W ignore scripts/control_scores.py lgbm_res_bag $A > $O/control_q_lgbm.log 2>&1; echo "lgbm exit $?"
$W > /dev/null && python -u -W ignore scripts/control_scores.py ridge_res $A --extra > $O/control_q_ridge.log 2>&1; echo "ridge exit $?"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
$W > /dev/null && python -u -W ignore scripts/control_scores.py mlp_res $A --extra > $O/control_q_mlp.log 2>&1; echo "mlp exit $?"
$W > /dev/null && python -u -W ignore scripts/residual_check.py --pool report_resid --rebuilt > $O/check.log 2>&1; echo "check exit $?"
tail -45 $O/check.log
