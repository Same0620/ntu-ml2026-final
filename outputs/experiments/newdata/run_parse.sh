#!/bin/bash
# waits for both backfills to finish, then parses the new fields and runs the integrity checks
cd "$(dirname "$0")/../../.."   # repo root
until [ "$(grep -c 'finished' outputs/logs/backfill_twse.log)" -ge 3 ] && [ "$(grep -c 'finished' outputs/logs/backfill_tpex.log)" -ge 3 ]; do sleep 300; done
O=outputs/experiments/newdata
python -u -W ignore scripts/backfill_extra.py parse > $O/parse.log 2>&1; echo "parse exit $?"; tail -3 $O/parse.log
python -u -W ignore scripts/newdata_check.py integrity > $O/integrity.log 2>&1; echo "integrity exit $?"
tail -60 $O/integrity.log
