"""Control: the quick baseline with other pairs of seeds.   python seeds.py 2 4   (first seed of each pair)"""
import sys

from common import CACHE, daily, nw_t, panel
from cpu2 import boost
from explore import QUARTERS

df, feats, sids, _ = panel()
df = df[df["date"] < "2025-01-01"]
for k in map(int, sys.argv[1:]):
    p = boost(df, feats, sids, QUARTERS, (k, k + 1))
    p.to_pickle(CACHE / f"preds/explore/base_{k}{k + 1}.pkl")
    print(k, round(daily(p).mean(), 2), flush=True)
