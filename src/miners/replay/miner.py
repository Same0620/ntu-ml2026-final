"""Replay: propose formulas that other miners already produced, from a CSV (name, formula,
miner, description), so a pool can be rebuilt under different admission rules without
searching again. Used by scripts/expand_pools.py.

The CSV path comes from the REPLAY_CANDIDATES environment variable
(default outputs/experiments/expand/candidates.csv). n_tried = number of candidates: the
search that produced them is counted where it ran, so use this with `--set fixed_t=...`
(an explicit cut) rather than the Bonferroni cut.
"""
import os

import pandas as pd

from src.core import paths
from src.core.miner import Miner

DEFAULT = paths.OUTPUTS / "experiments" / "expand" / "candidates.csv"


class ReplayMiner(Miner):
    def __init__(self, **_):
        pass

    def run(self, store, budget=None):
        path = os.environ.get("REPLAY_CANDIDATES", str(DEFAULT))
        c = pd.read_csv(path, keep_default_na=False)
        self.n_tried = len(c)
        return [dict(name=r["name"], formula=r["formula"],
                     description=f"replayed from {r.get('miner', '?')}: {r.get('description', '')}"[:500])
                for _, r in c.iterrows()]


MINERS = {"replay": ReplayMiner}
