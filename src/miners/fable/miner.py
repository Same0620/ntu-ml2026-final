"""Hypothesis-driven factors proposed by a researcher (Fable) from mining-period evidence only.

The formulas, their family and one-sentence rationale live in proposals.csv (best supported
first); meta.json records how many distinct formulas were probed while researching, which
sets the significance cut in the admission gate. See README.md for the research process.
"""
import csv
import json
from pathlib import Path

from src.core.miner import Miner

HERE = Path(__file__).resolve().parent


class FableMiner(Miner):
    def run(self, store, budget=None):
        with open(HERE / "proposals.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.n_tried = int(json.loads((HERE / "meta.json").read_text(encoding="utf-8"))["n_probed"])
        return [dict(name=r["name"], formula=r["formula"], description=f"{r['family']}: {r['hypothesis']}")
                for r in rows][:budget]


MINERS = {"fable": FableMiner}
