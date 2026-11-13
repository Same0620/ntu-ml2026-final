"""The contract every factor miner in src/miners/ follows.

A miner proposes formulas; it never writes to the pool itself. scripts/mine.py runs it,
then sends its proposals through FactorStore.admit() (signal test + correlation gate),
best first. Miners may use store.compute(formula) and store.evaluate(values) to score
candidates while searching, but must only look at the mining period (PERIODS["train"]
in core/factors.py); validation and test years are for the admission gate and reports.
"""


class Miner:
    name = None          # set by the registry from the MINERS key
    n_tried = 0          # set by run(): how many distinct formulas were evaluated while searching
                         # (scripts/mine.py uses it for the significance cut, so searching more
                         # raises the bar for admission)

    def run(self, store, budget=None):
        """-> list of dict(name=..., formula=..., description=...)"""
        raise NotImplementedError
