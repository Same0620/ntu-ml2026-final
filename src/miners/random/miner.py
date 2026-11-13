"""Random search: the GP miner's tree generator with NO evolution - draw formulas at random,
score them with the same mining-period fitness, keep the best (mutually decorrelated) ones.
A baseline for the miner head-to-head: it measures what GP's search adds beyond the gate."""
from src.miners.gp.miner import GPMiner


class RandomMiner(GPMiner):
    def run(self, store, budget=None):
        budget = budget or 1500
        self.P, self.G = int(budget * 1.3), 1      # one generation of random trees, no selection
        return super().run(store, budget)


MINERS = {"random": RandomMiner}
