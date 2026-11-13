"""Genetic programming: evolve formula trees from scale-free building blocks.

Fitness (mining period only) = store.search_fitness: the admission gate's own criteria,
sign-oriented: min(incremental t, stock-permutation z, stability across odd/even months)
after removing the 5 nearest pool factors and the fixed effect, minus a size penalty;
-inf when the gate would reject it for redundancy or unstable years. So the search looks
for factors that add something to the current pool, not new ways to write it.

Design follows the methodology review of the first version (src/miners/gp/README.md):
exposures to US/Asian moves are built with the right one-day alignment; daily rankings
identical up to sign count once; oversize trees are never evaluated or counted; the
hall of fame is picked greedily so proposals are mutually decorrelated; every evaluated
formula counts toward the gate's significance cut (n_tried).
"""
import hashlib
import random
import time

import numpy as np

from src.core import formula as fx
from src.core.factors import kind_of, value_hash
from src.core.miner import Miner

R_INTRA = "(F0004 / F0001 - 1)"
STOCK_TERMS = {                                          # no raw price/volume levels (stock identity)
    "R_INTRA": R_INTRA,                                  # previous day's open->close
    "R_GAP": "(F0001 / delay(F0004, 1) - 1)",            # previous day's opening gap
    "R_CC": "pct(F0004, 1)",                             # previous day's close-to-close
    "RANGE": "((F0002 - F0003) / F0001)",
    "CLOSE_LOW": "(F0004 / F0003 - 1)", "HIGH_CLOSE": "(F0002 / F0004 - 1)", "OPEN_LOW": "(F0001 / F0003 - 1)",
    "VWAP_Z": "ts_zscore(F0004 * F0005 / F0007, 20)",   # close vs the day's VWAP, per-stock z-score
    "VOL_REL": "(F0005 / ts_mean(F0005, 20))", "TRADES_REL": "(F0006 / ts_mean(F0006, 20))",
    "FOREIGN": "(F0008 / ts_mean(F0005, 20))", "TRUST": "(F0009 / ts_mean(F0005, 20))",
    "TRUST_DAY": "(F0009 / F0005)",
    "DEALER_SELF": "(F0010 / ts_mean(F0005, 20))", "DEALER_HEDGE": "(F0011 / ts_mean(F0005, 20))",
    "HOLD_CHG": "delta(F0012, 1)", "RSI": "(F0013 / 100 - 0.5)", "BB_POS": "((F0004 - F0018) / (F0017 - F0019))",
    "SMA_DEV": "(F0004 / F0014 - 1)", "ATR_N": "(F0016 / F0004)",
}
SERIES = {                                               # market-wide moves (last US / Asian session)
    "NDX": "pct(F0024, 1)", "SOX": "pct(F0026, 1)", "SPX": "pct(F0023, 1)", "VIX": "pct(F0025, 1)",
    "NVDA": "pct(F0031, 1)", "AVGO": "pct(F0034, 1)", "TSM": "pct(F0027, 1)", "KOSPI": "pct(F0021, 1)",
    "TAIEX": "pct(F0020, 1)", "TXOI": "(delta(F0022, 1) / 100000)", "MKT": f"cs_mean({R_INTRA})",
}
# Exposures: the stock's open->close sensitivity to a series' PREVIOUS move (one-day aligned),
# times the series' latest move = the stock's expected reaction today.
EXPOSURES = {f"EXPO_{k}_{w}": f"ts_beta({R_INTRA}, delay({x}, 1), {w}) * {x}"
             for k, x in SERIES.items() for w in (60, 250)}
TERMS = {**STOCK_TERMS, **SERIES, **EXPOSURES}
UNARY = ["abs", "sign", "slog", "cs_rank", "cs_zscore", "ind_demean", "ind_mean"]
UNARY_W = ["ts_mean", "ts_std", "ts_sum", "ts_rank", "ts_zscore", "delta", "delay", "decay_linear",
           "ts_min", "ts_max"]
BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
BINARY_F = ["max", "min"]
BINARY_W = ["ts_corr", "ts_beta"]
WINDOWS = [2, 3, 5, 10, 20, 60, 120, 250]


# trees: ["t", name] | ["u", op, a] | ["uw", op, a, w] | ["b", op, a, b] | ["bf", op, a, b] | ["bw", op, a, b, w]
def render(t, readable=False):
    k = t[0]
    if k == "t":
        return t[1] if readable else TERMS[t[1]]
    if k == "u":
        return f"{t[1]}({render(t[2], readable)})"
    if k == "uw":
        return f"{t[1]}({render(t[2], readable)}, {t[3]})"
    if k == "b":
        return f"({render(t[2], readable)} {BINARY[t[1]]} {render(t[3], readable)})"
    if k == "bf":
        return f"{t[1]}({render(t[2], readable)}, {render(t[3], readable)})"
    return f"{t[1]}({render(t[2], readable)}, {render(t[3], readable)}, {t[4]})"


def has_stock_term(t):
    if t[0] == "t":
        return t[1] not in SERIES
    return any(has_stock_term(c) for c in t[2:] if isinstance(c, list))


def paths(t, p=()):
    yield p
    for i, c in enumerate(t):
        if isinstance(c, list):
            yield from paths(c, p + (i,))


def get(t, p):
    for i in p:
        t = t[i]
    return t


def put(t, p, sub):
    if not p:
        return sub
    t = list(t)
    t[p[0]] = put(t[p[0]], p[1:], sub)
    return t


class GPMiner(Miner):
    def __init__(self, population=200, max_generations=100, tournament=3, p_cross=0.7, p_mut_after=0.2,
                 elite=4, immigrants=0.1, max_depth=3, top_k=40, min_fitness=3.0, seed=0):
        self.P, self.G, self.k, self.pc, self.pm2 = population, max_generations, tournament, p_cross, p_mut_after
        self.E, self.immigrants, self.max_depth = elite, immigrants, max_depth
        self.top_k, self.min_fitness, self.seed = top_k, min_fitness, seed
        self.rng = random.Random(seed)

    # ------------------------------------------------------------ random trees and variation
    def rand_term(self):
        r = self.rng.random()
        pool = STOCK_TERMS if r < 0.6 else EXPOSURES if r < 0.85 else SERIES
        return ["t", self.rng.choice(sorted(pool))]

    def rand_tree(self, depth):
        if depth <= 0 or (depth < self.max_depth and self.rng.random() < 0.3):
            return self.rand_term()
        r = self.rng.random()
        if r < 0.2:
            return ["u", self.rng.choice(UNARY), self.rand_tree(depth - 1)]
        if r < 0.55:
            return ["uw", self.rng.choice(UNARY_W), self.rand_tree(depth - 1), self.rng.choice(WINDOWS)]
        if r < 0.8:
            return ["b", self.rng.choice(sorted(BINARY)), self.rand_tree(depth - 1), self.rand_tree(depth - 1)]
        if r < 0.87:
            return ["bf", self.rng.choice(BINARY_F), self.rand_tree(depth - 1), self.rand_tree(depth - 1)]
        return ["bw", self.rng.choice(BINARY_W), self.rand_tree(depth - 1), self.rand_tree(depth - 1),
                self.rng.choice([w for w in WINDOWS if w >= 10])]

    def _point(self, t, internal_bias=0.9):
        ps = list(paths(t))
        inner = [p for p in ps if get(t, p)[0] != "t"]
        return self.rng.choice(inner if inner and self.rng.random() < internal_bias else ps)

    def crossover(self, a, b):
        return put(a, self._point(a), get(b, self._point(b)))

    def mutate(self, t):
        r = self.rng.random()
        ps = list(paths(t))
        if r < 0.35:                                       # replace a subtree
            return put(t, self.rng.choice(ps), self.rand_tree(2))
        if r < 0.6:                                        # change a window
            wp = [p for p in ps if get(t, p)[0] in ("uw", "bw")]
            if wp:
                p = self.rng.choice(wp)
                node = list(get(t, p))
                node[-1] = self.rng.choice(WINDOWS if node[0] == "uw" else [w for w in WINDOWS if w >= 10])
                return put(t, p, node)
        if r < 0.8:                                        # swap an operator of the same kind
            op_p = [p for p in ps if get(t, p)[0] != "t"]
            if op_p:
                p = self.rng.choice(op_p)
                node = list(get(t, p))
                node[1] = self.rng.choice({"u": UNARY, "uw": UNARY_W, "b": sorted(BINARY), "bf": BINARY_F,
                                           "bw": BINARY_W}[node[0]])
                return put(t, p, node)
        if r < 0.9:                                        # swap a terminal
            tp = [p for p in ps if get(t, p)[0] == "t"]
            return put(t, self.rng.choice(tp), self.rand_term())
        sub = [p for p in ps if p]                         # hoist a subtree
        return get(t, self.rng.choice(sub)) if sub else self.rand_tree(2)

    # ------------------------------------------------------------ search
    def run(self, store, budget=None):
        budget = budget or 1500
        p = store.policy
        tr = store.mask["train"]
        live = (store.r.notna().to_numpy() & tr[:, None])
        fit, values, seen_rank, t0 = {}, {}, set(), time.time()
        errors = {"too big": 0, "duplicate ranking": 0, "market-wide": 0, "low coverage": 0, "error": 0}

        def ok_size(tree):
            return fx.size(fx.canonical(render(tree))) <= p.max_nodes

        def fitness(tree):
            text = fx.canonical(render(tree))
            if text in fit:
                return fit[text]
            if not has_stock_term(tree):
                errors["market-wide"] += 1
                return -np.inf
            if fx.size(text) > p.max_nodes:
                errors["too big"] += 1
                return -np.inf                              # never evaluated, never counted
            try:
                v = store.compute(text)
                cover = float((v.notna().to_numpy() & live).sum() / max(live.sum(), 1))
                if kind_of(v) != "stock":
                    errors["market-wide"] += 1
                    return -np.inf
                if cover < p.min_coverage:
                    errors["low coverage"] += 1
                    return -np.inf
                rk = v.rank(axis=1)
                h = min(value_hash(rk), value_hash(-rk))    # same daily ranking up to sign = same factor
                if h in seen_rank:
                    errors["duplicate ranking"] += 1
                    return -np.inf
                seen_rank.add(h)
                f = store.search_fitness(text, v)
            except Exception:
                errors["error"] += 1
                return -np.inf
            fit[text] = f
            if np.isfinite(f) and f >= self.min_fitness:
                values[text] = (v, tree)
            return f

        pop = [self.rand_tree(self.rng.randint(1, self.max_depth)) for _ in range(self.P)]
        for gen in range(self.G):
            fits = [fitness(t) for t in pop]
            order = np.argsort(fits)[::-1]
            if gen % 2 == 0 or len(fit) >= budget:
                print(f"  gp generation {gen + 1}: best {fits[order[0]]:.2f}, evaluated {len(fit)}/{budget}, "
                      f"{time.time() - t0:.0f}s", flush=True)
            if len(fit) >= budget:
                break
            new = [pop[i] for i in order[:self.E]]
            new += [self.rand_tree(self.rng.randint(1, self.max_depth)) for _ in range(int(self.immigrants * self.P))]
            tries = 0
            while len(new) < self.P and tries < 20 * self.P:
                tries += 1
                pick = lambda: pop[max(self.rng.sample(range(len(pop)), self.k), key=lambda i: fits[i])]
                child = self.crossover(pick(), pick()) if self.rng.random() < self.pc else self.mutate(pick())
                if self.rng.random() < self.pm2:
                    child = self.mutate(child)
                if ok_size(child) and fx.canonical(render(child)) not in fit:
                    new.append(child)
            pop = new
        self.n_tried = len(fit)

        # Hall of fame, picked greedily so the proposals are mutually decorrelated.
        ranked = sorted(values.items(), key=lambda kv: -fit[kv[0]])
        chosen = []
        for text, (v, tree) in ranked:
            if len(chosen) >= self.top_k:
                break
            if all(abs(store.correlation(v, w)) < p.corr_threshold for _, w, _ in chosen):
                chosen.append((text, v, tree))
        print(f"  gp: {self.n_tried} formulas evaluated ({time.time() - t0:.0f}s); skipped without evaluation: "
              f"{errors}; {len(values)} with fitness >= {self.min_fitness}, {len(chosen)} decorrelated proposals")
        return [dict(name="gp_" + hashlib.sha1(text.encode()).hexdigest()[:8], formula=text,
                     description=f"GP: {render(tree, readable=True)} (mining fitness {fit[text]:.2f})")
                for text, _, tree in chosen]


MINERS = {"gp": GPMiner}
