"""Phoenix TPE-GP as a miner plugin: layered TPE -> GP -> pool search over our fields.

Search core: ./vendor (Phoenix, see VENDORED.md). This file is the adapter:
our FactorStore -> Phoenix data bundle, Phoenix AST -> our formula language,
Phoenix's proposals -> dict(name, formula, description) for scripts/mine.py.
Every adaptation is listed in README.md.
"""
import math
import time
from copy import deepcopy

import numpy as np

from src.core import formula as fx
from src.core.factors import kind_of, value_hash
from src.core.miner import Miner

from . import translate
from .data import build_bundle, inner_splits
from .vendor import console
from .vendor.config import config_from_mapping, _merge
from .vendor.engine import LayeredEngine
from .vendor.evaluation import EvaluationResult, SplitMetrics
from .vendor.expression import export_expression, set_size_function
from .vendor.torch_evaluation import TorchFactorEvaluator

# Stock-level fields only: market-wide series (F0020-F0039) have no cross-sectional
# variation, so every Phoenix depth-0 tree over them is invalid; F0040 exists for 4 stocks.
STOCK_FIELDS = tuple(f"F{i:04d}" for i in range(1, 20))

# config/arms/phoenix_tpe_gp.yaml, restricted to depth <= 2; differences are marked in
# vendor/config.py ("port:") and README.md.
DEFAULTS = {
    "run": {"name": "phoenix_tpe_gp", "seed": 423, "max_depth": 2, "cycles": 1},
    "data": {"fields": list(STOCK_FIELDS), "min_listing_observations": 5, "min_value_dollars": 20_000_000},
    "target": {"entry_lag": 0, "exit_lag": 1, "return_type": "simple"},
    "splits": {},
    "operators": {"windows": [5, 10, 15, 21, 40, 63, 126, 250], "max_node_count": 20},
    "scoring": {},
    "similarity": {"return_full_weight_below": 0.30, "max_return_correlation": 0.60,
                   "max_structural_similarity": 0.85},
    "pool": {"sizes": {0: 60, 1: 80, 2: 100}, "min_base_score": 0.0, "fill_with_accepted_fallback": True,
             "allow_underfilled_when_exhausted": True, "max_per_primary_field": 6,
             "max_per_binary_operator": 12, "allow_constraint_relaxation": True},
    "tpe": {"trials": {0: 500, 1: 600, 2: 700}, "max_trials": {0: 1000, 1: 1500, 2: 1500},
            "extension_batch_size": 100, "startup_trials": 80, "batch_size": 100,
            "sampler": "tpe", "stopping_mode": "adaptive"},
    "gp": {"enabled_from_depth": 1, "population_size": {1: 200, 2: 300}, "generations": {1: 10, 2: 15},
           "elite_fraction": 0.10, "crossover_probability": 0.55, "mutation_probability": 0.35,
           "reproduction_probability": 0.10, "tournament_size": 5, "patience": 10,
           "seed_selection": "diversified"},
    "runtime": {"dtype": "float64", "evaluation_backend": "auto", "cuda_device": "cuda", "cuda_batch_size": 100},
    "novelty": {"enabled": True, "tpe_random_probability": 0.05, "gp_random_immigrant_fraction": 0.05,
                "adaptive_exploration": True, "max_random_fraction": 0.25,
                "max_global_parents_per_depth": 0, "current_layer_search_novelty": True,
                "use_pool_archive": True},
    "submission": {"mode": "quality_diversity", "correlation_split": "validation",
                   "diversity_full_weight_below": 0.30, "correlation_hard_limit": 0.90,
                   "minimum_correlation_observations": 20, "selection_shortlist_multiplier": 5,
                   "max_proposals": 50},
}
VALIDATION_YEARS = 1     # Phoenix's arm config used 2 of a 15-year span; our mining period is 3-4 years


def nominal_evaluations(raw):
    """Baseline TPE trials + GP population x generations (the default run's size)."""
    depths = range(raw["run"]["max_depth"] + 1)
    tpe = sum(int(raw["tpe"]["trials"].get(d, 0)) for d in depths)
    gp = sum(int(raw["gp"]["population_size"].get(d, 0)) * int(raw["gp"]["generations"].get(d, 0))
             for d in depths if d >= raw["gp"]["enabled_from_depth"])
    return tpe + gp


def scale_to_budget(raw, budget):
    """Scale stage sizes so the baseline run evaluates about `budget` candidates.
    TPE trials scale linearly; GP population and generations (and, below the default
    size, layer pool sizes) scale with the square root."""
    raw = deepcopy(raw)
    s = budget / nominal_evaluations(raw)
    g = math.sqrt(s)
    tpe, gp, pool = raw["tpe"], raw["gp"], raw["pool"]
    tpe["trials"] = {d: max(10, round(v * s)) for d, v in tpe["trials"].items()}
    tpe["max_trials"] = {d: max(tpe["trials"][d], round(v * s)) for d, v in tpe["max_trials"].items()}
    tpe["startup_trials"] = max(5, min(tpe["startup_trials"], round(tpe["startup_trials"] * s),
                                       min(tpe["trials"].values())))
    tpe["extension_batch_size"] = max(10, round(tpe["extension_batch_size"] * min(1.0, s)))
    gp["population_size"] = {d: max(10, round(v * g)) for d, v in gp["population_size"].items()}
    gp["generations"] = {d: max(2, round(v * g)) for d, v in gp["generations"].items()}
    gp["patience"] = max(2, min(gp["patience"], max(gp["generations"].values())))
    if s < 1:
        pool["sizes"] = {d: max(8, round(v * g)) for d, v in pool["sizes"].items()}
    return raw


def _error(candidate, message):
    return EvaluationResult(
        candidate_id=candidate.candidate_id, status="error", sign=1, train=SplitMetrics(),
        validation=None, test=None, full=None, stability_score=-1., raw_quality_score=-1.,
        complexity_penalty=0., similarity_penalty=0., adjusted_score=-1., error_code=message,
        elapsed_seconds=0.,
    ), None


class PhoenixMiner(Miner):
    def __init__(self, verbose=True, target="pool_residual", seed=None, finalists="gate",
                 min_fitness=3.0, perm_gate=None, raw_target=0, **overrides):
        """perm_gate: Phoenix's own train pre-filter on the permutation z (default 3.5; on a rich
        pool it can leave layer 0 empty, see README). raw_target=1: search on r_res itself
        instead of r_res net of the pool. Both are numeric so `mine.py --param` can set them."""
        self.verbose = verbose
        self.target = "r_res" if raw_target else target   # "pool_residual" (default) or "r_res"
        # finalists: "gate" = every locally accepted candidate re-ranked by the gate's own
        # mining-period fitness (store.search_fitness) and picked greedily with |rho| < the
        # pool limit, as the GP miner does; "phoenix" = Phoenix's quality-diversity finalizer
        self.finalists, self.min_fitness = finalists, min_fitness
        self.overrides = overrides          # nested dict merged over DEFAULTS (for experiments)
        if seed is not None:                # `mine.py --param seed=N` (Phoenix keeps it at run.seed)
            self.overrides = _merge(deepcopy(self.overrides), {"run": {"seed": int(seed)}})
        if perm_gate is not None:
            self.overrides = _merge(deepcopy(self.overrides),
                                    {"scoring": {"quality_gates": {"min_perm_z": float(perm_gate), "min_distinct": 30}}})

    # ---------------------------------------------------------------- setup
    def config(self, store, budget=None):
        raw = _merge(deepcopy(DEFAULTS), self.overrides)
        if budget:
            raw = scale_to_budget(raw, int(budget))
        splits, mining = inner_splits(store, VALIDATION_YEARS)
        raw["data"].update(start_date=str(mining.start.date()), end_date=str(mining.end.date()))
        raw["splits"] = {"train": [str(splits["train"].start.date()), str(splits["train"].end.date())],
                         "validation": [str(splits["validation"].start.date()), str(splits["validation"].end.date())],
                         "test": None}
        self.nominal = nominal_evaluations(raw)
        return config_from_mapping(raw)

    @staticmethod
    def _device(config):
        if config.runtime.evaluation_backend == "cpu":
            return "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                return config.runtime.cuda_device
        except ImportError:
            pass
        if config.runtime.evaluation_backend == "cuda":
            raise RuntimeError("runtime.evaluation_backend=cuda but CUDA is unavailable")
        return "cpu"

    # ---------------------------------------------------------------- run
    def run(self, store, budget=None):
        t0 = time.time()
        console.VERBOSE = self.verbose
        config = self.config(store, budget)
        set_size_function(translate.formula_size)
        bundle = build_bundle(store, config.data.fields, VALIDATION_YEARS,
                              config.data.min_listing_observations, config.data.min_value_dollars,
                              target_mode=self.target)
        device = self._device(config)
        evaluator = TorchFactorEvaluator(bundle, config, device=device)
        cap_nodes, cap_window = store.policy.max_nodes, store.policy.max_window
        print(f"phoenix: device={device} fields={len(config.data.fields)} "
              f"inner train {config.splits.train[0]}..{config.splits.train[1]} "
              f"validation {config.splits.validation[0]}..{config.splits.validation[1]} "
              f"(mining period only) | nominal evaluations {self.nominal}", flush=True)

        # external archive = our stock pool (incl. the fixed effect F0099)
        archive = {}
        if config.novelty.use_pool_archive:
            pool_ids = store.pool("stock")
            for fid, (_metrics, series) in zip(pool_ids, evaluator.evaluate_values([store.get(f) for f in pool_ids])):
                archive[fid] = series

        def evaluate_chunk(chunk):
            try:
                return evaluator.evaluate_many(chunk)
            except RuntimeError as exc:                      # CUDA OOM: free caches, split the wave
                if "out of memory" not in str(exc).lower() or len(chunk) == 1:
                    raise
                evaluator.subtree_cache.clear()
                evaluator.torch.cuda.empty_cache()
                half = len(chunk) // 2
                return evaluate_chunk(chunk[:half]) + evaluate_chunk(chunk[half:])

        def evaluate_batch(candidates):
            out = [None] * len(candidates)
            todo = []
            for i, candidate in enumerate(candidates):
                try:
                    if candidate.node_count > cap_nodes:
                        out[i] = _error(candidate, f"node_cap:{candidate.node_count}>{cap_nodes}")
                    elif translate.max_window(candidate.scored_ast) > cap_window:
                        out[i] = _error(candidate, "window_cap")
                    else:
                        todo.append(i)
                except Exception as exc:                     # untranslatable tree
                    out[i] = _error(candidate, f"translation:{exc}")
            step = config.runtime.cuda_batch_size
            for start in range(0, len(todo), step):
                part = todo[start:start + step]
                for i, result in zip(part, evaluate_chunk([candidates[i] for i in part])):
                    out[i] = result
            return out

        engine = LayeredEngine(config, evaluate_batch, archive).run()
        cache, fitness = {}, {}
        if self.finalists == "gate":
            chosen = self._gate_finalists(engine, store, config.submission.max_proposals)
            selected = [cid for _, cid, _, _ in chosen]
            cache = {text: v for _, _, text, v in chosen}
            fitness = {cid: f for f, cid, _, _ in chosen}
        else:
            selected = engine.finalize_proposals()

        # translate, verify with our own evaluator, and describe
        proposals, seen = [], set()
        roots, rows = [], []
        for cid in selected:
            record = engine.records[cid]
            candidate, ev = record["candidate"], record["evaluation"]
            text = translate.to_formula(candidate.scored_ast)
            if text in seen:
                continue
            try:
                fx.parse(text)
                assert fx.size(text) <= cap_nodes and max(fx.windows(text), default=0) <= cap_window
                values = cache[text] if text in cache else store.compute(text)
            except Exception as exc:
                print(f"phoenix: dropped {text}: {exc}")
                continue
            seen.add(text)
            roots.append(candidate.scored_ast)
            rows.append(values)
            tr, va = ev.train, ev.validation
            proposals.append(dict(
                name=f"phx_L{candidate.layer}_{candidate.generator}_{cid[:8]}",
                formula=text,
                description=(f"Phoenix TPE-GP L{candidate.layer} ({candidate.generator}) "
                             f"{export_expression(candidate.scored_ast)}; sign {ev.sign:+d}; "
                             f"inner train IC {tr.ic_mean:.3f} ICIR {tr.icir:.2f} Sharpe {tr.sharpe_net:.2f} "
                             f"perm z {tr.perm_z:.1f}; inner validation IC {va.ic_mean:.3f} "
                             f"Sharpe {va.sharpe_net:.2f}; search fitness {record['optimization_score']:.4f}"
                             + (f"; gate fitness {fitness[cid]:.2f}" if cid in fitness else "")),
            ))
        # parity of the search evaluator with src/core/formula on the proposals: values, NaN
        # pattern, and the mining-period rank IC vs r_res (ties broken differently by ulp-level
        # rounding of window sums are the only known source of differences)
        if roots:
            got = evaluator.factor_values(roots).cpu().numpy()
            idx = bundle.target_return.index
            mining = store.mask["train"]
            worst, nan_bad, ic_gap = 0.0, 0.0, 0.0
            for k, values in enumerate(rows):
                ref_df = values.reindex(index=store.r.index, columns=store.sids)
                ref = ref_df.reindex(index=idx).to_numpy()
                a, b = np.isfinite(ref), np.isfinite(got[k])
                nan_bad = max(nan_bad, float((a != b).mean()))
                both = a & b
                if both.any():
                    worst = max(worst, float(np.abs(ref[both] - got[k][both]).max()
                                             / max(np.abs(ref[both]).max(), 1e-300)))
                mine = ref_df.copy()
                mine.loc[idx] = got[k]
                ic_ref = np.nanmean(store.ic_series(ref_df)[mining])
                ic_got = np.nanmean(store.ic_series(mine)[mining])
                ic_gap = max(ic_gap, abs(ic_ref - ic_got))
            print(f"phoenix: parity vs src/core/formula on {len(roots)} proposals: max rel value diff {worst:.1e}, "
                  f"max NaN-pattern mismatch {nan_bad:.4f}, max |mining-period IC diff| {ic_gap:.1e}")
        n_ok = sum(r["status"] == "accepted" for r in engine.records.values())
        n_err = sum(r["status"] == "error" for r in engine.records.values())
        # distinct formulas actually computed (size/window prechecks excluded): sets the gate's cut
        computed = {translate.to_formula(r["candidate"].scored_ast) for r in engine.records.values()
                    if not str(r["error_code"] or "").startswith(("node_cap", "window_cap", "translation"))}
        self.n_tried = len(computed)
        pools = {s["layer"]: s.get("selected") for s in engine.stats["stages"] if s["method"] == "select"}
        print(f"phoenix: target={self.target}; evaluated {len(engine.records)} candidates "
              f"({self.n_tried} distinct formulas computed, {n_ok} locally accepted, {n_err} errors "
              f"incl. size-cap refusals); layer pools {pools}; {len(proposals)} proposals, "
              f"{time.time() - t0:.0f}s", flush=True)
        self.engine = engine
        return proposals


    def _gate_finalists(self, engine, store, limit):
        """Locally accepted candidates ranked by store.search_fitness (mining period only; every
        one of them is already in n_tried), then picked greedily so |rho| < the pool limit."""
        p, t0 = store.policy, time.time()
        ids = [cid for cid, r in engine.records.items() if r["status"] == "accepted"]
        ids.sort(key=lambda c: float(engine.records[c]["optimization_score"]), reverse=True)
        scored, seen_text, seen_rank = [], set(), set()
        for cid in ids:
            try:
                text = translate.to_formula(engine.records[cid]["candidate"].scored_ast)
                canon = fx.canonical(text)
                if canon in seen_text:
                    continue
                seen_text.add(canon)
                if fx.size(text) > p.max_nodes or max(fx.windows(text), default=0) > p.max_window:
                    continue
                v = store.compute(text)
                if kind_of(v) != "stock":
                    continue
                rk = v.rank(axis=1)
                h = min(value_hash(rk), value_hash(-rk))   # same daily ranking up to sign
                if h in seen_rank:
                    continue
                seen_rank.add(h)
                f = store.search_fitness(canon, v)
            except Exception:
                continue
            if np.isfinite(f) and f >= self.min_fitness:
                scored.append((f, cid, text, v))
        scored.sort(key=lambda x: -x[0])
        chosen = []
        for item in scored:
            if len(chosen) >= limit:
                break
            if all(abs(store.correlation(item[3], c[3])) < p.corr_threshold for c in chosen):
                chosen.append(item)
        print(f"phoenix: gate finalists: {len(ids)} locally accepted, {len(seen_text)} distinct, "
              f"{len(scored)} with gate fitness >= {self.min_fitness}, {len(chosen)} decorrelated "
              f"({time.time() - t0:.0f}s)", flush=True)
        return chosen


MINERS = {"phoenix": PhoenixMiner}
