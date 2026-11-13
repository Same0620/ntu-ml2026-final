"""Phoenix layered TPE -> GP -> select engine (condensed from ultra_foundry
phoenix_tpe_gp/existing_engine.py + scheduler.py + core_searcher._methods_by_layer).

Kept (same rules, same order):
* Stage order per cycle: for each layer 0..max_depth: TPE (if trials > 0), GP (if
  depth >= gp.enabled_from_depth and generations > 0), select.
* Search objective of TPE and GP = Phoenix's train-only, gate-tiered search fitness
  times a return-diversity weight: max |corr| of the candidate's TRAIN long-short
  series with (a) the external archive, (b) the selected pools of lower layers, and
  (c) a quality-first set of current-layer representatives (insert / replace a
  weaker correlated one / replace the weakest at capacity), replayed in wave order.
* GP seeds = the stage's accepted TPE candidates, diversified by
  select_diverse_candidates on stage scores; previous same-layer pool for one-field
  mutations in later cycles.
* Select (non-terminal layers only): drop reservoir candidates whose VALIDATION
  long-short series correlates with the archive at >= max_return_correlation, then
  pool.select_layer (quality x diversity, field/operator caps, relaxed fill).
  The terminal layer bypasses selection.
* Finalization in "quality_diversity" mode: locally accepted candidates ranked by
  their correlation-free search fitness, greedily diversified on the validation
  long-short series (submission_queue.select_submission_batch) in shortlist chunks.

Port changes:
* Protocol/ports/budget/state-store/outbox plumbing removed: one in-process run,
  records in a dict, evaluation through a callable supplied by the adapter.
* The external ("global") archive is OUR factor pool (store.pool("stock"), incl. the
  fixed effect F0099); its correlation is restored in the search objective (Ultra had
  zeroed it because Central owned that archive) and is passed to the finalizer as
  archive_max_correlation (Ultra passed 0 and let Central check it).
* Later cycles offset the TPE/GP seeds by the cycle number (Phoenix reused the seed).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import MiningConfig
from .console import elapsed_text, phoenix_log
from .evaluation import EvaluationResult, raw_search_fitness, search_fitness, training_gate_error
from .expression import FactorCandidate, export_expression
from .gp import run_gp
from .pool import FactorPoolEntry, PoolSnapshot, return_diversity_weight, select_layer
from .search_diversity import select_diverse_candidates
from .submission_queue import QueueCandidate, select_submission_batch
from .tpe import run_tpe


def methods_by_layer(config: MiningConfig) -> dict[int, tuple[str, ...]]:
    """core_searcher._methods_by_layer"""
    output = {}
    for depth in range(config.run.max_depth + 1):
        methods = []
        if int(config.tpe.trials.get(depth, 0)) > 0:
            methods.append("tpe")
        if depth >= config.gp.enabled_from_depth and int(config.gp.generations.get(depth, 0)) > 0:
            methods.append("gp")
        if not methods:
            raise ValueError(f"layer {depth} has no enabled TPE or GP method")
        output[depth] = tuple(methods)
    return output


def _standardize(series, minimum_observations=20):
    if series is None:
        return None
    values = np.asarray(series, dtype=float).copy()
    if len(values) < minimum_observations or not np.isfinite(values).all():
        return None
    values -= values.mean()
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return values / norm


def abs_correlation_matrix(left, right, minimum_observations=20):
    """|corr| between two lists of aligned series; unmeasurable pairs count as 1 (Phoenix)."""
    matrix = np.ones((len(left), len(right)), dtype=float)
    if not len(left) or not len(right):
        return matrix
    a = [_standardize(s, minimum_observations) for s in left]
    b = [_standardize(s, minimum_observations) for s in right]
    ia = [i for i, v in enumerate(a) if v is not None]
    ib = [j for j, v in enumerate(b) if v is not None]
    if ia and ib:
        values = np.minimum(1., np.abs(np.stack([a[i] for i in ia]) @ np.stack([b[j] for j in ib]).T))
        matrix[np.ix_(ia, ib)] = values
    return matrix


class LayeredEngine:
    def __init__(self, config: MiningConfig,
                 evaluate_batch: Callable[[Sequence[FactorCandidate]], list],
                 archive_returns: Mapping[str, Mapping[str, pd.Series]] | None = None):
        config.validate()
        self.config = config
        self.evaluate_batch = evaluate_batch
        self.archive = dict(archive_returns or {}) if config.novelty.use_pool_archive else {}
        self.records: dict[str, dict[str, Any]] = {}
        self.queue: list[str] = []
        self.layers = {depth: {"selected": (), "reservoir": ()} for depth in range(config.run.max_depth + 1)}
        self.tpe_candidate_ids: dict[str, tuple[str, ...]] = {}
        self.search_novelty: dict[str, dict[str, Any]] = {}
        self.cycle = 0
        self.stats: dict[str, Any] = {"evaluated": 0, "stages": []}

    # ------------------------------------------------------------------ records
    def _record(self, candidate: FactorCandidate, evaluation: EvaluationResult, returns):
        record = {
            "candidate": candidate, "evaluation": evaluation, "status": evaluation.status,
            "returns": returns, "error_code": evaluation.error_code,
        }
        record["raw_search_fitness"] = raw_search_fitness(evaluation, self.config)
        record["base_search_fitness"] = search_fitness(evaluation, self.config)
        record["optimization_score"] = record["base_search_fitness"]
        self.records[candidate.candidate_id] = record

    def _usable(self, candidate_id):
        record = self.records.get(candidate_id)
        return record is not None and record["status"] != "error" and record["returns"] is not None

    def _series(self, candidate_id, split):
        if candidate_id in self.records:
            returns = self.records[candidate_id]["returns"]
        else:
            returns = self.archive.get(candidate_id)
        return None if returns is None else returns.get(split)

    def _corr(self, candidate_ids, reference_ids, split):
        minimum = self.config.submission.minimum_correlation_observations
        return abs_correlation_matrix([self._series(c, split) for c in candidate_ids],
                                      [self._series(r, split) for r in reference_ids], minimum)

    @staticmethod
    def _maxima(candidate_ids, reference_ids, matrix):
        maxima = {cid: 0.0 for cid in candidate_ids}
        nearest = {cid: None for cid in candidate_ids}
        if not reference_ids:
            return maxima, nearest
        for row, cid in enumerate(candidate_ids):
            column = int(np.argmax(matrix[row]))
            maxima[cid], nearest[cid] = float(matrix[row, column]), reference_ids[column]
        return maxima, nearest

    def _stage_key(self, depth):
        return f"{self.cycle}:{depth}"

    def _novelty_stage(self, depth):
        return self.search_novelty.setdefault(self._stage_key(depth),
                                              {"scores": {}, "details": {}, "representative_ids": []})

    # ------------------------------------------------------------------ objective
    def _score_search_candidates(self, candidates, depth):
        """The standalone quality x training-return novelty objective."""
        candidates = tuple({c.candidate_id: c for c in candidates}.values())
        stage = self._novelty_stage(depth)
        unscored = tuple(c for c in candidates if c.candidate_id not in stage["scores"])
        if not unscored:
            return
        candidate_ids = tuple(c.candidate_id for c in unscored)
        base_scores = {cid: float(self.records[cid]["base_search_fitness"]) for cid in candidate_ids}
        if not self.config.novelty.enabled:
            for cid in candidate_ids:
                stage["scores"][cid] = base_scores[cid]
                stage["details"][cid] = {"base_search_fitness": base_scores[cid]}
            return
        active_ids = tuple(cid for cid in candidate_ids
                           if base_scores[cid] > 0 and self._usable(cid))
        # port: the external archive (our pool) on the train split
        archive_ids = tuple(self.archive)
        global_max = {cid: 0.0 for cid in candidate_ids}
        global_nearest = {cid: None for cid in candidate_ids}
        if active_ids and archive_ids:
            values, nearest = self._maxima(active_ids, archive_ids, self._corr(active_ids, archive_ids, "train"))
            global_max.update(values)
            global_nearest.update(nearest)
        lower_ids = tuple(dict.fromkeys(
            cid for layer_depth, layer in sorted(self.layers.items()) if layer_depth < depth
            for cid in layer["selected"] if self._usable(cid)))
        local_max = {cid: 0.0 for cid in candidate_ids}
        local_nearest = {cid: None for cid in candidate_ids}
        if active_ids and lower_ids:
            values, nearest = self._maxima(active_ids, lower_ids, self._corr(active_ids, lower_ids, "train"))
            local_max.update(values)
            local_nearest.update(nearest)
        representatives = [cid for cid in stage["representative_ids"] if self._usable(cid)]
        current_enabled = self.config.novelty.current_layer_search_novelty
        current_columns = tuple(dict.fromkeys((*representatives, *active_ids)))
        current_matrix = (self._corr(active_ids, current_columns, "train")
                          if active_ids and current_enabled else np.empty((len(active_ids), 0)))
        row_by_id = {cid: row for row, cid in enumerate(active_ids)}
        column_by_id = {cid: column for column, cid in enumerate(current_columns)}
        reject = float(self.config.similarity.max_return_correlation)
        max_size = max(0, int(self.config.pool.sizes.get(depth, 0)))

        # Replay the synchronous wave in search order (provisional reference semantics).
        for cid in candidate_ids:
            base_score = base_scores[cid]
            current_correlation = current_raw = 0.0
            current_nearest = None
            action = "ineligible"
            replaced: tuple[str, ...] = ()
            admitted = False
            if cid in row_by_id and current_enabled:
                row = row_by_id[cid]
                correlations = {ref: float(current_matrix[row, column_by_id[ref]]) for ref in representatives}
                if correlations:
                    current_raw = max(correlations.values())
                conflicts = tuple(ref for ref, corr in correlations.items() if corr >= reject)
                eligible = (base_score > 0 and local_max[cid] < reject and global_max[cid] < reject)
                if not eligible:
                    action = "ineligible"
                elif conflicts and all(base_score > float(self.records[ref]["base_search_fitness"])
                                       for ref in conflicts):
                    replaced, action, admitted = conflicts, "replace_correlated", True
                elif conflicts:
                    action = "reject_correlated"
                elif len(representatives) < max_size:
                    action, admitted = "insert", True
                elif representatives:
                    weakest = min(representatives, key=lambda ref: float(self.records[ref]["base_search_fitness"]))
                    if base_score > float(self.records[weakest]["base_search_fitness"]):
                        replaced, action, admitted = (weakest,), "replace_capacity", True
                    else:
                        action = "reject_capacity"
                if admitted:
                    removed = set(replaced)
                    representatives = [ref for ref in representatives if ref not in removed]
                    survivors = {ref: corr for ref, corr in correlations.items() if ref not in removed}
                    if survivors:
                        current_nearest = max(survivors, key=survivors.get)
                        current_correlation = survivors[current_nearest]
                    representatives.append(cid)
                elif correlations:
                    current_nearest = max(correlations, key=correlations.get)
                    current_correlation = correlations[current_nearest]
            elif not current_enabled:
                action = "disabled"
            static_correlation = max(global_max[cid], local_max[cid])
            if current_correlation > static_correlation:
                correlation, source, nearest_id = current_correlation, "current_layer", current_nearest
            elif global_max[cid] >= local_max[cid]:
                correlation, source, nearest_id = global_max[cid], "global", global_nearest[cid]
            else:
                correlation, source, nearest_id = local_max[cid], "local", local_nearest[cid]
            weight = return_diversity_weight(correlation, self.config)
            stage["scores"][cid] = float(base_score * weight if base_score > 0 else base_score)
            stage["details"][cid] = {
                "base_search_fitness": base_score,
                "train_global_correlation": global_max[cid],
                "train_global_novelty_weight": return_diversity_weight(global_max[cid], self.config),
                "train_local_pool_correlation": local_max[cid],
                "train_reference_correlation": correlation,
                "train_reference_novelty_weight": weight,
                "closest_reference_source": source if nearest_id is not None else None,
                "closest_reference_id": nearest_id,
                "train_current_layer_correlation": current_correlation,
                "train_current_layer_raw_correlation": current_raw,
                "train_current_layer_action": action,
            }
        stage["representative_ids"] = representatives

    def _evaluate(self, candidates, depth):
        candidates = tuple(candidates)
        missing = tuple({c.candidate_id: c for c in candidates
                         if c.candidate_id not in self.records}.values())
        if missing:
            results = self.evaluate_batch(missing)
            for candidate, (evaluation, returns) in zip(missing, results):
                self._record(candidate, evaluation, returns)
                if evaluation.status != "error":
                    self.queue.append(candidate.candidate_id)
            self.stats["evaluated"] += len(missing)
        self._score_search_candidates(candidates, depth)
        stage = self._novelty_stage(depth)
        return tuple(float(stage["scores"][c.candidate_id]) for c in candidates)

    def _evaluation_info(self, candidate_id, depth):
        record = self.records[candidate_id]
        evaluation = record["evaluation"]
        details = dict(self._novelty_stage(depth)["details"].get(candidate_id, {}))
        train_error = ("evaluation_error" if evaluation.status == "error"
                       else training_gate_error(evaluation.train, self.config))
        output = {
            "local_status": record["status"],
            "local_error": record["error_code"],
            "local_adjusted_score": float(evaluation.adjusted_score),
            "raw_search_fitness": record["raw_search_fitness"],
            "base_search_fitness": record["base_search_fitness"],
            "train_search_valid": train_error is None,
            "train_search_error": train_error,
        }
        output.update(details)
        return output

    def _pool_snapshot(self, before_depth=None, allowed=None):
        layers = {}
        for depth, layer in self.layers.items():
            if before_depth is not None and depth >= before_depth:
                continue
            entries = []
            for rank, cid in enumerate(layer["selected"], start=1):
                if allowed is not None and cid not in allowed:
                    continue
                record = self.records[cid]
                entries.append(FactorPoolEntry(candidate=record["candidate"], evaluation=record["evaluation"],
                                               layer=depth, selected_rank=rank,
                                               max_similarity_to_pool=0.0, max_similarity_to_layer=0.0))
            layers[depth] = tuple(entries)
        return PoolSnapshot(layers)

    def _returns(self, candidate_ids):
        return {cid: self.records[cid]["returns"] for cid in candidate_ids}

    # ------------------------------------------------------------------ stages
    def _run_tpe(self, depth):
        pool = self._pool_snapshot(before_depth=depth)

        def evaluation_info(candidate):
            self._score_search_candidates((candidate,), depth)
            return self._evaluation_info(candidate.candidate_id, depth)

        result = run_tpe(
            depth, pool, self.config, batch_objective=lambda cs: self._evaluate(cs, depth),
            evaluation_info=evaluation_info,
            required_good_candidates=int(self.config.pool.sizes.get(depth, 0)),
            seed_offset=self.cycle,
        )
        all_ids = tuple(c.candidate_id for c in result.candidates if self._usable(c.candidate_id))
        self.tpe_candidate_ids[self._stage_key(depth)] = all_ids
        layer = self.layers[depth]
        layer["reservoir"] = tuple(dict.fromkeys((*layer["reservoir"], *all_ids)))
        return {"method": "tpe", "layer": depth, "trials_finished": result.trials_finished,
                "trials_complete": result.trials_complete, "trials_pruned": result.trials_pruned,
                "accepted": result.accepted_candidates, "stop_reason": result.stop_reason}

    def _gp_seeds(self, depth):
        ids = self.tpe_candidate_ids.get(self._stage_key(depth), ())
        candidates = tuple(self.records[cid]["candidate"] for cid in ids
                           if self._usable(cid) and self.records[cid]["status"] == "accepted")
        if not candidates:
            return ()
        stage = self._novelty_stage(depth)
        size = int(self.config.gp.population_size.get(depth, 0))
        fraction = float(self.config.gp.initialization.get("from_tpe", 0.35))
        target = min(len(candidates), int(round(size * fraction)))
        if target <= 0:
            return ()
        if self.config.gp.seed_selection != "diversified":
            return tuple(sorted(candidates, key=lambda c: float(stage["scores"][c.candidate_id]),
                                reverse=True)[:target])
        returns = self._returns(tuple(c.candidate_id for c in candidates))
        return select_diverse_candidates(candidates, lambda c: float(stage["scores"][c.candidate_id]),
                                         returns, self.config, target).selected

    def _run_gp(self, depth):
        pool = self._pool_snapshot(before_depth=depth)
        seeds = self._gp_seeds(depth)
        previous_same_layer = tuple(self.records[cid]["candidate"] for cid in self.layers[depth]["selected"]
                                    if cid in self.records)
        result = run_gp(depth, pool, seeds, self.config, batch_fitness=lambda cs: self._evaluate(cs, depth),
                        previous_same_layer=previous_same_layer, seed_offset=self.cycle)
        all_ids = tuple(c.candidate_id for c in result.candidates if self._usable(c.candidate_id))
        layer = self.layers[depth]
        layer["reservoir"] = tuple(dict.fromkeys((*layer["reservoir"], *all_ids)))
        return {"method": "gp", "layer": depth, "generations_run": result.generations_run,
                "invalid_offspring": result.invalid_offspring, "duplicate_offspring": result.duplicate_offspring,
                "seeds": len(seeds)}

    def _select(self, depth):
        terminal_depth = max(self.layers)
        if depth == terminal_depth:
            released = len(self.layers[depth]["reservoir"])
            self.layers[depth] = {"selected": (), "reservoir": ()}
            return {"method": "select", "layer": depth, "terminal_selection_bypassed": True,
                    "terminal_reservoir_released": released}
        reservoir = self.layers[depth]["reservoir"]
        candidate_ids = tuple(cid for cid in reservoir if self._usable(cid))
        # archive check at the layer boundary (validation split)
        archive_ids = tuple(self.archive)
        global_limit = float(self.config.similarity.max_return_correlation)
        rejected = {}
        if candidate_ids and archive_ids:
            maxima, nearest = self._maxima(candidate_ids, archive_ids,
                                           self._corr(candidate_ids, archive_ids, "validation"))
            rejected = {cid: nearest[cid] for cid in candidate_ids if maxima[cid] >= global_limit}
        candidate_ids = tuple(cid for cid in candidate_ids if cid not in rejected)
        candidates = tuple(self.records[cid]["candidate"] for cid in candidate_ids)
        evaluations = tuple(self.records[cid]["evaluation"] for cid in candidate_ids)
        usable = {cid for depth_, layer in self.layers.items() for cid in (*layer["selected"], *layer["reservoir"])
                  if self._usable(cid)}
        previous = self._pool_snapshot(before_depth=depth, allowed=usable)
        returns = self._returns(tuple(dict.fromkeys((*candidate_ids, *(e.candidate.candidate_id for e in previous.cumulative)))))
        started = time.perf_counter()
        selected = select_layer(candidates, evaluations, returns, previous, depth, self.config,
                                global_archive_hashes=frozenset(), use_return_similarity=True)
        ids = tuple(entry.candidate.candidate_id for entry in selected)
        self.layers[depth] = {"selected": ids, "reservoir": ids}
        phoenix_log("SELECT", f"L{depth} pool | selected={len(ids)}/{self.config.pool.sizes.get(depth, 0)}"
                              f" | reservoir={len(reservoir)} | archive_rejected={len(rejected)}"
                              f" | elapsed={elapsed_text(time.perf_counter() - started)}")
        return {"method": "select", "layer": depth, "selected": len(ids),
                "target": int(self.config.pool.sizes.get(depth, 0)), "archive_rejected": len(rejected)}

    def run(self):
        stages = []
        for depth, methods in methods_by_layer(self.config).items():
            stages.extend((depth, method) for method in methods)
            stages.append((depth, "select"))
        for cycle in range(self.config.run.cycles):
            self.cycle = cycle
            for depth, method in stages:
                started = time.perf_counter()
                stat = (self._run_tpe(depth) if method == "tpe" else
                        self._run_gp(depth) if method == "gp" else self._select(depth))
                stat.update(cycle=cycle, seconds=round(time.perf_counter() - started, 1),
                            evaluated_total=self.stats["evaluated"])
                self.stats["stages"].append(stat)
                phoenix_log("STAGE", " | ".join(f"{k}={v}" for k, v in stat.items()))
        return self

    # ------------------------------------------------------------------ proposals
    def finalize_proposals(self, limit=None):
        """Choose the outgoing top-K (existing_engine.finalize_proposals)."""
        sub = self.config.submission
        limit = sub.max_proposals if limit is None else int(limit)
        split, minimum = sub.correlation_split, sub.minimum_correlation_observations
        seen_hashes: set[str] = set()
        eligible: list[str] = []
        for cid in dict.fromkeys(self.queue):
            record = self.records.get(cid)
            if record is None or record["status"] == "error":
                continue
            if sub.mode != "central_authoritative" and record["status"] != "accepted":
                continue
            if record["candidate"].canonical_hash in seen_hashes:
                continue
            if not np.isfinite(float(record["optimization_score"])):
                continue
            eligible.append(cid)
            seen_hashes.add(record["candidate"].canonical_hash)
        ranked = sorted(eligible, key=lambda cid: float(self.records[cid]["optimization_score"]), reverse=True)
        if sub.mode == "central_authoritative":
            return ranked
        archive_ids = tuple(self.archive)
        chunk_size = max(1, limit * sub.selection_shortlist_multiplier)
        selected: list[str] = []
        cursor = 0
        while limit > 0 and cursor < len(ranked) and len(selected) < limit:
            chunk = [cid for cid in ranked[cursor:cursor + chunk_size]
                     if _standardize(self._series(cid, split), minimum) is not None]
            cursor += chunk_size
            if not chunk:
                continue
            reference_ids = tuple(selected)
            reference_max = {cid: 0.0 for cid in chunk}
            if reference_ids:
                values, _ = self._maxima(chunk, reference_ids, self._corr(chunk, reference_ids, split))
                reference_max.update(values)
            archive_max = {cid: 0.0 for cid in chunk}
            archive_nearest = {cid: None for cid in chunk}
            if archive_ids:
                values, nearest = self._maxima(chunk, archive_ids, self._corr(chunk, archive_ids, split))
                archive_max.update(values)
                archive_nearest.update(nearest)
            selectable = [cid for cid in chunk if reference_max[cid] < sub.correlation_hard_limit]
            matrix = self._corr(selectable, selectable, split)
            np.fill_diagonal(matrix, 1.0)
            selection = select_submission_batch(
                tuple(QueueCandidate(candidate_id=cid,
                                     quality=float(self.records[cid]["optimization_score"]),
                                     archive_max_correlation=archive_max[cid],
                                     nearest_archive_candidate_id=archive_nearest[cid],
                                     initial_max_correlation=reference_max[cid])
                      for cid in selectable),
                matrix, limit=limit - len(selected),
                full_weight_below=sub.diversity_full_weight_below, hard_limit=sub.correlation_hard_limit,
            )
            selected.extend(selection.selected_candidate_ids)
        phoenix_log("SUBMIT", f"selected | count={len(selected)} | eligible={len(ranked)}")
        return selected

    def describe(self, candidate_id):
        record = self.records[candidate_id]
        return export_expression(record["candidate"].scored_ast)
