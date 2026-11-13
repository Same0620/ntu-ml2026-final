"""Phoenix layer-pool selection (vendored from ultra_foundry phoenix_tpe_gp/mining/pool.py).

Unchanged algorithm. Port change: a numpy fast path in return_similarity.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping
import numpy as np
import pandas as pd

from .config import MiningConfig
from .diagnostics import numeric_summary
from .evaluation import EvaluationResult
from .expression import (BinaryNode, DataFieldNode, FactorCandidate, TimeSeriesNode,
                         fields_used, walk)


@dataclass(frozen=True)
class FactorPoolEntry:
    candidate: FactorCandidate
    evaluation: EvaluationResult
    layer: int
    selected_rank: int
    max_similarity_to_pool: float
    max_similarity_to_layer: float
    global_max_correlation: float = 0.
    novelty_weight: float = 1.
    novelty_adjusted_score: float | None = None


@dataclass(frozen=True)
class PoolSnapshot:
    exact_layers: Mapping[int, tuple[FactorPoolEntry, ...]]

    @property
    def cumulative(self) -> tuple[FactorPoolEntry, ...]:
        return tuple(entry for depth in sorted(self.exact_layers) for entry in self.exact_layers[depth])

    def exact(self, depth: int) -> tuple[FactorPoolEntry, ...]:
        return self.exact_layers.get(depth, ())


def _features(candidate: FactorCandidate) -> Counter[str]:
    features: Counter[str] = Counter()
    for node in walk(candidate.core_ast):
        if isinstance(node, DataFieldNode): features[f"field:{node.field}"] += 2.0
        else: features[f"op:{node.operator}"] += 1.0
        if isinstance(node, TimeSeriesNode): features[f"window:{node.window}"] += .5
        if isinstance(node, BinaryNode):
            features[f"edge:{node.operator}>{type(node.left).__name__}"] += 1.5
            features[f"edge:{node.operator}>{type(node.right).__name__}"] += 1.5
    return features


def structural_similarity(left: FactorCandidate, right: FactorCandidate) -> float:
    a, b = _features(left), _features(right)
    keys = set(a) | set(b)
    union = sum(max(a[k], b[k]) for k in keys)
    return float(sum(min(a[k], b[k]) for k in keys) / union) if union else 1.0


def return_similarity(left: pd.Series, right: pd.Series) -> float:
    # port: numpy fast path for series on the same index (same result as below)
    if left is not None and right is not None and left.index.equals(right.index):
        a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 20:
            return np.nan
        a, b = a[ok], b[ok]
        if a.std(ddof=1) <= 1e-12 or b.std(ddof=1) <= 1e-12:
            return np.nan
        return abs(float(np.corrcoef(a, b)[0, 1]))
    joined = pd.concat([left, right], axis=1).dropna()
    if len(joined) < 20:
        return np.nan
    left_values = joined.iloc[:, 0]
    right_values = joined.iloc[:, 1]
    # pandas Series.corr delegates to numpy.corrcoef, which emits divide
    # warnings for constant series. Correlation is undefined in that case.
    if left_values.std(ddof=1) <= 1e-12 or right_values.std(ddof=1) <= 1e-12:
        return np.nan
    return abs(float(left_values.corr(right_values)))


def similarity_components(a: FactorCandidate, b: FactorCandidate, a_ret: pd.Series, b_ret: pd.Series,
                          fallback_a: pd.Series | None = None,
                          fallback_b: pd.Series | None = None) -> tuple[float, float, float]:
    corr = return_similarity(a_ret, b_ret)
    if not np.isfinite(corr) and fallback_a is not None and fallback_b is not None:
        corr = return_similarity(fallback_a, fallback_b)
    # Missing/constant return series cannot demonstrate uniqueness, so treat
    # them conservatively instead of admitting an unmeasurable pair.
    if not np.isfinite(corr):
        corr = 1.0
    structural = structural_similarity(a, b)
    combined = .8 * corr + .2 * structural
    return corr, structural, combined


def combined_similarity(a: FactorCandidate, b: FactorCandidate, a_ret: pd.Series, b_ret: pd.Series,
                        fallback_a: pd.Series | None = None, fallback_b: pd.Series | None = None) -> float:
    return similarity_components(a, b, a_ret, b_ret, fallback_a, fallback_b)[2]


def return_diversity_weight(correlation: float, config: MiningConfig) -> float:
    """Map return correlation to [0, 1]; hard-threshold pairs receive zero."""
    full = config.similarity.return_full_weight_below
    reject = config.similarity.max_return_correlation
    if correlation <= full:
        return 1.0
    if correlation >= reject:
        return 0.0
    return float((reject - correlation) / (reject - full))


def select_layer(candidates: Iterable[FactorCandidate], evaluations: Iterable[EvaluationResult],
                 returns: Mapping[str, Mapping[str, pd.Series]], previous: PoolSnapshot,
                 target_depth: int, config: MiningConfig,
                 event_logger: Callable[[str, dict], None] | None = None,
                 global_correlations: Mapping[str, float] | None = None,
                 global_archive_hashes: frozenset[str] = frozenset(),
                 allow_mixed_depth: bool = False,
                 use_return_similarity: bool = True) -> tuple[FactorPoolEntry, ...]:
    """Select one persisted pool.

    The default requires candidates whose interaction depth equals
    ``target_depth``. Callers may pass ``allow_mixed_depth=True`` to select
    across every interaction depth while storing one logical pool.
    """
    candidates = tuple(candidates)
    evaluations = tuple(evaluations)
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    required_depth = None if allow_mixed_depth else target_depth
    correct_depth = [
        evaluation for evaluation in evaluations
        if required_depth is None
        or by_id[evaluation.candidate_id].depth == required_depth
    ]
    locally_accepted = [e for e in correct_depth if e.status == "accepted"]
    positive = [
        e for e in locally_accepted
        if e.adjusted_score > config.pool.min_base_score
    ]
    eligible = (
        list(locally_accepted)
        if config.pool.fill_with_accepted_fallback else list(positive)
    )
    eligible.sort(key=lambda e: e.adjusted_score, reverse=True)
    fill_eligible = tuple(eligible)
    target_size = config.pool.sizes.get(target_depth, 0)
    selected: list[FactorPoolEntry] = []
    field_counts: Counter[str] = Counter(); operator_counts: Counter[str] = Counter()
    global_correlations = global_correlations or {}
    previous_entries = previous.cumulative

    if event_logger is not None:
        event_logger("pool_start", {
            "depth": target_depth,
            "candidate_depth": required_depth,
            "generated": len(candidates),
            "unique_generated": len({candidate.canonical_hash for candidate in candidates}),
            "correct_depth": len(correct_depth),
            "local_accepted": len(locally_accepted),
            "positive_base_score": len(positive),
            "accepted_base_score_fallback": len(eligible) - len(positive),
            "rejected_nonpositive_base_score": len(locally_accepted) - len(eligible),
            "accepted_fallback_enabled": config.pool.fill_with_accepted_fallback,
            "target_size": target_size,
            "base_score_summary": numeric_summary(e.adjusted_score for e in locally_accepted),
        })

    def similarities(candidate, entries, split):
        values = []
        for entry in entries:
            if use_return_similarity:
                values.append(similarity_components(
                    candidate, entry.candidate,
                    returns[candidate.candidate_id][split],
                    returns[entry.candidate.candidate_id][split],
                    returns[candidate.candidate_id].get("train"),
                    returns[entry.candidate.candidate_id].get("train"),
                ))
            else:
                structural = structural_similarity(candidate, entry.candidate)
                values.append((0., structural, structural))
        return values

    def maxima(values):
        if not values:
            return 0., 0., 0.
        return tuple(max(item[index] for item in values) for index in range(3))

    # Similarity to the previous cumulative pool never changes during this
    # layer, so compute it at most once per candidate. Similarity to the new
    # layer is maintained incrementally: after selecting one factor, compare
    # each survivor only with that new factor and update its running maxima.
    # This avoids recomputing every candidate-versus-every-selected pair on
    # every greedy round.
    pool_maxima: dict[str, tuple[float, float, float]] = {}
    layer_maxima: dict[str, tuple[float, float, float]] = {
        evaluation.candidate_id: (0., 0., 0.) for evaluation in eligible
    }
    candidate_metadata: dict[str, tuple[str, str]] = {}

    def metadata(candidate: FactorCandidate) -> tuple[str, str]:
        cached = candidate_metadata.get(candidate.candidate_id)
        if cached is not None:
            return cached
        used_fields = fields_used(candidate.core_ast)
        primary = used_fields[0] if used_fields else ""
        binary = next(
            (node.operator for node in walk(candidate.core_ast)
             if isinstance(node, BinaryNode)),
            "",
        )
        value = (primary, binary)
        candidate_metadata[candidate.candidate_id] = value
        return value

    def previous_maxima(candidate: FactorCandidate) -> tuple[float, float, float]:
        cached = pool_maxima.get(candidate.candidate_id)
        if cached is not None:
            return cached
        value = maxima(similarities(candidate, previous_entries, "train"))
        pool_maxima[candidate.candidate_id] = value
        return value

    while eligible and len(selected) < target_size:
        remaining_before_selection = len(eligible)
        ranked = []
        rejection_counts: Counter[str] = Counter()
        round_correlations = []
        round_structural = []
        round_weights = []
        global_correlated_candidates = 0
        for evaluation in eligible:
            candidate = by_id[evaluation.candidate_id]
            if candidate.canonical_hash in global_archive_hashes:
                rejection_counts["global_exact_duplicate"] += 1
                continue
            global_correlation = float(global_correlations.get(candidate.candidate_id, 0.))
            if (config.novelty.enabled and
                    global_correlation >= config.similarity.max_return_correlation):
                # Global saturation must not make the local layer impossible.
                # These candidates receive zero novelty weight and rank behind
                # every globally novel candidate, but remain as a fallback.
                # GlobalFactorArchive.admit remains the hard admission and
                # Sharpe-replacement boundary after local selection.
                global_correlated_candidates += 1
            primary, binary = metadata(candidate)
            if field_counts[primary] >= config.pool.max_per_primary_field:
                rejection_counts["primary_field_cap"] += 1
                continue
            if binary and operator_counts[binary] >= config.pool.max_per_binary_operator:
                rejection_counts["binary_operator_cap"] += 1
                continue
            layer_return, layer_structural, layer_sim = layer_maxima[
                candidate.candidate_id
            ]
            pool_return, pool_structural, pool_sim = previous_maxima(candidate)
            max_return = max(layer_return, pool_return)
            max_structural = max(layer_structural, pool_structural)
            round_correlations.append(max_return)
            round_structural.append(max_structural)
            if max_return >= config.similarity.max_return_correlation:
                rejection_counts["return_correlation"] += 1
                continue
            if max_structural >= config.similarity.max_structural_similarity:
                rejection_counts["structural_similarity"] += 1
                continue
            diversity_weight = return_diversity_weight(max_return, config)
            novelty_weight = (
                return_diversity_weight(global_correlation, config)
                if config.novelty.enabled else 1.
            )
            round_weights.append(diversity_weight)
            preferred = evaluation.adjusted_score > config.pool.min_base_score
            selection_score = (
                evaluation.adjusted_score * diversity_weight * novelty_weight
                if preferred else evaluation.adjusted_score
            )
            ranked.append((preferred, selection_score, evaluation, candidate, pool_sim, layer_sim,
                           primary, binary, max_return, max_structural, diversity_weight,
                           global_correlation, novelty_weight))
        if not ranked:
            if event_logger is not None:
                event_logger("pool_round", {
                    "depth": target_depth, "round": len(selected) + 1,
                    "remaining": remaining_before_selection, "ranked": 0,
                    "remaining_after_pruning": 0,
                    "pruned_this_round": sum(rejection_counts.values()),
                    "selected_candidate_id": None,
                    "rejections": dict(rejection_counts),
                    "return_correlation_summary": numeric_summary(round_correlations),
                    "structural_similarity_summary": numeric_summary(round_structural),
                    "diversity_weight_summary": numeric_summary(round_weights),
                    "global_correlated_candidates": global_correlated_candidates,
                })
            break
        (preferred, selection_score, evaluation, candidate, pool_sim, layer_sim, primary,
         binary, max_return, max_structural, diversity_weight,
         global_correlation, novelty_weight) = max(
            ranked, key=lambda x: (x[0], x[1], x[12], x[10]),
        )
        selected.append(FactorPoolEntry(
            candidate, evaluation, target_depth, len(selected) + 1, pool_sim, layer_sim,
            global_correlation, novelty_weight, evaluation.adjusted_score * novelty_weight,
        ))
        field_counts[primary] += 1
        if binary: operator_counts[binary] += 1

        # Every hard rejection above is monotone: exact duplicates never
        # change, concentration counts only increase, and maximum return or
        # structural similarity can only stay unchanged or increase as the
        # selected layer grows. Therefore rejected candidates can never become
        # feasible in a later round and are discarded permanently. Only the
        # candidates that ranked this round need one new pairwise comparison.
        survivors = [
            (ranked_item[2], ranked_item[3]) for ranked_item in ranked
            if ranked_item[3].candidate_id != candidate.candidate_id
        ]
        eligible = [survivor_evaluation for survivor_evaluation, _ in survivors]
        if len(selected) < target_size:
            for _, survivor in survivors:
                new_similarity = similarity_components(
                    survivor, candidate,
                    returns[survivor.candidate_id]["validation"],
                    returns[candidate.candidate_id]["validation"],
                    returns[survivor.candidate_id].get("train"),
                    returns[candidate.candidate_id].get("train"),
                )
                old_similarity = layer_maxima[survivor.candidate_id]
                layer_maxima[survivor.candidate_id] = tuple(
                    max(old_similarity[index], new_similarity[index])
                    for index in range(3)
                )
        if event_logger is not None:
            event_logger("pool_round", {
                "depth": target_depth, "round": len(selected),
                "remaining_before_selection": remaining_before_selection,
                "remaining_after_selection": len(eligible),
                "pruned_this_round": sum(rejection_counts.values()),
                "ranked": len(ranked),
                "selected_candidate_id": candidate.candidate_id,
                "base_score": evaluation.adjusted_score,
                "accepted_score_fallback": not preferred,
                "selection_score": selection_score,
                "max_return_correlation": max_return,
                "max_structural_similarity": max_structural,
                "diversity_weight": diversity_weight,
                "global_max_correlation": global_correlation,
                "global_novelty_weight": novelty_weight,
                "global_novelty_fallback": novelty_weight == 0.,
                "global_correlated_candidates": global_correlated_candidates,
                "rejections": dict(rejection_counts),
                "return_correlation_summary": numeric_summary(round_correlations),
                "structural_similarity_summary": numeric_summary(round_structural),
                "diversity_weight_summary": numeric_summary(round_weights),
                "primary_field_counts": dict(field_counts),
                "binary_operator_counts": dict(operator_counts),
            })
    diversity_selected = len(selected)
    relaxed_fill_selected = 0
    if (config.pool.allow_constraint_relaxation
            and len(selected) < target_size):
        selected_ids = {entry.candidate.candidate_id for entry in selected}
        remaining = [evaluation for evaluation in fill_eligible
                     if evaluation.candidate_id not in selected_ids]
        fill_pool_maxima = {
            evaluation.candidate_id: previous_maxima(by_id[evaluation.candidate_id])
            for evaluation in remaining
        }
        fill_layer_maxima = {
            evaluation.candidate_id: maxima(similarities(
                by_id[evaluation.candidate_id], selected, "validation",
            ))
            for evaluation in remaining
        }
        while remaining and len(selected) < target_size:
            ranked_fill = []
            for evaluation in remaining:
                candidate = by_id[evaluation.candidate_id]
                pool_return, pool_structural, pool_sim = fill_pool_maxima[
                    candidate.candidate_id
                ]
                layer_return, layer_structural, layer_sim = fill_layer_maxima[
                    candidate.candidate_id
                ]
                max_return = max(pool_return, layer_return)
                max_structural = max(pool_structural, layer_structural)
                primary, binary = metadata(candidate)
                global_correlation = float(global_correlations.get(
                    candidate.candidate_id, 0.,
                ))
                diversity_weight = return_diversity_weight(max_return, config)
                novelty_weight = (
                    return_diversity_weight(global_correlation, config)
                    if config.novelty.enabled else 1.
                )
                preferred = evaluation.adjusted_score > config.pool.min_base_score
                # Zero correlation weights must rank a candidate behind more
                # diverse alternatives, not make all correlated candidates tie.
                soft_weight = max(diversity_weight * novelty_weight, 1e-6)
                fill_score = (
                    evaluation.adjusted_score * soft_weight
                    if evaluation.adjusted_score > 0 else evaluation.adjusted_score
                )
                violations = []
                if candidate.canonical_hash in global_archive_hashes:
                    violations.append("global_exact_duplicate")
                if field_counts[primary] >= config.pool.max_per_primary_field:
                    violations.append("primary_field_cap")
                if binary and operator_counts[binary] >= config.pool.max_per_binary_operator:
                    violations.append("binary_operator_cap")
                if max_return >= config.similarity.max_return_correlation:
                    violations.append("return_correlation")
                if max_structural >= config.similarity.max_structural_similarity:
                    violations.append("structural_similarity")
                ranked_fill.append((
                    preferred, fill_score, evaluation.adjusted_score,
                    -max_return, -max_structural, evaluation, candidate,
                    pool_sim, layer_sim, primary, binary, max_return,
                    max_structural, diversity_weight, global_correlation,
                    novelty_weight, violations,
                ))
            chosen = max(ranked_fill, key=lambda item: item[:5])
            (_, fill_score, _, _, _, evaluation, candidate, pool_sim,
             layer_sim, primary, binary, max_return, max_structural,
             diversity_weight, global_correlation, novelty_weight,
             violations) = chosen
            selected.append(FactorPoolEntry(
                candidate, evaluation, target_depth, len(selected) + 1,
                pool_sim, layer_sim, global_correlation, novelty_weight,
                evaluation.adjusted_score * novelty_weight,
            ))
            relaxed_fill_selected += 1
            field_counts[primary] += 1
            if binary:
                operator_counts[binary] += 1
            remaining = [item for item in remaining
                         if item.candidate_id != candidate.candidate_id]
            if len(selected) < target_size:
                for survivor_evaluation in remaining:
                    survivor = by_id[survivor_evaluation.candidate_id]
                    new_similarity = similarity_components(
                        survivor, candidate,
                        returns[survivor.candidate_id]["validation"],
                        returns[candidate.candidate_id]["validation"],
                        returns[survivor.candidate_id].get("train"),
                        returns[candidate.candidate_id].get("train"),
                    )
                    old_similarity = fill_layer_maxima[survivor.candidate_id]
                    fill_layer_maxima[survivor.candidate_id] = tuple(
                        max(old_similarity[index], new_similarity[index])
                        for index in range(3)
                    )
            if event_logger is not None:
                event_logger("pool_fill_round", {
                    "depth": target_depth,
                    "round": len(selected),
                    "selected_candidate_id": candidate.candidate_id,
                    "base_score": evaluation.adjusted_score,
                    "fill_score": fill_score,
                    "max_return_correlation": max_return,
                    "max_structural_similarity": max_structural,
                    "diversity_weight": diversity_weight,
                    "global_max_correlation": global_correlation,
                    "global_novelty_weight": novelty_weight,
                    "relaxed_constraints": violations,
                    "remaining_accepted_candidates": len(remaining),
                })

    if event_logger is not None:
        event_logger("pool_complete", {
            "depth": target_depth,
            "selected": len(selected),
            "target_size": target_size,
            "exact_size_achieved": len(selected) == target_size,
            "underfilled_by": max(0, target_size - len(selected)),
            "diversity_selected": diversity_selected,
            "accepted_fill_selected": relaxed_fill_selected,
            "eligible_accepted_candidates": len(fill_eligible),
            "selected_candidate_ids": [entry.candidate.candidate_id for entry in selected],
            "selected_base_score_summary": numeric_summary(
                entry.evaluation.adjusted_score for entry in selected
            ),
        })
    return tuple(selected)
