"""Train-return diversity helpers (vendored from ultra_foundry phoenix_tpe_gp/mining/search_diversity.py).

Kept: TrainReturnReference and select_diverse_candidates (GP seed selection).
Port change: ProvisionalSearchLayer (the standalone threaded objective) and the
effective-rank diagnostics were removed; the engine replays the same quality-first
current-layer policy synchronously (as Phoenix's existing_engine did).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from .config import MiningConfig
from .expression import FactorCandidate
from .pool import structural_similarity


@dataclass(frozen=True)
class DiversitySelection:
    selected: tuple[FactorCandidate, ...]
    rejected_return_correlation: int
    rejected_structural_similarity: int


class TrainReturnReference:
    """A standardized immutable matrix for fast repeated correlation queries."""

    def __init__(self, frame: pd.DataFrame, date_range: tuple[str, str]):
        frame = frame.copy()
        if not frame.empty:
            frame.index = pd.to_datetime(frame.index)
            frame = frame.sort_index().loc[date_range[0]:date_range[1]]
        self.index = frame.index
        self.names: tuple[str, ...] = ()
        self.standardized = np.empty((len(frame.index), 0), dtype=np.float32)
        if frame.empty or len(frame.index) < 20:
            return
        values = frame.to_numpy(dtype=np.float32, copy=True)
        complete = np.isfinite(values).all(axis=0)
        values = values[:, complete]
        names = np.asarray(frame.columns, dtype=object)[complete]
        if values.shape[1] == 0:
            return
        values -= values.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(values, axis=0)
        varying = np.isfinite(norms) & (norms > 1e-12)
        self.names = tuple(map(str, names[varying]))
        self.standardized = np.ascontiguousarray(
            values[:, varying] / norms[varying], dtype=np.float32,
        )

    @classmethod
    def from_candidates(
            cls, candidates: Iterable[FactorCandidate],
            returns: Mapping[str, Mapping[str, pd.Series]],
            date_range: tuple[str, str], split: str = "train") -> "TrainReturnReference":
        columns = {}
        for candidate in candidates:
            series = returns.get(candidate.candidate_id, {}).get(split)
            if series is not None:
                columns[candidate.candidate_id] = series
        return cls(pd.DataFrame(columns), date_range)

    def standardize(self, series: pd.Series | None) -> np.ndarray | None:
        """Align and normalize one candidate using this reference's index."""
        if series is None:
            return None
        candidate = series.copy()
        candidate.index = pd.to_datetime(candidate.index)
        candidate = candidate.sort_index().loc[
            self.index.min():self.index.max()
        ].reindex(self.index)
        values = candidate.to_numpy(dtype=np.float32, copy=True)
        if len(values) < 20 or not np.isfinite(values).all():
            return None
        values -= values.mean()
        norm = float(np.linalg.norm(values))
        if not np.isfinite(norm) or norm <= 1e-12:
            return None
        return np.ascontiguousarray(values / norm, dtype=np.float32)

    def max_correlation(
            self, series: pd.Series | None,
            correlation_backend: Callable | None = None,
            cache_key: object | None = None) -> tuple[float, str | None]:
        if self.standardized.shape[1] == 0:
            return 0., None
        vector = self.standardize(series)
        if vector is None:
            return 1., None
        correlations = (
            correlation_backend(vector, self.standardized, cache_key)
            if correlation_backend is not None
            else np.minimum(1., np.abs(self.standardized.T @ vector))
        )
        index = int(np.argmax(correlations))
        return min(1., float(correlations[index])), self.names[index]

    def max_correlations(
            self, series: Iterable[pd.Series | None],
            correlation_backend: Callable | None = None,
            cache_key: object | None = None) -> tuple[tuple[float, str | None], ...]:
        """Return maxima for a complete GP candidate batch in input order."""
        series = tuple(series)
        if self.standardized.shape[1] == 0:
            return tuple((0., None) for _item in series)
        output: list[tuple[float, str | None] | None] = [None] * len(series)
        positions, vectors = [], []
        for position, item in enumerate(series):
            vector = self.standardize(item)
            if vector is None:
                output[position] = (1., None)
            else:
                positions.append(position)
                vectors.append(vector)
        if vectors:
            correlations = (
                correlation_backend(vectors, self.standardized, cache_key)
                if correlation_backend is not None
                else np.minimum(
                    1., np.abs(np.asarray(vectors) @ self.standardized),
                )
            )
            for position, values in zip(positions, correlations):
                best = int(np.argmax(values))
                output[position] = (
                    min(1., float(values[best])), self.names[best],
                )
        return tuple(output)


def select_diverse_candidates(
        candidates: Iterable[FactorCandidate],
        score: Callable[[FactorCandidate], float],
        returns: Mapping[str, Mapping[str, pd.Series]],
        config: MiningConfig, target: int,
        *, require_structural_diversity: bool = True,
        correlation_backend: Callable | None = None,
        cache_key: object | None = None) -> DiversitySelection:
    """Greedily retain candidates using one matrix build and BLAS correlations."""
    unique = tuple(
        {candidate.canonical_hash: candidate for candidate in candidates}.values()
    )
    if target <= 0 or not unique:
        return DiversitySelection((), 0, 0)
    reference = TrainReturnReference.from_candidates(
        unique, returns, config.splits.train,
    )
    by_id = {candidate.candidate_id: candidate for candidate in unique}
    usable = tuple(by_id[name] for name in reference.names if name in by_id)
    if not usable:
        return DiversitySelection((), len(unique), 0)
    base_scores = np.asarray([float(score(candidate)) for candidate in usable])
    active = np.ones(len(usable), dtype=bool)
    max_correlations = np.zeros(len(usable), dtype=np.float32)
    max_structural = np.zeros(len(usable), dtype=np.float32)
    correlation_matrix = (
        correlation_backend(
            reference.standardized.T, reference.standardized, cache_key,
        )
        if correlation_backend is not None else None
    )
    selected: list[FactorCandidate] = []
    rejected_return = len(unique) - len(usable)
    rejected_structure = 0
    full = config.similarity.return_full_weight_below
    reject = config.similarity.max_return_correlation
    while active.any() and len(selected) < target:
        weights = np.ones(len(usable), dtype=np.float64)
        middle = (max_correlations > full) & (max_correlations < reject)
        weights[middle] = (reject - max_correlations[middle]) / (reject - full)
        selection_scores = np.where(base_scores > 0, base_scores * weights, base_scores)
        selection_scores[~active] = -np.inf
        chosen_index = int(np.argmax(selection_scores))
        if not np.isfinite(selection_scores[chosen_index]):
            break
        chosen = usable[chosen_index]
        selected.append(chosen)
        active[chosen_index] = False
        correlations = (
            correlation_matrix[:, chosen_index]
            if correlation_matrix is not None
            else np.abs(
                reference.standardized.T
                @ reference.standardized[:, chosen_index]
            )
        )
        max_correlations = np.maximum(max_correlations, correlations)
        return_rejected = active & (max_correlations >= reject)
        rejected_return += int(return_rejected.sum())
        active[return_rejected] = False
        if require_structural_diversity:
            for index in np.flatnonzero(active):
                max_structural[index] = max(
                    max_structural[index],
                    structural_similarity(usable[index], chosen),
                )
            structure_rejected = active & (
                max_structural >= config.similarity.max_structural_similarity
            )
            rejected_structure += int(structure_rejected.sum())
            active[structure_rejected] = False
    return DiversitySelection(tuple(selected), rejected_return, rejected_structure)
