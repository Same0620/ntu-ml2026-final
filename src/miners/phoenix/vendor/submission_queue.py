"""Pure greedy quality-diversity selection for the outgoing proposal queue (vendored
unchanged from ultra_foundry phoenix_tpe_gp/submission_queue.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class QueueCandidate:
    candidate_id: str
    quality: float
    archive_max_correlation: float
    nearest_archive_candidate_id: str | None = None
    initial_max_correlation: float = 0.0


@dataclass(frozen=True)
class QueueSelection:
    selected_candidate_ids: tuple[str, ...]
    archive_discarded: Mapping[str, str | None]
    batch_correlated_discarded: Mapping[str, str]
    selected_max_correlations: Mapping[str, float]
    selected_priorities: Mapping[str, float]


def diversity_weight(
    correlation: float,
    *,
    full_weight_below: float,
    hard_limit: float,
) -> float:
    if correlation <= full_weight_below:
        return 1.0
    if correlation >= hard_limit:
        return 0.0
    return float(
        (hard_limit - correlation)
        / (hard_limit - full_weight_below)
    )


def select_submission_batch(
    candidates: Sequence[QueueCandidate],
    pairwise_abs_correlation: np.ndarray,
    *,
    limit: int,
    full_weight_below: float,
    hard_limit: float,
) -> QueueSelection:
    """Greedily maximize quality × diversity under a hard correlation cap."""
    candidates = tuple(candidates)
    matrix = np.asarray(pairwise_abs_correlation, dtype=float)
    if matrix.shape != (len(candidates), len(candidates)):
        raise ValueError("pairwise correlation matrix has the wrong shape")
    if limit < 0:
        raise ValueError("submission limit may not be negative")
    if not 0 <= full_weight_below < hard_limit <= 1:
        raise ValueError("correlation thresholds are invalid")

    archive_discarded = {
        item.candidate_id: item.nearest_archive_candidate_id
        for item in candidates
        if item.archive_max_correlation >= hard_limit
    }
    active = np.asarray([
        item.candidate_id not in archive_discarded
        and np.isfinite(item.quality)
        and np.isfinite(item.archive_max_correlation)
        for item in candidates
    ], dtype=bool)
    running_max = np.asarray([
        max(item.archive_max_correlation, item.initial_max_correlation)
        for item in candidates
    ], dtype=float)
    selected: list[int] = []
    priorities: dict[str, float] = {}
    maxima: dict[str, float] = {}
    batch_discarded: dict[str, str] = {}

    while active.any() and len(selected) < limit:
        weights = np.asarray([
            diversity_weight(
                value,
                full_weight_below=full_weight_below,
                hard_limit=hard_limit,
            )
            for value in running_max
        ])
        quality = np.asarray([item.quality for item in candidates])
        priority = np.where(quality > 0, quality * weights, quality)
        priority[~active] = -np.inf
        chosen = int(np.argmax(priority))
        if not np.isfinite(priority[chosen]):
            break
        selected.append(chosen)
        active[chosen] = False
        candidate_id = candidates[chosen].candidate_id
        priorities[candidate_id] = float(priority[chosen])
        maxima[candidate_id] = float(running_max[chosen])

        correlations = np.nan_to_num(
            matrix[:, chosen], nan=1.0, posinf=1.0, neginf=1.0,
        )
        running_max = np.maximum(running_max, correlations)
        newly_correlated = active & (running_max >= hard_limit)
        for index in np.flatnonzero(newly_correlated):
            batch_discarded[candidates[index].candidate_id] = candidate_id
        active[newly_correlated] = False

    return QueueSelection(
        selected_candidate_ids=tuple(
            candidates[index].candidate_id for index in selected
        ),
        archive_discarded=archive_discarded,
        batch_correlated_discarded=batch_discarded,
        selected_max_correlations=maxima,
        selected_priorities=priorities,
    )
