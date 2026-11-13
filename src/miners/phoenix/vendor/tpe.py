"""Phoenix TPE stage (vendored from ultra_foundry phoenix_tpe_gp/mining/tpe.py).

Kept: the exploration sampler (TPE mixed with scheduled random trials), the layered
grammar of build_candidate (depth 0: field -> optional ts -> optional unary -> final
cross-section; depth k: interaction of one exact L(k-1) parent and one cumulative
P(k-1) parent, each with optional cs/ts/unary wrappers, optional local wrappers, final
cross-section), duplicate pruning, the synchronous ask/evaluate/tell waves, the
good/accepted bookkeeping and the adaptive stopping rule (baseline trials, then
extension batches until `pool size` accepted candidates or max_trials).

Port changes:
* SQLite storage, retry/lock handling, stale-trial recovery, resume rehydration,
  bounded-quantum limits and budget cancellation were removed (in-memory study, one
  uninterrupted run); `objective` is always the batch objective.
* optuna 5 made the multivariate TPE the default; Phoenix ran on optuna 4.9, whose
  default was the independent TPE, so `multivariate=False` is passed explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import warnings
from typing import Callable, Mapping

import numpy as np
import optuna

from .console import elapsed_text, phoenix_log
from .config import MiningConfig
from .expression import (BinaryNode, CrossSectionalNode, DataFieldNode, FactorCandidate,
                         TimeSeriesNode, UnaryNode, export_expression)
from .operators import names
from .pool import PoolSnapshot


@dataclass(frozen=True)
class TPEResult:
    candidates: tuple[FactorCandidate, ...]
    study: optuna.Study | None
    good_candidates: int
    diverse_good_candidates: int
    accepted_candidates: int
    train_globally_novel_good_candidates: int
    target_good_candidates: int
    trials_allocated: int
    trials_finished: int
    trials_complete: int
    trials_pruned: int
    trials_failed: int
    stop_reason: str
    stage_complete: bool = True


def _random_exploration(seed: int, trial_number: int, probability: float) -> bool:
    # Deterministic by trial number so resumed studies preserve the schedule.
    return np.random.default_rng(seed + trial_number * 1_000_003).random() < probability


class _ExplorationSampler(optuna.samplers.BaseSampler):
    """Mix TPE exploitation with scheduled independent random trials."""

    def __init__(self, seed: int, startup_trials: int, random_probability: float):
        self.seed = seed
        self.random_probability = random_probability
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            self.tpe = optuna.samplers.TPESampler(
                seed=seed, n_startup_trials=startup_trials,
                constant_liar=True, multivariate=False,     # port: optuna 4.9 default
            )
        self.random = optuna.samplers.RandomSampler(seed=seed + 91_919)

    def _sampler(self, trial):
        return (self.random if _random_exploration(
            self.seed, trial.number, self.random_probability,
        ) else self.tpe)

    def infer_relative_search_space(self, study, trial):
        return self._sampler(trial).infer_relative_search_space(study, trial)

    def sample_relative(self, study, trial, search_space):
        return self._sampler(trial).sample_relative(study, trial, search_space)

    def sample_independent(self, study, trial, param_name, param_distribution):
        return self._sampler(trial).sample_independent(
            study, trial, param_name, param_distribution,
        )

    def before_trial(self, study, trial):
        self._sampler(trial).before_trial(study, trial)

    def after_trial(self, study, trial, state, values):
        self._sampler(trial).after_trial(study, trial, state, values)

    def reseed_rng(self):
        self.tpe.reseed_rng()
        self.random.reseed_rng()


def _optional_wrappers(trial, prefix, node, config, allow_cs=False):
    allowed = config.operators.allowed_operators
    cs_names = names("cs", allowed)
    ts_names = names("ts", allowed)
    unary_names = names("unary", allowed)
    if (
        allow_cs
        and cs_names
        and trial.suggest_categorical(f"{prefix}_use_cs", [False, True])
    ):
        node = CrossSectionalNode(
            trial.suggest_categorical(f"{prefix}_cs", cs_names), node,
        )
    if (
        ts_names
        and trial.suggest_categorical(f"{prefix}_use_ts", [False, True])
    ):
        node = TimeSeriesNode(trial.suggest_categorical(f"{prefix}_ts", ts_names), node,
                              trial.suggest_categorical(f"{prefix}_window", config.operators.windows))
    if (
        unary_names
        and trial.suggest_categorical(f"{prefix}_use_unary", [False, True])
    ):
        node = UnaryNode(
            trial.suggest_categorical(f"{prefix}_unary", unary_names), node,
        )
    return node


def build_candidate(trial, depth: int, pool: PoolSnapshot, config: MiningConfig) -> FactorCandidate:
    parents = ()
    if depth == 0:
        core = _optional_wrappers(trial, "base", DataFieldNode(trial.suggest_categorical("field", config.data.fields)), config)
    else:
        cumulative = pool.cumulative; exact = pool.exact(depth - 1)
        if not cumulative or not exact: raise optuna.TrialPruned("source pool is empty")
        # Optuna categorical choices must remain fixed for a parameter name.
        # At depth >= 2, exact L(k-1) and cumulative P(k-1) differ, so reusing
        # left_id/right_id for a conditionally swapped source creates a dynamic
        # value space. Sample one stable ID from each source, then orient them.
        exact_id = trial.suggest_categorical(
            "exact_parent_id",
            [entry.candidate.candidate_id for entry in exact],
        )
        cumulative_id = trial.suggest_categorical(
            "cumulative_parent_id",
            [entry.candidate.candidate_id for entry in cumulative],
        )
        exact_on_left = trial.suggest_categorical(
            "exact_parent_on_left", [False, True],
        )
        exact_entry = next(
            entry for entry in exact
            if entry.candidate.candidate_id == exact_id
        )
        cumulative_entry = next(
            entry for entry in cumulative
            if entry.candidate.candidate_id == cumulative_id
        )
        if exact_on_left:
            left_entry, right_entry = exact_entry, cumulative_entry
        else:
            left_entry, right_entry = cumulative_entry, exact_entry
        left = _optional_wrappers(trial, "left", left_entry.candidate.core_ast, config, allow_cs=True)
        right = _optional_wrappers(trial, "right", right_entry.candidate.core_ast, config, allow_cs=True)
        binary_names = names("binary", config.operators.allowed_operators)
        if not binary_names:
            raise optuna.TrialPruned(
                "no binary operator is allowed for interaction layers"
            )
        core = BinaryNode(
            trial.suggest_categorical("binary", binary_names), left, right,
        )
        core = _optional_wrappers(trial, "local", core, config)
        parents = (left_entry.candidate.candidate_id, right_entry.candidate.candidate_id)
    cs_names = names("cs", config.operators.allowed_operators)
    if not cs_names:
        raise optuna.TrialPruned(
            "at least one cross-sectional operator is required"
        )
    final = CrossSectionalNode(
        trial.suggest_categorical("final_cs", cs_names), core,
    )
    candidate = FactorCandidate.create(core, final, "tpe", depth, parents)
    # port: node_count is the size of the translated formula (the gate's cap)
    if candidate.depth != depth or candidate.node_count > config.operators.max_node_count:
        raise optuna.TrialPruned("invalid depth or node count")
    return candidate


def run_tpe(depth: int, pool: PoolSnapshot, config: MiningConfig,
            batch_objective: Callable[[tuple[FactorCandidate, ...]], tuple[float, ...]],
            event_logger: Callable[[str, dict], None] | None = None,
            excluded_hashes: frozenset[str] = frozenset(),
            evaluation_info: Callable[[FactorCandidate], Mapping[str, object]] | None = None,
            required_good_candidates: int = 0,
            diverse_good_counter: Callable[[tuple[FactorCandidate, ...]], int] | None = None,
            seed_offset: int = 0,
            ) -> TPEResult:
    # Optuna's default INFO lines print the complete parameter dictionary, which
    # becomes unreadable for tree expressions.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler_seed = config.run.seed + depth + seed_offset

    def make_sampler(seed: int):
        return (
            optuna.samplers.RandomSampler(seed=seed)
            if config.tpe.sampler == "random"
            else _ExplorationSampler(
                seed, config.tpe.startup_trials,
                config.novelty.tpe_random_probability
                if config.novelty.enabled else 0.,
            )
        )

    study = optuna.create_study(direction="maximize", sampler=make_sampler(sampler_seed))
    baseline_trials = int(config.tpe.trials[depth])
    max_trials = int(config.tpe.max_trials.get(depth, baseline_trials))
    target_good = max(0, int(required_good_candidates))
    if target_good and evaluation_info is None:
        raise ValueError("evaluation_info is required when TPE has a good-candidate target")

    found: dict[str, FactorCandidate] = {}

    def local_summary(candidate: FactorCandidate) -> dict[str, object]:
        if evaluation_info is None:
            return {}
        summary = dict(evaluation_info(candidate))
        for key, value in tuple(summary.items()):
            if isinstance(value, np.generic):
                summary[key] = value.item()
        return summary

    def is_good(local: Mapping[str, object]) -> bool:
        if local.get("local_status") != "accepted":
            return False
        try:
            adjusted = float(local.get("local_adjusted_score"))
        except (TypeError, ValueError):
            return False
        return np.isfinite(adjusted) and adjusted > config.pool.min_base_score

    def is_accepted(local: Mapping[str, object]) -> bool:
        return local.get("local_status") == "accepted"

    def is_train_globally_novel_good(local: Mapping[str, object]) -> bool:
        if not is_good(local):
            return False
        try:
            novelty_weight = float(local.get("train_global_novelty_weight", 1.))
        except (TypeError, ValueError):
            return False
        return np.isfinite(novelty_weight) and novelty_weight > 0.

    processed_trials: set[int] = set()
    good_hashes: set[str] = set()
    accepted_hashes: set[str] = set()
    train_novel_good_hashes: set[str] = set()
    trial_candidates: dict[int, FactorCandidate] = {}
    trial_local: dict[int, Mapping[str, object]] = {}
    best_score_seen: float | None = None
    last_diverse_good_count: int | None = None
    last_diverse_check_finished: int | None = None

    def progress(trial):
        nonlocal best_score_seen
        candidate = trial_candidates.get(trial.number)
        local = trial_local.get(trial.number, {})
        if trial.number not in processed_trials:
            processed_trials.add(trial.number)
            if (trial.state == optuna.trial.TrialState.COMPLETE
                    and candidate is not None
                    and candidate.canonical_hash not in excluded_hashes):
                if is_accepted(local):
                    accepted_hashes.add(candidate.canonical_hash)
                if is_good(local):
                    good_hashes.add(candidate.canonical_hash)
                    if is_train_globally_novel_good(local):
                        train_novel_good_hashes.add(candidate.canonical_hash)
        if (trial.state == optuna.trial.TrialState.COMPLETE
                and trial.value is not None and np.isfinite(trial.value)):
            best_score_seen = (
                float(trial.value) if best_score_seen is None
                else max(best_score_seen, float(trial.value))
            )
        if event_logger is not None:
            event_logger("tpe_trial", {
                "depth": depth,
                "trial": trial.number + 1,
                "state": trial.state.name,
                "candidate_id": candidate.candidate_id if candidate else None,
                "expression": export_expression(candidate.scored_ast) if candidate else None,
                "score": trial.value,
                "best_score": best_score_seen,
                **local,
                "good_candidate": is_good(local),
                "good_candidates": len(good_hashes),
                "accepted_candidates": len(accepted_hashes),
                "target_good_candidates": target_good,
            })

    def tell(trial, value=None, state=None):
        return study.tell(trial, value, state=state)

    def run_ask_tell_wave(count: int) -> None:
        """Ask/build/evaluate/tell one synchronous accelerator wave."""
        started_at = time.perf_counter()
        pending: list[tuple[optuna.Trial, FactorCandidate]] = []
        for _ in range(count):
            trial = study.ask()
            try:
                candidate = build_candidate(trial, depth, pool, config)
                if (candidate.canonical_hash in found
                        or candidate.canonical_hash in excluded_hashes):
                    raise optuna.TrialPruned("duplicate")
                found[candidate.canonical_hash] = candidate
            except optuna.TrialPruned:
                progress(tell(trial, state=optuna.trial.TrialState.PRUNED))
                continue
            trial_candidates[trial.number] = candidate
            pending.append((trial, candidate))

        if not pending:
            return
        candidates = tuple(candidate for _trial, candidate in pending)
        values = tuple(map(float, batch_objective(candidates)))
        if len(values) != len(pending):
            raise RuntimeError(
                "batch objective returned a different number of values: "
                f"{len(values)} != {len(pending)}"
            )
        for (trial, candidate), value in zip(pending, values):
            if not np.isfinite(value):
                value = -1e9
            trial_local[trial.number] = local_summary(candidate)
            progress(tell(trial, value))
        best_text = f"{best_score_seen:.6f}" if best_score_seen is not None else "N/A"
        phoenix_log(
            "TPE",
            f"L{depth} wave done"
            f" | evaluated={len(pending)}"
            f" | finished_total={len(processed_trials)}"
            f" | good={len(good_hashes)}"
            f" | accepted={len(accepted_hashes)}/{target_good or '-'}"
            f" | best={best_text}"
            f" | elapsed={elapsed_text(time.perf_counter() - started_at)}",
        )

    def diverse_good_count() -> int:
        raw_good = len(good_hashes)
        if diverse_good_counter is None:
            return raw_good
        return min(raw_good, max(0, int(diverse_good_counter(tuple(found.values())))))

    def stopping_candidate_count() -> int:
        return (
            len(accepted_hashes) if config.pool.fill_with_accepted_fallback
            else len(good_hashes)
        )

    while True:
        finished = len(processed_trials)
        if finished >= baseline_trials and config.tpe.stopping_mode == "fixed":
            break
        if finished >= baseline_trials:
            count = diverse_good_count()
            last_diverse_good_count, last_diverse_check_finished = count, finished
            phoenix_log(
                "TPE",
                f"L{depth} diversity"
                f" | trials={finished}"
                f" | good={len(good_hashes)}"
                f" | diverse={count}/{target_good or '-'}"
                f" | accepted={len(accepted_hashes)}/{target_good or '-'}",
            )
            if (target_good == 0
                    or stopping_candidate_count() >= target_good):
                break
        if finished >= max_trials:
            break
        if finished < baseline_trials:
            requested = min(baseline_trials - finished, max_trials - finished)
        else:
            requested = min(
                config.tpe.extension_batch_size, max_trials - finished,
            )
        if requested <= 0:
            break
        run_ask_tell_wave(min(requested, config.tpe.batch_size))

    trials = study.get_trials(deepcopy=False)
    complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in trials)
    failed = sum(t.state == optuna.trial.TrialState.FAIL for t in trials)
    finished = complete + pruned + failed
    good_count = len(good_hashes)
    diverse_count = diverse_good_count()
    accepted_count = len(accepted_hashes)
    stopping_count = stopping_candidate_count()
    met = target_good == 0 or stopping_count >= target_good
    if config.tpe.stopping_mode == "fixed":
        stage_complete = finished >= baseline_trials
    else:
        stage_complete = (
            finished >= baseline_trials and (met or finished >= max_trials)
        )
    if finished < baseline_trials:
        stop_reason = "baseline_incomplete"
    elif config.tpe.stopping_mode == "fixed":
        stop_reason = "fixed_budget_complete"
    elif met:
        stop_reason = "target_reached" if target_good else "baseline_complete"
    else:
        stop_reason = "max_trials_reached"
    phoenix_log(
        "TPE",
        f"L{depth} stage done"
        f" | stop={stop_reason}"
        f" | total={finished}/{max_trials}"
        f" | complete={complete}"
        f" | pruned={pruned}"
        f" | failed={failed}"
        f" | good={good_count}"
        f" | diverse={diverse_count}/{target_good or '-'}"
        f" | accepted={accepted_count}/{target_good or '-'}",
    )
    if event_logger is not None:
        event_logger("tpe_stop", {"depth": depth, "stop_reason": stop_reason, "trials_finished": finished,
                                  "good_candidates": good_count, "accepted_candidates": accepted_count})
    if (stage_complete and config.tpe.stopping_mode == "adaptive"
            and target_good and not met
            and not config.pool.fill_with_accepted_fallback):
        raise RuntimeError(
            f"TPE depth {depth} reached max_trials={max_trials} with only "
            f"{stopping_count}/{target_good} eligible stopping candidates"
        )
    return TPEResult(
        tuple(found.values()), study, good_count, diverse_count, accepted_count,
        len(train_novel_good_hashes),
        target_good, len(trials), finished, complete, pruned, failed,
        stop_reason, stage_complete,
    )
