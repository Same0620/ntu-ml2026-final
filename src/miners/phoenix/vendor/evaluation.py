"""Phoenix metrics, scoring and gates (vendored from ultra_foundry
phoenix_tpe_gp/mining/evaluation.py).

Port changes:
* The pandas Evaluator / evaluate_ast / _metrics / full-period metrics were removed:
  numbers come from torch_evaluation.TorchFactorEvaluator, which implements OUR
  operator semantics and our target (same-row r_res, no costs).
* SplitMetrics gains `distinct_per_day` and the train gates `min_distinct` (our admission's
  ">= 30 distinct values per day" rule), so certain rejections are not proposed.
* SplitMetrics gains `perm_z` and the train gates gain `min_perm_z`: the stock-label
  permutation z of the candidate after removing the fixed effect F0099 (the same
  construction as FactorStore.incremental, restricted to the baseline). Our admission
  rejects static "stock identity" factors with that test; without the gate Phoenix's
  IC-driven search fills its layer pools with them.
* Scoring (central-policy five-metric quality, quality penalty, complexity penalty,
  softsign tiering, train-only search fitness, train/validation gates) is unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .config import MiningConfig


@dataclass(frozen=True)
class SplitMetrics:
    ic_mean: float = np.nan
    ic_std: float = np.nan
    icir: float = np.nan
    long_short_mean: float = np.nan
    sharpe_gross: float = np.nan
    sharpe_net: float = np.nan
    annual_return_net: float = np.nan
    cumulative_return_gross: float = np.nan
    cumulative_return_net: float = np.nan
    max_drawdown: float = np.nan
    turnover: float = np.nan
    quantile_rank_corr: float = np.nan
    quantile_slope_bps: float = np.nan
    balance_ratio: float = np.nan
    coverage_ratio: float = np.nan
    active_days: int = 0
    ic_valid_days: int = 0
    ic_valid_day_ratio: float = np.nan
    robust_ic_day_ratio: float = np.nan
    median_assets_per_ic_day: float = np.nan
    perm_z: float = np.nan          # port: stock-label permutation z beyond the pool (train only)
    distinct_per_day: float = np.nan    # port: median distinct values per day (train only)


@dataclass(frozen=True)
class EvaluationResult:
    candidate_id: str
    status: str
    sign: int
    train: SplitMetrics
    validation: SplitMetrics | None
    test: SplitMetrics | None
    full: SplitMetrics | None
    stability_score: float
    raw_quality_score: float
    complexity_penalty: float
    similarity_penalty: float
    adjusted_score: float
    error_code: str | None
    elapsed_seconds: float


def _linear_score(value: float, scale: float, name: str) -> float:
    """Normalize an active score component without destroying its ordering."""
    if not np.isfinite(value):
        raise ValueError(f"non_finite_score_component:{name}")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid_score_scale:{name}")
    return float(value / scale)


def _bounded_score(value: float, name: str, lower: float = -1., upper: float = 1.) -> float:
    """Validate and bound a metric whose mathematical domain is already finite."""
    if not np.isfinite(value):
        raise ValueError(f"non_finite_score_component:{name}")
    return float(np.clip(value, lower, upper))


def _monotonicity(metrics: SplitMetrics, slope_scale: float) -> float:
    if not np.isfinite(metrics.quantile_rank_corr) or not np.isfinite(metrics.quantile_slope_bps):
        raise ValueError("non_finite_score_component:monotonicity")
    rank_correlation = _bounded_score(metrics.quantile_rank_corr, "quantile_rank_corr")
    slope = _linear_score(abs(metrics.quantile_slope_bps), slope_scale, "quantile_slope_bps")
    return rank_correlation * slope


def _stability(train: SplitMetrics, validation: SplitMetrics, train_ic: pd.Series, validation_ic: pd.Series,
               validation_net: pd.Series) -> float:
    monthly = pd.concat([train_ic, validation_ic]).resample("ME").mean().dropna()
    yearly = train_ic.resample("YE").mean().dropna()
    positive_month = 2 * float((monthly > 0).mean()) - 1 if len(monthly) else -1
    yearly_consistency = 2 * float((yearly > 0).mean()) - 1 if len(yearly) else -1
    sign_consistency = 1.0 if validation.ic_mean > 0 else -1.0
    retention = float(np.clip(
        validation.ic_mean / max(abs(train.ic_mean), .005), -1, 1,
    ))
    rolling = validation_net.rolling(63, min_periods=40)
    rolling_sharpe = rolling.mean() / rolling.std() * np.sqrt(252)
    rolling_sharpe = rolling_sharpe.dropna()
    rolling_consistency = 2 * float((rolling_sharpe > 0).mean()) - 1 if len(rolling_sharpe) else -1
    return .30 * positive_month + .20 * yearly_consistency + .20 * sign_consistency + .20 * retention + .10 * rolling_consistency


def score_components(metrics: SplitMetrics, config: MiningConfig) -> dict[str, float]:
    """Return normalized components used by the weighted quality score.

    IC, ICIR, Sharpe, and monotonicity are linear after scale normalization.
    Components with zero configured weight are not required to be measurable.
    """
    if central_policy_active(config):
        values = {
            "ic": metrics.ic_mean,
            "icir": metrics.icir,
            "net_sharpe": metrics.sharpe_net,
            "annual_return": metrics.annual_return_net,
            "maximum_drawdown": metrics.max_drawdown,
        }
        return {
            name: _linear_score(
                float(value),
                float(config.scoring.central_scales[name]),
                name,
            )
            for name, value in values.items()
        }

    w, s = config.scoring.weights, config.scoring.scales
    components = {
        "ic": _linear_score(metrics.ic_mean, s["ic"], "ic") if w["ic"] else 0.,
        "icir": _linear_score(metrics.icir, s["icir"], "icir") if w["icir"] else 0.,
        "monotonicity": _monotonicity(metrics, s["slope_bps"])
                        if w["monotonicity"] else 0.,
        "sharpe": _linear_score(metrics.sharpe_net, s["sharpe"], "sharpe")
                  if w["sharpe"] else 0.,
        "coverage": _bounded_score(
            (metrics.coverage_ratio - .6) / .4, "coverage", 0., 1.,
        ) if w["coverage"] else 0.,
    }
    return components


def report_score_components(metrics: SplitMetrics, config: MiningConfig) -> dict[str, float]:
    """Best-effort score components for logs and persisted reports.

    Search scoring remains strict, but an unmeasurable rejected factor must not
    crash diagnostics or artifact writing.
    """
    try:
        return score_components(metrics, config)
    except ValueError as exc:
        if str(exc).startswith("non_finite_score_component:"):
            return {}
        raise


def quality_penalty_components(metrics: SplitMetrics,
                               config: MiningConfig) -> dict[str, float]:
    """Return soft Central-quality multipliers for one metric split.

    Each component is ``quality_penalty_floor`` at its configured Phoenix
    threshold and rises linearly to 1.0 at
    ``quality_penalty_ceiling_multiple`` times that quality. For drawdown,
    whose threshold is negative, "times the quality" means dividing its
    magnitude by the multiple (for example, -0.12 -> -0.024 at 5x).
    Values below the configured threshold remain at the soft floor; Central
    still owns the actual admission decision.
    """
    thresholds = config.scoring.quality_penalty_thresholds
    multiple = float(config.scoring.quality_penalty_ceiling_multiple)
    floor = float(config.scoring.quality_penalty_floor)
    penalties = {}
    for name, threshold_value in thresholds.items():
        value = float(getattr(metrics, name))
        threshold = float(threshold_value)
        if not np.isfinite(value):
            raise ValueError(f"non_finite_quality_penalty_metric:{name}")
        if name == "max_drawdown":
            ceiling = threshold / multiple
            progress = (value - threshold) / (ceiling - threshold)
        else:
            ceiling = threshold * multiple
            progress = (value - threshold) / (ceiling - threshold)
        bounded = float(np.clip(progress, 0., 1.))
        penalties[name] = floor + (1. - floor) * bounded
    return penalties


def quality_penalty(metrics: SplitMetrics, config: MiningConfig) -> float:
    """Combine independent threshold penalties multiplicatively."""
    return float(np.prod(tuple(quality_penalty_components(metrics, config).values())))


def report_quality_penalty_components(metrics: SplitMetrics,
                                      config: MiningConfig) -> dict[str, float]:
    """Best-effort penalty components for diagnostics and persisted reports."""
    try:
        return quality_penalty_components(metrics, config)
    except ValueError as exc:
        if str(exc).startswith("non_finite_quality_penalty_metric:"):
            return {}
        raise


def _penalize_positive_quality(value: float, metrics: SplitMetrics,
                               config: MiningConfig) -> float:
    penalty = quality_penalty(metrics, config)
    return float(value * penalty) if value > 0 else float(value)


def central_policy_active(config: MiningConfig) -> bool:
    return bool(
        config.scoring.central_weight_version
        and config.scoring.central_weights
        and config.scoring.central_scales
    )


def central_guided_quality(
    metrics: SplitMetrics,
    config: MiningConfig,
) -> float:
    """Calculate Central's normalized five-metric direction locally."""

    values = {
        "ic": metrics.ic_mean,
        "icir": metrics.icir,
        "net_sharpe": metrics.sharpe_net,
        "annual_return": metrics.annual_return_net,
        "maximum_drawdown": metrics.max_drawdown,
    }
    total = 0.0
    for name, value in values.items():
        weight = float(config.scoring.central_weights[name])
        scale = float(config.scoring.central_scales[name])
        total += weight * _linear_score(float(value), scale, name)
    return float(total)


def _quality(train: SplitMetrics, validation: SplitMetrics, stability: float, config: MiningConfig) -> float:
    if central_policy_active(config):
        return _penalize_positive_quality(
            central_guided_quality(validation, config), validation, config,
        )
    w = config.scoring.weights
    components = score_components(validation, config)
    components["stability"] = _bounded_score(stability, "stability") if w["stability"] else 0.
    value = float(sum(w[name] * value for name, value in components.items()))
    return _penalize_positive_quality(value, validation, config)


def training_quality(result: EvaluationResult, config: MiningConfig) -> float:
    """Return unpenalized train-only quality; validation is never consulted."""
    if central_policy_active(config):
        return central_guided_quality(result.train, config)
    w = config.scoring.weights
    components = score_components(result.train, config)
    # Stability explicitly compares train and validation, so it is excluded
    # during search and the remaining weights are renormalized.
    active_weight = sum(w[name] for name in components)
    return float(
        sum(w[name] * value for name, value in components.items()) / active_weight
    )


def raw_search_fitness(result: EvaluationResult, config: MiningConfig,
                       error_fitness: float = -1e9) -> float:
    """Return the unbounded train-only quality score used for diagnostics."""
    if result.status == "error":
        return float(error_fitness)
    try:
        value = training_quality(result, config) - result.complexity_penalty
    except ValueError as exc:
        if str(exc).startswith((
            "non_finite_score_component:",
            "non_finite_quality_penalty_metric:",
        )):
            return float(error_fitness)
        raise
    return float(value) if np.isfinite(value) else float(error_fitness)


def training_gate_error(train: SplitMetrics, config: MiningConfig) -> str | None:
    """Return the first train-side gate failure without consulting validation."""
    g = config.scoring.quality_gates
    if train.coverage_ratio < g.get("min_coverage_ratio", .6):
        return "low_coverage"
    if train.active_days < g.get("min_active_days", 200):
        return "insufficient_active_days"
    if train.ic_valid_day_ratio < g.get("min_ic_valid_day_ratio", .8):
        return "low_train_ic_day_coverage"
    if train.robust_ic_day_ratio < g.get("min_robust_ic_day_ratio", .8):
        return "low_train_cross_section_breadth"
    if train.median_assets_per_ic_day < g.get("min_median_assets_per_ic_day", 30):
        return "low_train_assets_per_ic_day"
    if abs(train.ic_mean) < g.get("min_abs_train_ic", .005):
        return "low_train_ic"
    if train.icir < g.get("min_train_icir", .1):
        return "low_train_icir"
    if "min_distinct" in g and not train.distinct_per_day >= g["min_distinct"]:   # port
        return "few_distinct_values"
    if "min_perm_z" in g and not train.perm_z >= g["min_perm_z"]:     # port
        return "low_train_perm_z"
    return None


def search_fitness(result: EvaluationResult, config: MiningConfig,
                   error_fitness: float = -1e9) -> float:
    """Return train-only, gate-tiered fitness for TPE and GP.

    The softsign transform preserves raw-score ordering while bounding it to
    ``(-1, 1)``. Training-valid candidates occupy ``[0, 1)`` and candidates
    that fail a train-side quality gate occupy ``(-1, 0)``. Consequently, an
    unreliable candidate can still provide relative diagnostic guidance but
    can never outrank a training-valid candidate. Validation is deliberately
    absent from this decision so it cannot leak into the numerical objective.
    """
    value = raw_search_fitness(result, config, error_fitness)
    if result.status == "error" or value == error_fitness:
        return float(error_fitness)
    bounded = value / (1. + abs(value))
    train_valid = training_gate_error(result.train, config) is None
    tier = 1. if train_valid else -1.
    tiered = float((tier + bounded) / 2.)
    if not train_valid:
        return tiered
    try:
        penalty = quality_penalty(result.train, config)
    except ValueError as exc:
        if str(exc).startswith("non_finite_quality_penalty_metric:"):
            return float(error_fitness)
        raise
    return tiered * penalty


def _gate(train: SplitMetrics, validation: SplitMetrics, config: MiningConfig) -> str | None:
    g = config.scoring.quality_gates
    if train.coverage_ratio < g.get("min_coverage_ratio", .6): return "low_coverage"
    if train.active_days < g.get("min_active_days", 200): return "insufficient_active_days"
    min_ic_day_ratio = g.get("min_ic_valid_day_ratio", .8)
    if train.ic_valid_day_ratio < min_ic_day_ratio: return "low_train_ic_day_coverage"
    if validation.ic_valid_day_ratio < min_ic_day_ratio: return "low_validation_ic_day_coverage"
    min_robust_ratio = g.get("min_robust_ic_day_ratio", .8)
    if train.robust_ic_day_ratio < min_robust_ratio: return "low_train_cross_section_breadth"
    if validation.robust_ic_day_ratio < min_robust_ratio: return "low_validation_cross_section_breadth"
    min_assets = g.get("min_median_assets_per_ic_day", 30)
    if train.median_assets_per_ic_day < min_assets: return "low_train_assets_per_ic_day"
    if validation.median_assets_per_ic_day < min_assets: return "low_validation_assets_per_ic_day"
    if abs(train.ic_mean) < g.get("min_abs_train_ic", .005): return "low_train_ic"
    if train.icir < g.get("min_train_icir", .1): return "low_train_icir"
    if "min_distinct" in g and not train.distinct_per_day >= g["min_distinct"]: return "few_distinct_values"  # port
    if "min_perm_z" in g and not train.perm_z >= g["min_perm_z"]: return "low_train_perm_z"  # port
    if validation.sharpe_net < g.get("min_validation_sharpe_net", 0): return "low_validation_sharpe"
    if g.get("require_same_ic_sign_train_validation", True) and validation.ic_mean <= 0: return "ic_sign_instability"
    return None


def result_to_record(result: EvaluationResult, config: MiningConfig | None = None) -> dict:
    record = {k: v for k, v in asdict(result).items() if k not in ("train", "validation", "test")}
    for split in ("train", "validation", "test", "full"):
        metrics = getattr(result, split)
        if metrics:
            record.update({f"{split}_{k}": v for k, v in asdict(metrics).items()})
            if config is not None and result.status != "error" and split != "full":
                components = report_score_components(metrics, config)
                penalty_components = report_quality_penalty_components(
                    metrics, config,
                )
                if split == "validation":
                    components["stability"] = (
                        _bounded_score(result.stability_score, "stability")
                        if config.scoring.weights["stability"] else 0.
                    )
                for name, value in components.items():
                    record[f"{split}_normalized_{name}"] = value
                    record[f"{split}_contribution_{name}"] = (
                        value * config.scoring.weights[name]
                    )
                for name, value in penalty_components.items():
                    record[f"{split}_quality_penalty_{name}"] = value
                if penalty_components:
                    record[f"{split}_quality_penalty"] = float(
                        np.prod(tuple(penalty_components.values()))
                    )
    return record
