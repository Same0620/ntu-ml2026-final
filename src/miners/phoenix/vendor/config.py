"""Phoenix mining configuration (vendored from ultra_foundry phoenix_tpe_gp/mining/config.py).

Port changes (see ../README.md and ../VENDORED.md):
* DataConfig keeps only what our adapter uses (fields, dates, Phoenix's listing and
  liquidity masks); parquet catalog / discovery / limit-up options were removed.
* TargetConfig defaults to entry_lag=0, exit_lag=1: our fields are already lagged
  (row t = known before day t's open) and the target is the same-row r_res.
* Defaults follow config/arms/phoenix_tpe_gp.yaml except where our setting differs
  (marked "port:"); ScoringConfig gains `portfolio`; SubmissionConfig is the arm
  YAML's `submission` section; NoveltyConfig drops the writable-archive fields.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


def _int_keys(value: Mapping[Any, Any]) -> dict[int, Any]:
    return {int(k): v for k, v in value.items()}


@dataclass(frozen=True)
class RunConfig:
    name: str = "phoenix_tpe_gp"
    seed: int = 423
    max_depth: int = 2          # port: YAML used 3 with a 64-node cap; ours is 20 nodes
    cycles: int = 1             # port: Phoenix repeats cycles forever; one miner run does N


@dataclass(frozen=True)
class DataConfig:
    start_date: str = "2020-01-01"
    end_date: str = "2022-12-31"
    fields: tuple[str, ...] = ()
    min_listing_observations: int = 5
    min_value_dollars: float = 20_000_000


@dataclass(frozen=True)
class TargetConfig:
    entry_lag: int = 0          # port: fields are already lagged; target is same-row r_res
    exit_lag: int = 1           # port: 1-day open->close (Phoenix: 5-day horizon)
    return_type: str = "simple"


@dataclass(frozen=True)
class SplitConfig:
    train: tuple[str, str] = ("2020-01-01", "2021-12-31")
    validation: tuple[str, str] = ("2022-01-01", "2022-12-31")
    test: tuple[str, str] | None = None     # port: never used (our valid/test stay unseen)


@dataclass(frozen=True)
class OperatorConfig:
    windows: tuple[int, ...] = (5, 10, 15, 21, 40, 63, 126, 250)   # port: 252 -> 250 (gate cap)
    max_node_count: int = 20    # port: the admission gate's cap, counted on OUR formula
    allowed_operators: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScoringConfig:
    method: str = "robust_v1"
    transaction_cost_bps: float = 0.0       # port: no transaction costs in our task
    free_nodes: int = 10                    # port: our gate's free_nodes (formula nodes)
    complexity_penalty_per_node: float = 0.003
    portfolio: str = "half"                 # port: long top half / short bottom half
    weights: Mapping[str, float] = field(default_factory=lambda: {"ic": .2, "icir": .15, "monotonicity": .05, "sharpe": .5, "stability": .05, "coverage": .05})
    scales: Mapping[str, float] = field(default_factory=lambda: {"ic": .04, "icir": .5, "slope_bps": 2., "sharpe": 2.})
    # port: one gate added, min_perm_z (stock-label permutation test of FactorStore.incremental
    # on the train split; 3.5 ~ the admission cut for ~10k tries (4.5) x sqrt(2/3 of the years))
    # and min_distinct (our admission's ">= 30 distinct values per day" rule)
    quality_gates: Mapping[str, Any] = field(default_factory=lambda: {"min_perm_z": 3.5, "min_distinct": 30})
    quality_penalty_thresholds: Mapping[str, float] = field(default_factory=lambda: {
        "annual_return_net": .03,
        "sharpe_net": 2.,
        "ic_mean": .01,
        "icir": .15,
        "max_drawdown": -.20,
    })
    quality_penalty_ceiling_multiple: float = 5.
    quality_penalty_floor: float = .1
    # Central's fitness policy (ultra config/system.yaml mining_policy): uniform weights
    # while the archive holds <= 100 factors; metric_scales as configured there.
    central_policy_version: str | None = "fitness_policy_v1"
    central_weight_version: str | None = "uniform"
    central_weights: Mapping[str, float] = field(default_factory=lambda: {
        "ic": .2, "icir": .2, "net_sharpe": .2, "annual_return": .2, "maximum_drawdown": .2})
    central_scales: Mapping[str, float] = field(default_factory=lambda: {
        "ic": .02, "icir": .20, "net_sharpe": 1., "annual_return": .04, "maximum_drawdown": .05})


@dataclass(frozen=True)
class SimilarityConfig:
    return_full_weight_below: float = .30
    max_return_correlation: float = .60
    max_structural_similarity: float = .85


@dataclass(frozen=True)
class PoolConfig:
    sizes: Mapping[int, int] = field(default_factory=lambda: {0: 60, 1: 80, 2: 100})
    min_base_score: float = 0.0
    fill_with_accepted_fallback: bool = True
    fill_from_global_archive_when_short: bool = False
    allow_underfilled_when_exhausted: bool = True
    max_per_primary_field: int = 6
    max_per_binary_operator: int = 12
    allow_constraint_relaxation: bool = True


@dataclass(frozen=True)
class TPEConfig:
    trials: Mapping[int, int] = field(default_factory=lambda: {0: 500, 1: 600, 2: 700})
    max_trials: Mapping[int, int] = field(default_factory=lambda: {0: 1000, 1: 1500, 2: 1500})
    extension_batch_size: int = 100
    startup_trials: int = 80
    parallel_workers: int = 1
    batch_size: int = 100
    sampler: str = "tpe"
    stopping_mode: str = "adaptive"


@dataclass(frozen=True)
class GPConfig:
    enabled_from_depth: int = 1
    population_size: Mapping[int, int] = field(default_factory=lambda: {1: 200, 2: 300})
    generations: Mapping[int, int] = field(default_factory=lambda: {1: 10, 2: 15})
    parallel_workers: int = 1
    elite_fraction: float = .10
    crossover_probability: float = .55
    mutation_probability: float = .35
    reproduction_probability: float = .10
    tournament_size: int = 5
    patience: int = 10
    initialization: Mapping[str, float] = field(default_factory=dict)
    seed_selection: str = "diversified"
    building_block_seed_fraction: float = .10


@dataclass(frozen=True)
class RuntimeConfig:
    dtype: str = "float64"              # port: raw price/volume levels need float64 sums
    evaluation_backend: str = "auto"    # auto | cuda | cpu (the torch evaluator on either)
    cuda_device: str = "cuda"
    cuda_batch_size: int = 100


@dataclass(frozen=True)
class NoveltyConfig:
    enabled: bool = True
    tpe_random_probability: float = .05
    gp_random_immigrant_fraction: float = .05
    adaptive_exploration: bool = True
    max_random_fraction: float = .25
    max_global_parents_per_depth: int = 0
    current_layer_search_novelty: bool = True
    # port: the external ("global") archive is our factor pool, store.pool("stock")
    use_pool_archive: bool = True


@dataclass(frozen=True)
class SubmissionConfig:
    """The arm YAML's `submission` section, used by the quality-diversity finalizer."""
    mode: str = "quality_diversity"     # port: YAML used central_authoritative (send all)
    correlation_split: str = "validation"
    diversity_full_weight_below: float = .30
    correlation_hard_limit: float = .90
    minimum_correlation_observations: int = 20
    selection_shortlist_multiplier: int = 5
    max_proposals: int = 50             # Phoenix manifest: maximum_new_candidates_per_tick


@dataclass(frozen=True)
class MiningConfig:
    run: RunConfig
    data: DataConfig
    target: TargetConfig
    splits: SplitConfig
    operators: OperatorConfig
    scoring: ScoringConfig
    similarity: SimilarityConfig
    pool: PoolConfig
    tpe: TPEConfig
    gp: GPConfig
    runtime: RuntimeConfig
    novelty: NoveltyConfig
    submission: SubmissionConfig = field(default_factory=SubmissionConfig)

    def validate(self) -> None:
        if self.run.max_depth < 0:
            raise ValueError("run.max_depth must be non-negative")
        if self.run.cycles < 1:
            raise ValueError("run.cycles must be >= 1")
        if self.target.entry_lag < 0 or self.target.exit_lag <= self.target.entry_lag:
            raise ValueError("target requires 0 <= entry_lag < exit_lag")
        if self.target.return_type != "simple":
            raise ValueError("only simple target returns are supported")
        if not self.data.fields:
            raise ValueError("data.fields cannot be empty")
        if self.scoring.portfolio not in {"half", "linear"}:
            raise ValueError("scoring.portfolio must be half or linear")
        if not 0 <= self.similarity.max_return_correlation <= 1:
            raise ValueError("similarity.max_return_correlation must be in [0, 1]")
        if not 0 <= self.similarity.return_full_weight_below < self.similarity.max_return_correlation:
            raise ValueError(
                "similarity.return_full_weight_below must be in [0, max_return_correlation)"
            )
        if not 0 <= self.similarity.max_structural_similarity <= 1:
            raise ValueError("similarity.max_structural_similarity must be in [0, 1]")
        if self.runtime.evaluation_backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("runtime.evaluation_backend must be auto, cpu, or cuda")
        if self.runtime.cuda_batch_size < 1:
            raise ValueError("runtime.cuda_batch_size must be >= 1")
        if self.tpe.extension_batch_size < 1:
            raise ValueError("tpe.extension_batch_size must be >= 1")
        if self.tpe.batch_size < 1:
            raise ValueError("tpe.batch_size must be >= 1")
        if self.tpe.sampler not in {"tpe", "random"}:
            raise ValueError("tpe.sampler must be tpe or random")
        if self.tpe.stopping_mode not in {"adaptive", "fixed"}:
            raise ValueError("tpe.stopping_mode must be adaptive or fixed")
        tpe_depths = set(self.tpe.trials) | set(self.tpe.max_trials)
        for depth in tpe_depths:
            trials = int(self.tpe.trials.get(depth, 0))
            maximum = int(self.tpe.max_trials.get(depth, trials))
            if trials < 0:
                raise ValueError(f"tpe.trials[{depth}] must be >= 0")
            if maximum < 0:
                raise ValueError(f"tpe.max_trials[{depth}] must be >= 0")
            if (trials == 0) != (maximum == 0):
                raise ValueError(
                    f"tpe.trials[{depth}] and tpe.max_trials[{depth}] must "
                    "both be zero to disable the stage"
                )
            if maximum < trials:
                raise ValueError(
                    f"tpe.max_trials[{depth}] must be >= tpe.trials[{depth}]"
                )
        if self.novelty.max_global_parents_per_depth < 0:
            raise ValueError("novelty.max_global_parents_per_depth must be >= 0")
        for name in ("tpe_random_probability", "gp_random_immigrant_fraction",
                     "max_random_fraction"):
            if not 0 <= getattr(self.novelty, name) <= 1:
                raise ValueError(f"novelty.{name} must be in [0, 1]")
        if self.novelty.gp_random_immigrant_fraction > self.novelty.max_random_fraction:
            raise ValueError(
                "novelty.gp_random_immigrant_fraction cannot exceed max_random_fraction"
            )
        if abs(sum(self.scoring.weights.values()) - 1.0) > 1e-9:
            raise ValueError("scoring weights must sum to 1")
        central_metrics = {
            "ic", "icir", "net_sharpe", "annual_return",
            "maximum_drawdown",
        }
        if self.scoring.central_weights or self.scoring.central_scales:
            if set(self.scoring.central_weights) != central_metrics:
                raise ValueError(
                    "scoring.central_weights must contain exactly "
                    f"{sorted(central_metrics)}"
                )
            if set(self.scoring.central_scales) != central_metrics:
                raise ValueError(
                    "scoring.central_scales must contain exactly "
                    f"{sorted(central_metrics)}"
                )
            if abs(sum(self.scoring.central_weights.values()) - 1.0) > 1e-8:
                raise ValueError("scoring.central_weights must sum to 1")
            if any(
                not math.isfinite(float(value)) or float(value) < 0
                for value in self.scoring.central_weights.values()
            ):
                raise ValueError("scoring.central_weights must be finite and nonnegative")
            if any(
                not math.isfinite(float(value)) or float(value) <= 0
                for value in self.scoring.central_scales.values()
            ):
                raise ValueError("scoring.central_scales must be positive and finite")
            if not self.scoring.central_weight_version:
                raise ValueError(
                    "scoring.central_weight_version is required with Central weights"
                )
        expected_penalties = {
            "annual_return_net", "sharpe_net", "ic_mean", "icir",
            "max_drawdown",
        }
        if set(self.scoring.quality_penalty_thresholds) != expected_penalties:
            raise ValueError(
                "scoring.quality_penalty_thresholds must contain exactly "
                f"{sorted(expected_penalties)}"
            )
        for name, value in self.scoring.quality_penalty_thresholds.items():
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(
                    f"scoring.quality_penalty_thresholds.{name} must be finite"
                )
            if name == "max_drawdown" and numeric >= 0:
                raise ValueError("max_drawdown quality threshold must be negative")
            if name != "max_drawdown" and numeric <= 0:
                raise ValueError(f"{name} quality threshold must be positive")
        if (not math.isfinite(self.scoring.quality_penalty_ceiling_multiple)
                or self.scoring.quality_penalty_ceiling_multiple <= 1):
            raise ValueError(
                "scoring.quality_penalty_ceiling_multiple must be > 1"
            )
        if (not math.isfinite(self.scoring.quality_penalty_floor)
                or not 0. <= self.scoring.quality_penalty_floor < 1.):
            raise ValueError(
                "scoring.quality_penalty_floor must be in [0, 1)"
            )
        probabilities = self.gp.crossover_probability + self.gp.mutation_probability + self.gp.reproduction_probability
        if abs(probabilities - 1.0) > 1e-9:
            raise ValueError("GP crossover/mutation/reproduction probabilities must sum to 1")
        if self.gp.seed_selection not in {"top", "diversified"}:
            raise ValueError("gp.seed_selection must be top or diversified")
        if not 0 <= self.gp.building_block_seed_fraction <= 1:
            raise ValueError("gp.building_block_seed_fraction must be in [0, 1]")
        for depth, generations in self.gp.generations.items():
            if generations < 0:
                raise ValueError(f"gp.generations[{depth}] must be >= 0")
            if generations > 0 and self.gp.population_size.get(depth, 0) < 2:
                raise ValueError(
                    f"gp.population_size[{depth}] must be >= 2 when GP is enabled"
                )
        explicitly_configured_stages = (
            set(self.tpe.trials) & set(self.gp.generations)
        )
        for depth in explicitly_configured_stages:
            tpe_trials = int(self.tpe.trials.get(depth, 0))
            gp_generations = (
                int(self.gp.generations.get(depth, 0))
                if depth >= self.gp.enabled_from_depth else 0
            )
            if tpe_trials == 0 and gp_generations == 0:
                raise ValueError(
                    f"depth {depth} disables both TPE and GP; at least one "
                    "search stage must have a positive budget"
                )
        if (int(self.tpe.trials.get(0, 0)) == 0
                and self.gp.enabled_from_depth > 0):
            raise ValueError(
                "TPE-free depth 0 requires gp.enabled_from_depth: 0"
            )
        if self.gp.initialization:
            allowed = {
                "from_tpe", "from_top_tpe", "from_pool_combinations",
                "mutated_pool_members", "from_global_archive",
                "from_previous_layer", "random_valid",
            }
            unknown = set(self.gp.initialization) - allowed
            if unknown:
                raise ValueError(
                    f"unknown gp.initialization keys: {sorted(unknown)}"
                )
            normalized = dict(self.gp.initialization)
            if "from_top_tpe" in normalized:
                if "from_tpe" in normalized:
                    raise ValueError(
                        "gp.initialization cannot contain both from_tpe and from_top_tpe"
                    )
                normalized["from_tpe"] = normalized.pop("from_top_tpe")
            if any(not 0 <= float(value) <= 1 for value in normalized.values()):
                raise ValueError("gp.initialization fractions must be in [0, 1]")
            if abs(sum(float(value) for value in normalized.values()) - 1.) > 1e-9:
                raise ValueError("gp.initialization fractions must sum to 1")
        for name in ("train", "validation", "test"):
            date_range = getattr(self.splits, name)
            if date_range is None:
                continue
            start, end = date_range
            if start > end:
                raise ValueError(f"invalid {name} split")
        if self.splits.train[1] >= self.splits.validation[0]:
            raise ValueError("train and validation splits must be ordered and non-overlapping")
        if self.splits.test is not None and self.splits.validation[1] >= self.splits.test[0]:
            raise ValueError("validation and test splits must be ordered and non-overlapping")
        if self.submission.mode not in {"quality_diversity", "central_authoritative"}:
            raise ValueError("submission.mode must be quality_diversity or central_authoritative")
        if not (0 <= self.submission.diversity_full_weight_below
                < self.submission.correlation_hard_limit <= 1):
            raise ValueError("submission correlation thresholds are invalid")

    def canonical_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    @property
    def config_hash(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"), default=str)
        return sha256(raw.encode()).hexdigest()


_SECTIONS = {
    "run": RunConfig, "data": DataConfig, "target": TargetConfig,
    "splits": SplitConfig, "operators": OperatorConfig, "scoring": ScoringConfig,
    "similarity": SimilarityConfig, "pool": PoolConfig, "tpe": TPEConfig,
    "gp": GPConfig, "runtime": RuntimeConfig,
    "novelty": NoveltyConfig, "submission": SubmissionConfig,
}


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(dict(out[key]), value)
        else:
            out[key] = value
    return out


def _construct(cls: type, values: Mapping[str, Any]):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    values = dict(values)
    for key in ("fields", "windows", "allowed_operators"):
        if key in values and values[key] is not None:
            values[key] = tuple(values[key])
    if cls is DataConfig:
        for key in ("start_date", "end_date"):
            if key in values:
                values[key] = values[key].isoformat() if hasattr(values[key], "isoformat") else str(values[key])
    if cls is SplitConfig:
        for key in ("train", "validation", "test"):
            if key in values and values[key] is not None:
                values[key] = tuple(
                    item.isoformat() if hasattr(item, "isoformat") else str(item)
                    for item in values[key]
                )
    if cls is PoolConfig and "sizes" in values:
        values["sizes"] = _int_keys(values["sizes"])
    if cls is TPEConfig:
        for key in ("trials", "max_trials"):
            if key in values:
                values[key] = _int_keys(values[key])
    if cls is GPConfig:
        for key in ("population_size", "generations"):
            if key in values:
                values[key] = _int_keys(values[key])
    return cls(**values)


def _load_raw_config(path: Path, loading: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in loading:
        chain = " -> ".join(str(item) for item in (*loading, path))
        raise ValueError(f"cyclic configuration inheritance: {chain}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"configuration root must be a mapping: {path}")
    raw = dict(raw)
    base_name = raw.pop("_base_", None)
    if not base_name:
        return raw
    base_path = (path.parent / str(base_name)).resolve()
    if not base_path.exists():
        raise FileNotFoundError(f"base configuration does not exist: {base_path}")
    return _merge(_load_raw_config(base_path, (*loading, path)), raw)


def load_config(path: str | Path) -> MiningConfig:
    path = Path(path).resolve()
    raw = _load_raw_config(path)
    return config_from_mapping(raw)


def config_from_mapping(raw: Mapping[str, Any]) -> MiningConfig:
    """Construct a config from framework-resolved, in-memory settings."""
    missing = (set(_SECTIONS) - {"novelty", "submission"}) - set(raw)
    if missing:
        raise ValueError(f"missing configuration sections: {sorted(missing)}")
    config = MiningConfig(**{
        name: _construct(cls, raw.get(name, {})) for name, cls in _SECTIONS.items()
    })
    config.validate()
    return config
