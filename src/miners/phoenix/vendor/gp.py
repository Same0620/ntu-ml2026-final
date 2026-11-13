"""Phoenix GP stage (vendored from ultra_foundry phoenix_tpe_gp/mining/gp.py).

Kept: population initialization from the configured mix (35% best diversified TPE
seeds, 45% fresh pool combinations, 10% mutated combinations, 10% one-field
mutations of the previous same-layer pool), elitism, adaptive random immigrants,
tournament selection, subtree crossover, the seven mutation kinds (operator, window,
field, branch, insert, delete, shrink), depth preservation, hall of fame, patience.

Port changes:
* Checkpoint/resume and global-archive parents were removed (Phoenix's production
  config had max_global_parents_per_depth: 0, and pool formulas are not Phoenix ASTs).
* Size checks use candidate.node_count, i.e. the size of the translated formula
  (Phoenix checked its own node count + 1 against its 64-node cap).
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Sequence

from .console import phoenix_log
from .config import MiningConfig
from .expression import (BinaryNode, CrossSectionalNode, DataFieldNode, FactorCandidate,
                         FactorNode, TimeSeriesNode, UnaryNode, canonicalize, children,
                         export_expression, interaction_depth)
from .operators import names
from .pool import PoolSnapshot


@dataclass(frozen=True)
class GPResult:
    candidates: tuple[FactorCandidate, ...]
    generations_run: int
    invalid_offspring: int
    duplicate_offspring: int
    stage_complete: bool = True


def _random_wrapper(node: FactorNode, rng: random.Random, config: MiningConfig) -> FactorNode:
    allowed = config.operators.allowed_operators
    choices = tuple(
        category
        for category in ("unary", "ts", "cs")
        if names(category, allowed)
    )
    if not choices:
        return node
    choice = rng.choice(choices)
    if choice == "unary":
        return UnaryNode(rng.choice(names("unary", allowed)), node)
    if choice == "ts":
        return TimeSeriesNode(
            rng.choice(names("ts", allowed)),
            node,
            rng.choice(config.operators.windows),
        )
    return CrossSectionalNode(rng.choice(names("cs", allowed)), node)


def _make(depth: int, pool: PoolSnapshot, rng: random.Random, config: MiningConfig) -> FactorCandidate:
    cumulative, exact = pool.cumulative, pool.exact(depth - 1)
    one, two = rng.choice(exact), rng.choice(cumulative)
    if rng.random() < .5: one, two = two, one
    core = BinaryNode(rng.choice(names("binary", config.operators.allowed_operators)), one.candidate.core_ast, two.candidate.core_ast)
    if rng.random() < .4: core = _random_wrapper(core, rng, config)
    scored = CrossSectionalNode(rng.choice(names("cs", config.operators.allowed_operators)), core)
    return FactorCandidate.create(core, scored, "gp", depth, (one.candidate.candidate_id, two.candidate.candidate_id))


def _make_base(rng: random.Random, config: MiningConfig) -> FactorCandidate:
    """Grow one random depth-zero GP individual without prior-layer parents."""
    core: FactorNode = DataFieldNode(rng.choice(config.data.fields))
    for _ in range(rng.choices((0, 1, 2), weights=(.35, .45, .20))[0]):
        core = _random_wrapper(core, rng, config)
    core = canonicalize(core)
    scored = CrossSectionalNode(rng.choice(names("cs", config.operators.allowed_operators)), core)
    return FactorCandidate.create(core, scored, "gp", 0, ())


def _replace(node: FactorNode, target: FactorNode, replacement: FactorNode) -> FactorNode:
    if node is target: return replacement
    if isinstance(node, BinaryNode): return BinaryNode(node.operator, _replace(node.left, target, replacement), _replace(node.right, target, replacement), node.parameters)
    if isinstance(node, UnaryNode): return UnaryNode(node.operator, _replace(node.child, target, replacement), node.parameters)
    if isinstance(node, TimeSeriesNode): return TimeSeriesNode(node.operator, _replace(node.child, target, replacement), node.window, node.parameters)
    if isinstance(node, CrossSectionalNode): return CrossSectionalNode(node.operator, _replace(node.child, target, replacement), node.parameters)
    return node


def _nodes(node):
    out = [node]
    for child in children(node): out.extend(_nodes(child))
    return out


def _replace_field_at(
        node: FactorNode, field_index: int, replacement: str) -> FactorNode:
    """Replace exactly one field occurrence while preserving the tree shape."""
    current = -1

    def visit(value: FactorNode) -> FactorNode:
        nonlocal current
        if isinstance(value, DataFieldNode):
            current += 1
            return (
                DataFieldNode(replacement)
                if current == field_index else value
            )
        if isinstance(value, BinaryNode):
            return BinaryNode(
                value.operator, visit(value.left), visit(value.right),
                value.parameters,
            )
        if isinstance(value, UnaryNode):
            return UnaryNode(value.operator, visit(value.child), value.parameters)
        if isinstance(value, TimeSeriesNode):
            return TimeSeriesNode(
                value.operator, visit(value.child), value.window,
                value.parameters,
            )
        return CrossSectionalNode(
            value.operator, visit(value.child), value.parameters,
        )

    return visit(node)


def mutate_one_field(
        candidate: FactorCandidate, rng: random.Random,
        config: MiningConfig) -> FactorCandidate | None:
    """Warm-start from an incumbent by changing one, and only one, field."""
    occurrences = tuple(
        node for node in _nodes(candidate.core_ast)
        if isinstance(node, DataFieldNode)
    )
    if not occurrences:
        return None
    field_index = rng.randrange(len(occurrences))
    original = occurrences[field_index].field
    replacements = tuple(
        field for field in config.data.fields if field != original
    )
    if not replacements:
        return None
    replacement = rng.choice(replacements)
    new_core = canonicalize(_replace_field_at(
        candidate.core_ast, field_index, replacement,
    ))
    new_scored = canonicalize(_replace_field_at(
        candidate.scored_ast, field_index, replacement,
    ))
    mutated = FactorCandidate.create(
        new_core,
        new_scored,
        "gp_previous_layer_field_mutation",
        candidate.layer,
        (candidate.candidate_id,),
        {
            **dict(candidate.metadata),
            "warm_start": "previous_same_layer",
            "mutated_field_from": original,
            "mutated_field_to": replacement,
        },
    )
    if (
        mutated.canonical_hash == candidate.canonical_hash
        or mutated.depth != candidate.depth
        or mutated.node_count > config.operators.max_node_count
    ):
        return None
    return mutated


def mutate(candidate: FactorCandidate, pool: PoolSnapshot, rng: random.Random,
           config: MiningConfig) -> FactorCandidate | None:
    core = candidate.core_ast; operation = rng.choice(("operator", "window", "field", "branch", "insert", "delete", "shrink"))
    possible = _nodes(core); target = rng.choice(possible)
    replacement = target
    if operation == "operator":
        if isinstance(target, BinaryNode): replacement = BinaryNode(rng.choice(names("binary", config.operators.allowed_operators)), target.left, target.right)
        elif isinstance(target, TimeSeriesNode): replacement = TimeSeriesNode(rng.choice(names("ts", config.operators.allowed_operators)), target.child, target.window)
        elif isinstance(target, UnaryNode): replacement = UnaryNode(rng.choice(names("unary", config.operators.allowed_operators)), target.child, target.parameters)
        elif isinstance(target, CrossSectionalNode): replacement = CrossSectionalNode(rng.choice(names("cs", config.operators.allowed_operators)), target.child)
    elif operation == "window" and isinstance(target, TimeSeriesNode): replacement = TimeSeriesNode(target.operator, target.child, rng.choice(config.operators.windows))
    elif operation == "field" and isinstance(target, DataFieldNode): replacement = DataFieldNode(rng.choice(config.data.fields))
    elif operation == "branch":
        sources = [entry.candidate for entry in pool.cumulative]
        if sources:
            replacement = rng.choice(sources).core_ast
    elif operation == "insert": replacement = _random_wrapper(target, rng, config)
    elif operation in ("delete", "shrink") and not isinstance(target, DataFieldNode): replacement = rng.choice(children(target))
    new_core = canonicalize(_replace(core, target, replacement))
    if interaction_depth(new_core) != candidate.depth: return None
    child = FactorCandidate.create(new_core, CrossSectionalNode(rng.choice(names("cs", config.operators.allowed_operators)), new_core), "gp", candidate.layer, (candidate.candidate_id,))
    return child if child.node_count <= config.operators.max_node_count else None


def crossover(left: FactorCandidate, right: FactorCandidate, rng: random.Random, config: MiningConfig) -> FactorCandidate | None:
    target = rng.choice(_nodes(left.core_ast)); donor = rng.choice(_nodes(right.core_ast))
    core = canonicalize(_replace(left.core_ast, target, donor))
    if interaction_depth(core) != left.depth: return None
    child = FactorCandidate.create(core, CrossSectionalNode(rng.choice(names("cs", config.operators.allowed_operators)), core), "gp", left.layer,
                                   (left.candidate_id, right.candidate_id))
    return child if child.node_count <= config.operators.max_node_count else None


def run_gp(depth: int, pool: PoolSnapshot, tpe_seeds: tuple[FactorCandidate, ...], config: MiningConfig,
           batch_fitness: Callable[[Sequence[FactorCandidate]], Sequence[float]],
           event_logger: Callable[[str, dict], None] | None = None,
           excluded_hashes: frozenset[str] = frozenset(),
           previous_same_layer: tuple[FactorCandidate, ...] = (),
           seed_offset: int = 0) -> GPResult:
    if depth < config.gp.enabled_from_depth: return GPResult((), 0, 0, 0)
    generations = int(config.gp.generations.get(depth, 0))
    if generations == 0:
        return GPResult((), 0, 0, 0)
    if depth > 0 and (not pool.exact(depth - 1) or not pool.cumulative):
        # port: like TPE's "source pool is empty" pruning (Phoenix's _make would raise)
        phoenix_log("GP", f"L{depth} skipped | source pool is empty")
        return GPResult((), 0, 0, 0)
    rng = random.Random(config.run.seed + 10_000 + depth + seed_offset)
    size = config.gp.population_size[depth]

    def fresh_make() -> FactorCandidate:
        def create() -> FactorCandidate:
            if depth == 0:
                return _make_base(rng, config)
            return _make(depth, pool, rng, config)

        candidate = create()
        for _ in range(49):
            if (candidate.canonical_hash not in excluded_hashes
                    and candidate.node_count <= config.operators.max_node_count):
                break
            candidate = create()
        return candidate

    initialization = dict(config.gp.initialization)
    if "from_top_tpe" in initialization and "from_tpe" not in initialization:
        initialization["from_tpe"] = initialization.pop("from_top_tpe")
    if not initialization:
        initialization = {
            "from_tpe": .35, "from_pool_combinations": .45,
            "mutated_pool_members": .10, "from_global_archive": 0.,
            "from_previous_layer": .10, "random_valid": 0.,
        }
    source_names = (
        "from_tpe", "from_pool_combinations", "mutated_pool_members",
        "from_global_archive", "from_previous_layer", "random_valid",
    )
    if depth == 0:
        counts = {name: 0 for name in source_names}
        counts["random_valid"] = size
    else:
        counts = {
            name: int(size * float(initialization.get(name, 0.)))
            for name in source_names
        }
        counts["from_pool_combinations"] += size - sum(counts.values())
    population = [candidate for candidate in tpe_seeds
                  if candidate.canonical_hash not in excluded_hashes][
                      :counts["from_tpe"]
                  ]
    # Missing TPE inputs safely fall back to fresh local combinations.
    fallback = counts["from_tpe"] - len(population)
    for _ in range(counts["from_pool_combinations"] + fallback):
        population.append(fresh_make())
    for _ in range(counts["mutated_pool_members"]):
        base = fresh_make()
        population.append(mutate(base, pool, rng, config) or base)
    occupied = {candidate.canonical_hash for candidate in population}
    previous_target = counts["from_previous_layer"]
    previous_mutations: list[FactorCandidate] = []
    if previous_same_layer and previous_target:
        attempts = 0
        attempt_limit = max(previous_target * 20, len(previous_same_layer))
        while len(previous_mutations) < previous_target and attempts < attempt_limit:
            source = previous_same_layer[attempts % len(previous_same_layer)]
            attempts += 1
            candidate = mutate_one_field(source, rng, config)
            if candidate is None or candidate.canonical_hash in occupied:
                continue
            previous_mutations.append(candidate)
            occupied.add(candidate.canonical_hash)
    population.extend(previous_mutations)
    missing_previous_fallback = previous_target - len(previous_mutations)
    for _ in range(counts["from_global_archive"] + counts["random_valid"] + missing_previous_fallback):
        population.append(fresh_make())
    population = population[:size]
    while len(population) < size:
        population.append(fresh_make())
    rng.shuffle(population)
    hall: dict[str, tuple[float, FactorCandidate]] = {}
    invalid = duplicates = 0
    stale = 0
    best = -float("inf")
    generation_immigrants = 0
    generation = -1

    for generation in range(generations):
        unique = {c.canonical_hash: c for c in population
                  if c.canonical_hash not in excluded_hashes}
        duplicates += len(population) - len(unique)
        generation_candidates = tuple(unique.values())
        generation_scores = tuple(batch_fitness(generation_candidates))
        if len(generation_scores) != len(generation_candidates):
            raise ValueError("batch_fitness must return one score per candidate")
        scored = sorted(zip(generation_scores, generation_candidates), key=lambda x: x[0], reverse=True)
        for score, candidate in scored: hall.setdefault(candidate.canonical_hash, (score, candidate))
        if scored and scored[0][0] > best:
            best, stale = scored[0][0], 0
        else: stale += 1
        generation_best = scored[0][0] if scored else -float("inf")
        phoenix_log(
            "GP",
            f"L{depth} generation={generation + 1}/{generations}"
            f" | population={len(population)}"
            f" | unique={len(unique)}"
            f" | generation_best={generation_best:.6f}"
            f" | run_best={best:.6f}"
            f" | hall={len(hall)}"
            f" | stale={stale}/{config.gp.patience}"
            f" | immigrants={generation_immigrants}"
            f" | invalid={invalid}"
            f" | duplicates={duplicates}",
        )
        if event_logger is not None:
            event_logger("gp_generation", {
                "depth": depth, "generation": generation + 1, "generation_best": generation_best,
                "run_best": best, "hall_size": len(hall), "stale": stale,
                "generation_best_expression": export_expression(scored[0][1].scored_ast) if scored else None,
            })
        if stale >= config.gp.patience:
            break
        if generation + 1 >= generations:
            break
        elites = [c for _, c in scored[:max(1, int(size * config.gp.elite_fraction))]]; next_population = list(elites)
        immigrant_fraction = config.novelty.gp_random_immigrant_fraction
        if config.novelty.enabled and config.novelty.adaptive_exploration:
            immigrant_fraction = min(
                config.novelty.max_random_fraction,
                immigrant_fraction * (1 + stale),
            )
        requested_immigrants = int(round(size * immigrant_fraction))
        if config.novelty.enabled and immigrant_fraction > 0:
            requested_immigrants = max(1, requested_immigrants)
        generation_immigrants = (
            min(size - len(next_population), requested_immigrants)
            if config.novelty.enabled else 0
        )
        occupied = {candidate.canonical_hash for candidate in next_population}
        for _ in range(generation_immigrants):
            immigrant = fresh_make()
            for _attempt in range(9):
                if immigrant.canonical_hash not in occupied:
                    break
                immigrant = fresh_make()
            next_population.append(immigrant)
            occupied.add(immigrant.canonical_hash)
        def tournament(): return max(rng.sample(scored, min(config.gp.tournament_size, len(scored))), key=lambda x: x[0])[1]
        while len(next_population) < size:
            value = rng.random()
            if value < config.gp.crossover_probability: child = crossover(tournament(), tournament(), rng, config)
            elif value < config.gp.crossover_probability + config.gp.mutation_probability: child = mutate(tournament(), pool, rng, config)
            else: child = tournament()
            if child is None:
                invalid += 1
                child = fresh_make()
            elif child.canonical_hash in excluded_hashes:
                duplicates += 1
                child = fresh_make()
            next_population.append(child)
        population = next_population
    return GPResult(
        tuple(pair[1] for pair in sorted(
            hall.values(), key=lambda pair: pair[0], reverse=True,
        )),
        generation + 1,
        invalid,
        duplicates,
        True,
    )
