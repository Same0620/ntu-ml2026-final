"""Phoenix operator registry (vendored from ultra_foundry phoenix_tpe_gp/mining/operators.py).

Port changes
------------
* The registry is RESTRICTED to the Phoenix operators that have an exact (or
  order-equivalent) spelling in our formula language (src/core/ops.py OPS plus
  + - * /). Search therefore only ever builds trees that translate into valid
  formulas; src/core is not modified.
* `OperatorSpec.implementation` no longer holds a pandas function: it holds the
  TEMPLATE that renders the operator in our language ({x} = child formula,
  {a}/{b} = left/right formula, {w} = window). Numerics come from the torch
  evaluator (torch_evaluation.py), which implements OUR operator semantics, and
  from src/core/formula.evaluate for the final check.
* Phoenix operators without an equivalent are listed in DROPPED (they are what
  the port report suggests adding to src/core/ops.py).

Operator names, categories, arities, costs and commutativity flags are Phoenix's.
"""
from __future__ import annotations

from dataclasses import dataclass


EPS = 1e-12      # our ops.div masks |b| <= 1e-12 (Phoenix used 1e-8)


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    category: str
    arity: int
    commutative: bool
    associative: bool
    estimated_cost: float
    implementation: str          # translation template into our formula language


def default_registry() -> dict[str, OperatorSpec]:
    specs: dict[str, OperatorSpec] = {}

    def add(name, category, arity, template, commutative=False, associative=False, cost=1.):
        specs[name] = OperatorSpec(name, category, arity, commutative, associative, cost, template)

    # unary (Phoenix: abs, sqrt = signed sqrt, sign, tanh, sigmoid, exp, square)
    add("abs", "unary", 1, "abs({x})")
    add("sqrt", "unary", 1, "ssqrt({x})")
    add("sign", "unary", 1, "sign({x})")
    add("square", "unary", 1, "({x}) * ({x})")
    # cross-section (Phoenix: cs_rank, cs_pct_rank, cs_zscore, cs_gaussian, cs_mad_mean,
    # cs_mad_median, cs_center, cs_normalization, cs_scale, cs_softmax)
    for name, template in {"cs_rank": "cs_rank({x})", "cs_zscore": "cs_zscore({x})",
                           "cs_center": "cs_demean({x})"}.items():
        add(name, "cs", 1, template, cost=2.)
    # time series (Phoenix: ts_mean ts_std ts_sum ts_max ts_min ts_kurt ts_zscore ts_bias
    # ts_snr ts_cv ts_mtm ts_pct_change ts_rank ts_delta)
    for name in ("ts_mean", "ts_std", "ts_sum", "ts_max", "ts_min"):
        add(name, "ts", 1, name + "({x}, {w})", cost=3.)
    for name, template in {
        "ts_zscore": "ts_zscore({x}, {w})",
        "ts_bias": "({x}) / ts_mean({x}, {w}) - 1",
        "ts_snr": "ts_mean({x}, {w}) / ts_std({x}, {w})",
        "ts_cv": "ts_std({x}, {w}) / ts_mean({x}, {w})",
        "ts_mtm": "pct({x}, {w})",
        "ts_rank": "ts_rank({x}, {w})",
        "ts_delta": "delta({x}, {w})",
    }.items():
        add(name, "ts", 1, template, cost=3.)
    # binary interactions (all seven Phoenix interactions are translatable)
    add("interaction_add", "binary", 2, "({a}) + ({b})", True, True)
    add("interaction_sub", "binary", 2, "({a}) - ({b})")
    add("interaction_mul", "binary", 2, "({a}) * ({b})", True, True)
    add("interaction_div", "binary", 2, "({a}) / ({b})")
    add("interaction_add_z", "binary", 2, "cs_zscore({a}) + cs_zscore({b})", True, True)
    add("interaction_sub_z", "binary", 2, "cs_zscore({a}) - cs_zscore({b})")
    add("interaction_mul_z", "binary", 2, "cs_zscore({a}) * cs_zscore({b})", True, True)
    return specs


# Phoenix operators left out, with the reason.
DROPPED = {
    "tanh": "no equivalent (needs exp/tanh in src/core/ops.py)",
    "sigmoid": "no equivalent (needs exp)",
    "exp": "no equivalent",
    "cs_gaussian": "no equivalent (inverse-normal of the cross-sectional percentile)",
    "cs_mad_mean": "no cross-sectional median",
    "cs_mad_median": "no cross-sectional median",
    "cs_normalization": "no cross-sectional min/max",
    "cs_scale": "only up to a per-day factor n (x / cs_mean(abs(x))), and it duplicates the subtree",
    "cs_softmax": "no exp",
    "ts_kurt": "no rolling kurtosis",
    "cs_pct_rank": "same order as cs_rank (ours is the centered rank); kept once as cs_rank",
    "ts_pct_change": "identical to ts_mtm (pct); kept once as ts_mtm",
}

REGISTRY = default_registry()
RUNTIME_METHODS_ACTIVE = False


def names(
    category: str,
    allowed: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    enabled = set(allowed or REGISTRY)
    return tuple(
        name
        for name, spec in REGISTRY.items()
        if spec.category == category and name in enabled
    )
