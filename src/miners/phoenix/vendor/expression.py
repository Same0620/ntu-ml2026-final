"""Phoenix factor AST (vendored from ultra_foundry phoenix_tpe_gp/mining/expression.py).

Port change: `FactorCandidate.node_count` is computed by a pluggable size function
(`set_size_function`). The adapter installs "size of the translated formula in our
language" (src/core/formula.size), so every Phoenix node-count check (TPE pruning, GP
validity, complexity penalty) uses the admission gate's own node count.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from typing import Any, Mapping, TypeAlias


def _params(value: Mapping[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    if not value:
        return ()
    normalized = []
    for key, item in sorted(value.items()):
        if isinstance(item, float) and item.is_integer():
            item = int(item)
        normalized.append((str(key), item))
    return tuple(normalized)


@dataclass(frozen=True)
class DataFieldNode:
    field: str


@dataclass(frozen=True)
class UnaryNode:
    operator: str
    child: "FactorNode"
    parameters: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "parameters", _params(dict(self.parameters)))


@dataclass(frozen=True)
class TimeSeriesNode:
    operator: str
    child: "FactorNode"
    window: int
    parameters: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "window", int(self.window))
        object.__setattr__(self, "parameters", _params(dict(self.parameters)))


@dataclass(frozen=True)
class CrossSectionalNode:
    operator: str
    child: "FactorNode"
    parameters: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "parameters", _params(dict(self.parameters)))


@dataclass(frozen=True)
class BinaryNode:
    operator: str
    left: "FactorNode"
    right: "FactorNode"
    parameters: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "parameters", _params(dict(self.parameters)))


FactorNode: TypeAlias = DataFieldNode | UnaryNode | TimeSeriesNode | CrossSectionalNode | BinaryNode

COMMUTATIVE = {
    "interaction_add", "interaction_mul", "interaction_add_z", "interaction_mul_z",
    "interaction_add_r",
}
ALIASES = {"cs_standardize": "cs_zscore"}


def children(node: FactorNode) -> tuple[FactorNode, ...]:
    if isinstance(node, DataFieldNode):
        return ()
    if isinstance(node, BinaryNode):
        return node.left, node.right
    return (node.child,)


def interaction_depth(node: FactorNode) -> int:
    if isinstance(node, DataFieldNode):
        return 0
    if isinstance(node, BinaryNode):
        return max(interaction_depth(node.left), interaction_depth(node.right)) + 1
    return interaction_depth(node.child)


def node_count(node: FactorNode) -> int:
    return 1 + sum(node_count(child) for child in children(node))


_SIZE_FUNCTION = node_count


def set_size_function(function) -> None:
    """Install the function FactorCandidate uses for node_count (port addition)."""
    global _SIZE_FUNCTION
    _SIZE_FUNCTION = function or node_count


def candidate_size(node: FactorNode) -> int:
    return int(_SIZE_FUNCTION(node))


def canonicalize(node: FactorNode) -> FactorNode:
    if isinstance(node, DataFieldNode):
        return DataFieldNode(node.field.strip())
    operator = ALIASES.get(node.operator, node.operator)
    if isinstance(node, UnaryNode):
        return UnaryNode(operator, canonicalize(node.child), node.parameters)
    if isinstance(node, TimeSeriesNode):
        return TimeSeriesNode(operator, canonicalize(node.child), node.window, node.parameters)
    if isinstance(node, CrossSectionalNode):
        return CrossSectionalNode(operator, canonicalize(node.child), node.parameters)
    left, right = canonicalize(node.left), canonicalize(node.right)
    if operator in COMMUTATIVE and canonical_json(left) > canonical_json(right):
        left, right = right, left
    return BinaryNode(operator, left, right, node.parameters)


def to_dict(node: FactorNode) -> dict[str, Any]:
    if isinstance(node, DataFieldNode):
        return {"type": "field", "field": node.field}
    base = {"operator": node.operator, "parameters": dict(node.parameters)}
    if isinstance(node, UnaryNode):
        return {"type": "unary", "child": to_dict(node.child), **base}
    if isinstance(node, TimeSeriesNode):
        return {"type": "ts", "child": to_dict(node.child), "window": node.window, **base}
    if isinstance(node, CrossSectionalNode):
        return {"type": "cs", "child": to_dict(node.child), **base}
    return {"type": "binary", "left": to_dict(node.left), "right": to_dict(node.right), **base}


def from_dict(value: Mapping[str, Any]) -> FactorNode:
    kind = value["type"]
    if kind == "field":
        return DataFieldNode(str(value["field"]))
    params = _params(value.get("parameters"))
    if kind == "unary":
        return UnaryNode(value["operator"], from_dict(value["child"]), params)
    if kind == "ts":
        return TimeSeriesNode(value["operator"], from_dict(value["child"]), value["window"], params)
    if kind == "cs":
        return CrossSectionalNode(value["operator"], from_dict(value["child"]), params)
    if kind == "binary":
        return BinaryNode(value["operator"], from_dict(value["left"]), from_dict(value["right"]), params)
    raise ValueError(f"unknown node type: {kind}")


def canonical_json(node: FactorNode) -> str:
    return json.dumps(to_dict(canonicalize(node)), sort_keys=True, separators=(",", ":"))


def expression_hash(node: FactorNode) -> str:
    return sha256(canonical_json(node).encode()).hexdigest()


def export_expression(node: FactorNode) -> str:
    node = canonicalize(node)
    if isinstance(node, DataFieldNode):
        return node.field
    if isinstance(node, TimeSeriesNode):
        return f"{node.operator}({export_expression(node.child)}, {node.window})"
    if isinstance(node, BinaryNode):
        return f"{node.operator}({export_expression(node.left)}, {export_expression(node.right)})"
    args = export_expression(node.child)
    params = dict(node.parameters)
    if "scale" in params and params["scale"] != 1:
        args = f"{params['scale']} * ({args})"
    return f"{node.operator}({args})"


def fields_used(node: FactorNode) -> tuple[str, ...]:
    return tuple(sorted({n.field for n in walk(node) if isinstance(n, DataFieldNode)}))


def binary_operators(node: FactorNode) -> tuple[str, ...]:
    return tuple(n.operator for n in walk(node) if isinstance(n, BinaryNode))


def walk(node: FactorNode):
    yield node
    for child in children(node):
        yield from walk(child)


@dataclass(frozen=True)
class FactorCandidate:
    candidate_id: str
    core_ast: FactorNode
    scored_ast: FactorNode
    canonical_hash: str
    depth: int
    node_count: int
    generator: str
    layer: int
    parent_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @classmethod
    def create(cls, core_ast: FactorNode, scored_ast: FactorNode, generator: str,
               layer: int, parent_ids: tuple[str, ...] = (), metadata: Mapping[str, Any] | None = None):
        core_ast, scored_ast = canonicalize(core_ast), canonicalize(scored_ast)
        digest = expression_hash(scored_ast)
        return cls(digest[:16], core_ast, scored_ast, digest, interaction_depth(core_ast),
                   candidate_size(scored_ast), generator, layer, tuple(parent_ids), metadata or {})


def candidate_to_dict(candidate: FactorCandidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id, "core_ast": to_dict(candidate.core_ast),
        "scored_ast": to_dict(candidate.scored_ast), "canonical_hash": candidate.canonical_hash,
        "depth": candidate.depth, "node_count": candidate.node_count,
        "generator": candidate.generator, "layer": candidate.layer,
        "parent_ids": list(candidate.parent_ids), "metadata": dict(candidate.metadata),
    }


def candidate_from_dict(value: Mapping[str, Any]) -> FactorCandidate:
    return FactorCandidate(
        value["candidate_id"], from_dict(value["core_ast"]), from_dict(value["scored_ast"]),
        value["canonical_hash"], int(value["depth"]), int(value["node_count"]),
        value["generator"], int(value["layer"]), tuple(value.get("parent_ids", ())), value.get("metadata", {}),
    )
