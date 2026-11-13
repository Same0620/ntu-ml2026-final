"""Parse and evaluate factor formulas written as text.

A formula is a Python-style expression over factor ids, numbers and the operators in
core/ops.py, e.g.

    cs_rank(ts_mean(F0008 / ts_mean(F0005, 20), 5))
    ts_beta(F0101, delay(F0130, 1), 250) * F0130

+ - * / and unary minus are allowed; nothing else (no attribute access, no other names),
so a formula from a file or a GP run cannot execute arbitrary code.
"""
import ast
import re

import pandas as pd

from src.core.ops import OPS, add, div, mul, neg, sub

ID = re.compile(r"F[0-9]{4}\Z")
MAX_LENGTH, MAX_DEPTH, MAX_CONST = 2000, 30, 1e6
_BIN = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: div}


def parse(text):
    if len(text) > MAX_LENGTH:
        raise ValueError(f"formula longer than {MAX_LENGTH} characters")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
        if not _check(tree, 0):
            raise ValueError("a formula must depend on at least one factor")
    except (RecursionError, MemoryError) as e:
        raise ValueError(f"formula too deeply nested ({type(e).__name__})") from None
    return tree


def _check(node, depth):
    """Validate a subtree; returns True if it contains a factor id."""
    if depth > MAX_DEPTH:
        raise ValueError(f"formula nested deeper than {MAX_DEPTH} levels")
    if isinstance(node, ast.Name):
        if not ID.match(node.id):
            raise ValueError(f"unknown name {node.id!r} (factors are written F0001, F0002, ...)")
        return True
    if isinstance(node, ast.Constant):
        v = node.value
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not abs(v) <= MAX_CONST:
            raise ValueError(f"constants must be numbers with |x| <= {MAX_CONST:g}, got {v!r}")
        return False
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BIN:
            raise ValueError(f"operator {type(node.op).__name__} not allowed (use + - * /)")
        return _check(node.left, depth + 1) | _check(node.right, depth + 1)
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise ValueError("only unary minus is allowed")
        return _check(node.operand, depth + 1)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in OPS:
            raise ValueError(f"unknown operator {ast.unparse(node.func)!r}; see core/ops.py OPS")
        if node.keywords:
            raise ValueError(f"{node.func.id}: keyword arguments are not allowed")
        _, n_in, n_win = OPS[node.func.id]
        if len(node.args) != n_in + n_win:
            raise ValueError(f"{node.func.id} takes {n_in} input(s) and {n_win} window argument(s)")
        has = [_check(a, depth + 1) for a in node.args[:n_in]]
        if not any(has):
            raise ValueError(f"{node.func.id} is applied to constants only")
        for a in node.args[n_in:]:
            if not (isinstance(a, ast.Constant) and type(a.value) is int):
                raise ValueError(f"window of {node.func.id} must be a whole number")
        return True
    raise ValueError(f"{type(node).__name__} is not allowed in a formula")


def references(text):
    """Factor ids a formula uses."""
    return sorted({n.id for n in ast.walk(parse(text)) if isinstance(n, ast.Name) and ID.match(n.id)})


def windows(text):
    """Every window argument used in the formula."""
    out = []
    for n in ast.walk(parse(text)):
        if isinstance(n, ast.Call):
            _, n_in, _ = OPS[n.func.id]
            out += [a.value for a in n.args[n_in:]]
    return out


def field_counts(text):
    """How often each factor id appears (e.g. {'F0004': 3, 'F0001': 2})."""
    counts = {}
    for n in ast.walk(parse(text)):
        if isinstance(n, ast.Name) and ID.match(n.id):
            counts[n.id] = counts.get(n.id, 0) + 1
    return counts


def canonical(text):
    """Normalized spelling (spacing, redundant parentheses) used for de-duplication."""
    return ast.unparse(parse(text))


def size(text):
    """Number of nodes (a complexity measure for GP)."""
    return sum(1 for n in ast.walk(parse(text))
               if isinstance(n, (ast.Constant, ast.Call, ast.BinOp, ast.UnaryOp))
               or (isinstance(n, ast.Name) and ID.match(n.id)))


def evaluate(text, get):
    """Value of the formula; `get(id)` returns a factor's date x stock DataFrame."""
    def ev(node):
        if isinstance(node, ast.Name):
            return get(node.id)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            return neg(v) if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        fn, n_in, _ = OPS[node.func.id]
        args = [ev(a) for a in node.args[:n_in]] + [a.value for a in node.args[n_in:]]
        return fn(*args)
    out = ev(parse(text))
    if not isinstance(out, pd.DataFrame):
        raise ValueError("a formula must depend on at least one factor")
    return out.astype(float)
