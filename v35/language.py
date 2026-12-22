"""Safe finite expression interpreter. LMs never supply executable code."""

import ast
import json
import operator
from functools import lru_cache

import numpy as np

from v34.discover import BASE

OPS = {
    "abs": (1, np.abs),
    "sign": (1, np.sign),
    "max": (2, np.maximum),
    "min": (2, np.minimum),
    "clip": (3, np.clip),
    "gt": (2, lambda a, b: np.greater(a, b) * 1.0),
    "lt": (2, lambda a, b: np.less(a, b) * 1.0),
    "where": (3, np.where),
}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


@lru_cache(8192)
def compile_term(expr):
    if not isinstance(expr, str) or len(expr) > 140:
        raise ValueError("length")
    root = ast.parse(expr.strip(), mode="eval").body
    if sum(1 for _ in ast.walk(root)) > 60:
        raise ValueError("complexity")
    names = set()

    def parse(node, depth):
        if depth > 8:
            raise ValueError("depth")
        if isinstance(node, ast.Name) and node.id in (*BASE, "s", "k"):
            names.add(node.id)
            return lambda d: d[node.id]
        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float)
            and node.value in (0, 1)
        ):
            return lambda d: float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            a, b = parse(node.left, depth + 1), parse(node.right, depth + 1)
            return lambda d: BINARY[type(node.op)](a(d), b(d))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            a = parse(node.operand, depth + 1)
            return lambda d: -a(d)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in OPS
        ):
            n, op = OPS[node.func.id]
            if len(node.args) != n or node.keywords:
                raise ValueError("arguments")
            args = [parse(a, depth + 1) for a in node.args]
            return lambda d: op(*(a(d) for a in args))
        raise ValueError("invalid expression")

    fn = parse(root, 0)
    if not names.intersection(BASE):
        raise ValueError("missing input")
    return lambda d: np.clip(fn(d), -2.0, 2.0), frozenset(names)


def proposals(text):
    try:
        items = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(items, list) or not 1 <= len(items) <= 3:
        return []
    out = []
    for s in items:
        try:
            compile_term(s)
            if s not in out:
                out.append(s)
        except (TypeError, SyntaxError, ValueError, RecursionError):
            continue
    return out


def sequence(expr, d, k):
    fn, names = compile_term(expr)
    if "s" not in names:
        return np.asarray(fn(dict(d, k=k)))
    state = 0.0
    out = []
    for row in zip(*(d[v] for v in BASE)):
        state = fn(dict(zip(BASE, row), s=state, k=k))
        out.append(float(state))
    return np.array(out)
