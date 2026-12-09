"""Parse declarative world programs into typed directed graphs."""

from dataclasses import dataclass
import math
import re

SIGNATURES = {
    "ENTITY": ("name", "symbol"),
    "PROPERTY": ("ref", "symbol", "value"),
    "INTERACTION": ("name", "ref", "ref"),
    "AFFECTS": ("ref", "symbol"),
    "RELATION": ("ref", "symbol", "symbol"),
    "CONDITION": ("expression",),
    "COMPOSE": ("interaction", "interaction"),
    "CONSTRAINT": ("symbol", "symbol"),
    "GOAL": ("symbol", "ref"),
}
IDENT = r"[A-Za-z_][A-Za-z0-9_.]*"
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
CONDITION = re.compile(rf"({IDENT})\s*(<=|>=|==|!=|<|>)\s*({IDENT}|{NUMBER})")
EDGE_TYPES = ("source", "target", "owner", "affects", "relation", "left", "right", "goal")
NODE_TYPES = ("entity", "interaction", "property", "variable", "concept", "relation",
              "condition", "compose", "constraint", "goal")


@dataclass(frozen=True)
class Node:
    kind: str
    symbol: str
    number: float | None = None


@dataclass(frozen=True)
class Graph:
    nodes: tuple
    edges: tuple


def parse(text):
    text = text.strip()
    statements = []
    cursor = 0
    pattern = re.compile(r"([A-Z_]+)\s*\(([^()]*)\)\s*")
    while cursor < len(text):
        match = pattern.match(text, cursor)
        if not match:
            raise ValueError(f"Invalid program syntax near {text[cursor:cursor + 40]!r}")
        op, arguments = match.groups()
        args = [argument.strip() for argument in arguments.split(",")]
        if op not in SIGNATURES or len(args) != len(SIGNATURES[op]):
            raise ValueError(f"Unknown statement or wrong arity for {op}")
        for kind, argument in zip(SIGNATURES[op], args):
            if kind == "expression":
                valid = CONDITION.fullmatch(argument)
            elif kind == "value":
                valid = re.fullmatch(rf"(?:{IDENT}|{NUMBER})", argument)
            else:
                valid = re.fullmatch(IDENT, argument)
            if not valid:
                raise ValueError(f"Invalid {kind} in {op}: {argument!r}")
        if op == "COMPOSE":
            args.sort()
        if op == "CONDITION":
            args[0] = re.sub(r"\s+", "", args[0])
        statements.append((op, tuple(args)))
        cursor = match.end()
    if not statements or len(set(statements)) != len(statements):
        raise ValueError("Expected a nonempty program with unique statements")
    return tuple(sorted(statements))


def to_graph(text):
    statements = parse(text.strip())
    nodes, edges, declarations, named_nodes, properties = [], [], {}, {}, set()

    def add(kind, symbol, number=None):
        idx = len(nodes)
        nodes.append(Node(kind, symbol, number))
        return idx

    def atom(kind, symbol):
        key = kind, symbol
        if key not in named_nodes:
            named_nodes[key] = add(*key)
        return named_nodes[key]

    def resolve(name, kind=None):
        if name not in declarations:
            raise ValueError(f"Undeclared reference {name}")
        idx = declarations[name]
        if kind is not None and nodes[idx].kind != kind:
            raise ValueError(f"{name} must be an {kind}")
        return idx

    for op, args in statements:
        if op in {"ENTITY", "INTERACTION"}:
            name = args[0]
            if name in declarations:
                raise ValueError(f"Repeated declaration {name}")
            declarations[name] = add(op.lower(), args[1] if op == "ENTITY" else name)

    for op, args in statements:
        if op == "INTERACTION":
            name, source, target = args
            edges.extend(((resolve(source, "entity"), resolve(name), "source"),
                          (resolve(name), resolve(target, "entity"), "target")))
        elif op == "PROPERTY":
            owner, symbol, value = args
            identity = owner, symbol
            if identity in properties:
                raise ValueError(f"Repeated property {owner}.{symbol}")
            properties.add(identity)
            number = float(value) if re.fullmatch(NUMBER, value) else None
            if number is not None and not math.isfinite(number):
                raise ValueError(f"Invalid numeric value {value}")
            prop = add("property", symbol, number)
            edges.append((resolve(owner), prop, "owner"))
            if number is None:
                edges.append((prop, atom("concept", value), "target"))
        elif op == "AFFECTS":
            actor, variable = args
            edges.append((resolve(actor, "interaction"), atom("variable", variable), "affects"))
        elif op == "RELATION":
            actor, relation, concept = args
            rel = add("relation", relation)
            edges.extend(((resolve(actor), rel, "relation"), (rel, atom("concept", concept), "target")))
        elif op == "CONDITION":
            variable, comparison, operand = CONDITION.fullmatch(args[0]).groups()
            condition = add("condition", comparison)
            if re.fullmatch(NUMBER, operand):
                value = float(operand)
                if not math.isfinite(value):
                    raise ValueError(f"Invalid numeric operand {operand}")
                right = add("property", "threshold", value)
            else:
                right = atom("variable", operand)
            edges.extend(((atom("variable", variable), condition, "left"), (right, condition, "right")))
        elif op == "COMPOSE":
            left, right = args
            if left == right:
                raise ValueError("COMPOSE requires two different interactions")
            joint = add("compose", "joint")
            edges.extend(((resolve(left, "interaction"), joint, "left"),
                          (resolve(right, "interaction"), joint, "right")))
        elif op == "CONSTRAINT":
            constraint = add("constraint", args[0])
            edges.append((constraint, atom("concept", args[1]), "target"))
        elif op == "GOAL":
            edges.append((add("goal", args[0]), resolve(args[1]), "goal"))
    return Graph(tuple(nodes), tuple(edges))
