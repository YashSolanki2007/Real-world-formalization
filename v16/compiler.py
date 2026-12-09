"""Compile declarative programs into a numerical neural-module wiring interface."""

from dataclasses import dataclass
import math
import re

KINDS = ("friction", "drag", "spring", "external", "incline")
ALIASES = {"dry_friction": "friction", "linear_drag": "drag", **{name: name for name in KINDS}}
PROPERTY_NAMES = {
    "friction": ("coefficient", "strength"), "drag": ("coefficient", "strength"),
    "spring": ("stiffness", "strength"), "external": ("strength", "magnitude"),
    "incline": ("strength", "sine"),
}
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9.]*")
STATEMENT = re.compile(r"([A-Z_]+)\s*\(([^()]*)\)\s*")
ARITY = {"ENTITY": (2,), "PROPERTY": (3,), "INTERACTION": (3, 4), "AFFECTS": (2,),
         "RELATION": (3,), "CONDITION": (3,), "CONSTRAINT": (3,), "COMPOSE": (2,)}


@dataclass(frozen=True, order=True)
class Interaction:
    kind: str
    receiver: int
    peer: int
    parameter: float
    direction: int = 1
    anchor: float = 0.0


@dataclass(frozen=True)
class Circuit:
    masses: tuple
    edges: tuple
    links: tuple = ()


def parse(text):
    text = text.strip()
    cursor, statements = 0, set()
    while cursor < len(text):
        match = STATEMENT.match(text, cursor)
        if not match:
            raise ValueError(f"Invalid statement near {text[cursor:cursor+48]!r}")
        op, content = match.groups()
        args = tuple(token.strip() for token in content.split(","))
        if op not in ARITY or len(args) not in ARITY[op]:
            raise ValueError(f"Invalid {op} arity")
        for index, value in enumerate(args):
            if op == "PROPERTY" and index == 2:
                if not NAME.fullmatch(value):
                    try:
                        number = float(value)
                    except ValueError as exc:
                        raise ValueError(f"Invalid property value {value}") from exc
                    if not math.isfinite(number):
                        raise ValueError(f"Invalid property value {value}")
            elif not NAME.fullmatch(value):
                raise ValueError(f"Invalid identifier {value}")
        if op == "COMPOSE":
            args = tuple(sorted(args))
        statements.add((op, args))
        cursor = match.end()
    if not statements:
        raise ValueError("Empty program")
    return sorted(statements)


def compile_program(text, binding):
    """Resolve names using the caller's visual slots. Return a canonical circuit."""
    entities, incoming, properties, effects, relations, conditions, constraints, links = (
        {}, {}, {}, {}, {}, {}, {}, []
    )

    def remember(mapping, key, value):
        if key in mapping and mapping[key] != value:
            raise ValueError(f"Conflicting declaration for {key!r}")
        mapping[key] = value

    for op, args in parse(text):
        if op == "ENTITY":
            remember(entities, args[0], args[1])
        elif op == "INTERACTION":
            name = args[0]
            kind, src, dst = args if len(args) == 3 else args[1:]
            if kind not in ALIASES:
                raise ValueError(f"Unknown interaction type {kind}")
            remember(incoming, name, (ALIASES[kind], src, dst))
        elif op == "PROPERTY":
            name, field, value = args
            remember(properties, (name, field), value)
        elif op == "AFFECTS":
            remember(effects, args[0], args[1].split(".")[0])
        elif op == "RELATION":
            remember(relations, args[:2], args[2])
        elif op == "CONDITION":
            name, operator, target = args
            if operator not in {"requires", "unless"}:
                raise ValueError(f"Unknown condition operator {operator}")
            remember(conditions, name, (operator, target))
        elif op == "CONSTRAINT":
            name, key, limit = args
            if (key, limit) not in {("participants", "distinct"), ("target", "grounded")}:
                raise ValueError(f"Unknown constraint {key}, {limit}")
            remember(constraints, (name, key), limit)
        else:
            links.append(args)

    if sorted(binding.values()) != list(range(len(binding))):
        raise ValueError("Visual bindings must be contiguous and unique")
    for entity in binding:
        if entities.get(entity) not in {"block", "rigid_body"}:
            raise ValueError(f"Visual slot {entity} does not identify a rigid body")
    if any(kind in {"block", "rigid_body"} and name not in binding for name, kind in entities.items()):
        raise ValueError("Missing visual binding for a rigid body")
    if set(entities) & set(incoming):
        raise ValueError("Names must be unique across entities and interactions")
    if any(owner not in entities and owner not in incoming for owner, _ in properties):
        raise ValueError("Property refers to an undeclared owner")
    if (set(effects) | {owner for owner, _ in relations} |
            {owner for owner, _ in constraints} | set(conditions)) - set(incoming):
        raise ValueError("Interaction annotation refers to an undeclared interaction")
    masses = [0.0] * len(binding)
    for name, slot in binding.items():
        mass = float(properties[(name, "mass")])
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("Expected positive mass")
        masses[slot] = mass
    named_edges = {}
    for name, (kind, src, dst) in incoming.items():
        if src not in entities or dst not in entities or src == dst:
            raise ValueError(f"Invalid participants for {name}")
        if name in conditions:
            operator, reference = conditions[name]
            # Presence refers to declared interactions independently of their own condition.
            if (operator == "requires") != (reference in incoming):
                continue
        affected = effects.get(name, src)
        if affected not in binding or affected not in (src, dst):
            raise ValueError(f"Invalid affected object for {name}")
        peer = dst if affected == src else src
        vals = [float(properties[name, key]) for key in PROPERTY_NAMES[kind] if (name, key) in properties]
        if len(vals) != 1 or not math.isfinite(vals[0]) or vals[0] < 0:
            raise ValueError(f"Expected one nonnegative interaction strength for {name}")
        direction = relations.get((name, "direction"), "positive_x")
        if direction not in {"positive_x", "negative_x", "opposite_velocity", "towards_origin"}:
            raise ValueError(f"Unknown direction {direction}")
        anchor = float(properties.get((peer, "position"), 0.0))
        if not math.isfinite(anchor):
            raise ValueError("Expected finite anchor position")
        first = Interaction(kind, binding[affected], binding.get(peer, -1), vals[0],
                            -1 if direction == "negative_x" else 1, anchor)
        named_edges[name] = [first]
        if kind in {"spring", "drag"} and peer in binding and name not in effects:
            named_edges[name].append(Interaction(kind, binding[peer], binding[affected], vals[0],
                                                first.direction, anchor))
    if any(left not in incoming or right not in incoming or left == right for left, right in links):
        raise ValueError("COMPOSE requires distinct declared interactions")
    return wire(masses, named_edges, links)


def wire(masses, named_edges, links):
    edge_pairs = sorted((edge, name) for name, edges in named_edges.items() for edge in edges)
    numbering = {}
    for position, (_, name) in enumerate(edge_pairs):
        numbering.setdefault(name, []).append(position)
    coupled = set()
    for left, right in links:
        for src in numbering.get(left, ()):
            for dst in numbering.get(right, ()):
                coupled.update(((src, dst), (dst, src)))
    return Circuit(tuple(masses), tuple(edge for edge, _ in edge_pairs), tuple(sorted(coupled)))


def formalize(masses, physical_edges, names=None, decorate=False):
    """Serialize simulator interaction records. A two-body spring or drag has two effects."""
    names = tuple(names or (f"body{i}" for i in range(len(masses))))
    lines = [f"ENTITY({name}, rigid_body)" for name in names]
    lines += ["ENTITY(surface, plane)", "ENTITY(world, environment)"]
    lines += [f"PROPERTY({name}, mass, {value:.17g})" for name, value in zip(names, masses)]
    for idx, edge in enumerate(physical_edges):
        identifier = f"edge{idx}"
        src = names[edge.receiver]
        if edge.peer >= 0:
            dst = names[edge.peer]
        elif edge.kind == "spring":
            dst = f"anchor{idx}"
            lines.extend((f"ENTITY({dst}, anchor)", f"PROPERTY({dst}, position, {edge.anchor:.17g})"))
        else:
            dst = "surface" if edge.kind == "friction" else "world"
        lines.extend((f"INTERACTION({identifier}, {edge.kind}, {src}, {dst})",
                      f"PROPERTY({identifier}, {PROPERTY_NAMES[edge.kind][0]}, {edge.parameter:.17g})"))
        if edge.direction == -1:
            lines.append(f"RELATION({identifier}, direction, negative_x)")
    if decorate:
        lines += ["ENTITY(label, decoration)", f"PROPERTY({names[0]}, appearance, striped)"]
        lines = list(reversed(lines)) + lines[:2]
    return "\n".join(lines), {name: idx for idx, name in enumerate(names)}


def numeric_route(masses, physical_edges, compose=()):
    """Build the same wiring from numerical incidence and interaction records."""
    named_edges = {}
    for index, edge in enumerate(physical_edges):
        effects = [edge]
        if edge.peer >= 0 and edge.kind in {"drag", "spring"}:
            effects.append(Interaction(edge.kind, edge.peer, edge.receiver, edge.parameter,
                                       edge.direction, edge.anchor))
        named_edges[f"edge{index}"] = effects
    links = tuple((f"edge{left}", f"edge{right}") for left, right in compose)
    if any(left not in named_edges or right not in named_edges or left == right for left, right in links):
        raise ValueError("Numeric composition links must refer to distinct source interactions")
    return wire(masses, named_edges, links)
