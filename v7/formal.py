"""Typed physical relations and a cached, finite procedural DSL."""
import ast
from dataclasses import dataclass
from functools import lru_cache, reduce
import re

import numpy as np

from v52.physics import ARENA


ENV_TYPES = {
    "relative_position": "vec2", "relative_velocity": "vec2", "center_distance": "scalar",
    "surface_gap": "scalar", "contact_normal": "vec2", "normal_valid": "bool", "near_contact": "bool",
    "improvement_direction": "vec2", "direction_valid": "bool", "approach_alignment": "scalar",
    "lateral_offset": "scalar", "normal_alignment": "scalar", "velocity_alignment": "scalar",
    "back_support": "scalar", "obstacle_gap": "scalar", "neighbor_gap": "scalar", "wall_gap": "scalar",
}
PHASES = ("preserve", "push", "reposition", "establish", "approach")
PROC_FIELDS = ("suitable", "ready", "productive", "recent_contact", *PHASES)
ENV_WIDTH = sum(2 if typ == "vec2" else 1 for typ in ENV_TYPES.values())
LIBRARY = "\n".join(f"ENV {key}: {typ} = {key.upper()}" for key, typ in ENV_TYPES.items()) + "\n" + """
LET suitable = active and direction_valid and approach_alignment >= 0.76 and lateral_offset <= 0.065
LET ready = suitable and near_contact and normal_valid and normal_alignment >= 0.35
LET productive = ready and velocity_alignment > 0.025
PHASE preserve = complete
PHASE push = productive
PHASE reposition = active and near_contact and ((not suitable) or (recent_contact and (not productive)))
PHASE establish = suitable
PHASE approach = active
"""


@dataclass(frozen=True)
class Library:
    relations: tuple
    clauses: tuple


def expression(node, names):
    """Compile a restricted, typed predicate to tuples, with no Python evaluation."""
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id], ("name", node.id)
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return "scalar", ("const", node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        typ, value = expression(node.operand, names)
        if typ == "bool": return "bool", ("not", value)
    if isinstance(node, ast.BoolOp):
        fields = [expression(value, names) for value in node.values]
        if all(typ == "bool" for typ, _ in fields):
            return "bool", ("and" if isinstance(node.op, ast.And) else "or", *(item for _, item in fields))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        cmp = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}.get(type(node.ops[0]))
        left, right = (expression(value, names) for value in (node.left, node.comparators[0]))
        if cmp and left[0] == right[0] == "scalar": return "bool", (cmp, left[1], right[1])
    raise ValueError(f"Invalid V7 predicate {ast.dump(node)}")


@lru_cache(maxsize=16)
def compile_library(source=LIBRARY):
    relations, clauses = [], []
    names = {"active": "bool", "complete": "bool", "recent_contact": "bool"}
    for line in source.splitlines():
        if not line.strip() or line.lstrip().startswith("#"): continue
        clause = re.fullmatch(r"ENV (\w+): (vec2|scalar|bool) = ([A-Z_]+)", line.strip())
        if clause:
            alias, typ, op = clause.groups()
            if alias in names or ENV_TYPES.get(op.lower()) != typ: raise ValueError(f"Invalid ENV declaration {line}")
            names[alias] = typ
            relations.append((alias, op.lower()))
            continue
        clause = re.fullmatch(r"(LET|PHASE) (\w+) = (.+)", line.strip())
        if not clause: raise ValueError(f"Invalid physical declaration {line}")
        kind, name, body = clause.groups()
        typ, expr = expression(ast.parse(body, mode="eval").body, names)
        if typ != "bool" or name in names: raise ValueError(f"Invalid predicate {name}")
        clauses.append((kind, name, expr))
        names[name] = typ
    if tuple(alias for alias, _ in relations) != tuple(ENV_TYPES): raise ValueError("Physical interface fields changed")
    if tuple(name for kind, name, _ in clauses if kind == "PHASE") != PHASES: raise ValueError("Missing or reordered phases")
    if set(PROC_FIELDS) - names.keys(): raise ValueError("Missing procedural output")
    return Library(tuple(relations), tuple(clauses))


def resolve(expr, fields):
    op, *args = expr
    if op == "name": return fields[args[0]]
    if op == "const": return args[0]
    values = [resolve(child, fields) for child in args]
    if op == "and": return reduce(np.logical_and, values)
    if op == "or": return reduce(np.logical_or, values)
    return {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
            "not": np.logical_not}[op](*values)


def length(vector):
    return np.sqrt(np.square(vector).sum(axis=-1))


def normalize(vector):
    norm = length(vector)
    valid = norm > 1e-7
    return vector / np.where(valid, norm, 1)[..., None], valid


def dot(a, b):
    return (a*b).sum(axis=-1)


def lobes(state, geometry):
    axis = np.stack((np.cos(state[..., 4]), np.sin(state[..., 4])), axis=-1)
    offset = axis * geometry[..., 1, None]
    center = state[..., :2]
    return np.stack((center-offset, center, center+offset), axis=-2), axis


def geometry_fields(states, geometry):
    """The same three constituent circles as the native compound contact model."""
    lp, axis = lobes(states, geometry)
    movable = lp[..., 1:4, :, :]
    robot = states[..., :1, :2]
    lobe_delta = movable - robot[..., None, :]
    closest = length(lobe_delta).argmin(-1)
    offset = np.take_along_axis(lobe_delta, closest[..., None, None], axis=-2)[..., 0, :]
    normal, normal_valid = normalize(offset)
    radii = geometry[..., 1:4, 0]
    gap = length(offset) - (radii + geometry[..., :1, 0])
    observer_delta = states[..., :1, :2] - states[..., 1:4, :2]
    observer_speed = states[..., :1, 2:4] - states[..., 1:4, 2:4]
    return gap, normal, normal_valid, observer_delta, observer_speed, lp, axis


def physical_inputs(history, geometry, records, jacobian, phase_age, procedural, library):
    """Evaluate only observation-derived fields. Return separate environment and procedure tensors."""
    states = history[:, -1]
    gap, normal, normal_valid, rel, velocity, centers, axis = geometry_fields(states, geometry)
    radius = geometry[:, 1:4, 0]
    movable = centers[:, 1:4]
    obstacle_gap = length(movable - centers[:, 4:5, :1]).min(-1) - radius - geometry[:, 4:5, 0]
    pair = movable[:, :, None, :, None] - movable[:, None, :, None, :]
    pair_gap = length(pair).min(axis=(-1, -2)) - radius[:, :, None] - radius[:, None, :]
    pair_gap[:, np.arange(3), np.arange(3)] = np.inf
    wall_gap = (ARENA - np.abs(movable)).min(axis=(-1, -2)) - radius
    normal_valid &= np.isfinite(gap)
    direction, direction_valid = normalize(-jacobian[:, :, 1:4, :2])
    eligible = records[:, :, 5].astype(bool) & np.isin(records[:, :, 8], (0., .5))
    active = eligible & (records[:, :, 3] > 0) & ~records[:, :, 9].astype(bool)
    active = active[:, :, None] & direction_valid
    complete = (eligible & ((records[:, :, 3] <= 0) | records[:, :, 9].astype(bool)))[:, :, None] & direction_valid
    unit_rel, rel_valid = normalize(rel)
    direction_valid &= rel_valid[:, None]
    approach = -dot(unit_rel[:, None], direction)
    lateral = np.abs(rel[:, None, :, 0]*direction[..., 1] - rel[:, None, :, 1]*direction[..., 0])
    # Directional support of the union in an arbitrary direction is exact.
    support = radius[:, None] + geometry[:, None, 1:4, 1]*np.abs(dot(axis[:, None, 1:4], direction))
    raw = {"relative_position": rel[:, None]*3, "relative_velocity": velocity[:, None],
           "center_distance": length(rel[:, None]), "surface_gap": gap[:, None],
           "contact_normal": normal[:, None], "normal_valid": normal_valid[:, None], "near_contact": (gap <= .012)[:, None],
           "improvement_direction": direction, "direction_valid": direction_valid,
           "approach_alignment": np.where(direction_valid, approach, 0), "lateral_offset": lateral,
           "normal_alignment": np.where(normal_valid[:, None] & direction_valid, dot(normal[:, None], direction), 0),
           "velocity_alignment": dot(states[:, None, 1:4, 2:4], direction), "back_support": support,
           "obstacle_gap": obstacle_gap[:, None], "neighbor_gap": pair_gap.min(-1)[:, None], "wall_gap": wall_gap[:, None]}
    values = {alias: raw[op] for alias, op in library.relations}
    axis_shape = direction.shape[:-1]
    arrays = [np.broadcast_to(values[key], (*axis_shape, 2)) if typ == "vec2" else
              np.broadcast_to(values[key], axis_shape)[..., None] for key, typ in ENV_TYPES.items()]
    env = np.asarray(np.concatenate(arrays, axis=-1), dtype=np.float32)
    if not procedural: return env, None

    prior_gap = geometry_fields(history[:, -2], geometry)[0]
    temporal = (np.asarray(phase_age) > 0)[..., None, None]
    recent = temporal & (prior_gap <= .012)[:, None] & values["near_contact"]
    values.update({"active": active, "complete": complete, "recent_contact": np.broadcast_to(recent, axis_shape)})
    remaining = np.ones_like(active)
    for kind, name, expr in library.clauses:
        flag = resolve(expr, values)
        if kind == "PHASE":
            flag = remaining & flag
            remaining &= ~flag
        values[name] = flag
    proc = np.stack([values[name] for name in PROC_FIELDS], axis=-1).astype(np.float32)
    return env, proc
