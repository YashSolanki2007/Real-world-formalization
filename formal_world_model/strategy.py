"""Typed strategy definitions, strict DSL parser, and paired task catalog."""
from dataclasses import dataclass
from enum import Enum
import re
import shlex


class Color(str, Enum):
    RED = "RED"
    GREEN = "GREEN"
    BLUE = "BLUE"


COLORS = tuple(Color)


@dataclass(frozen=True)
class Quantity:
    color: Color
    count: int | None  # None means all objects of this color in the initial layout.


@dataclass(frozen=True)
class Strategy:
    goals: tuple[Quantity, ...]
    avoid: tuple[Color, ...] = ()
    order: tuple[Color, ...] = ()
    restricted: bool = False
    nearest: bool = False
    minimize: bool = True
    collision_free: bool = True

    def __post_init__(self):
        targets = {goal.color for goal in self.goals}
        if not targets or len(targets) != len(self.goals) or targets.intersection(self.avoid):
            raise ValueError("Targets must be unique, nonempty, and disjoint from avoidance")
        if self.order and (set(self.order) != targets or len(self.order) != len(targets)):
            raise ValueError("Temporal order must list each target color once")
        if any(q.count is not None and q.count < 1 for q in self.goals):
            raise ValueError("Quantities must be positive")
        if self.nearest and (len(self.goals) != 1 or self.goals[0].count != 1):
            raise ValueError("NEAREST takes one target with quantity one")

    def dsl(self, reorder=False):
        goals = self.goals[::-1] if reorder else self.goals
        fields = ["TARGET " + " ".join(q.color.value for q in goals)]
        fields.extend("QUANTITY " + q.color.value + " " + (str(q.count) if q.count else "ALL") for q in goals)
        fields.append("PRECONDITION SUFFICIENT_TARGETS")
        if self.order:
            fields.append("ORDER " + " BEFORE ".join(c.value for c in self.order))
        if self.avoid:
            fields.extend("INVARIANT NOT PICK " + c.value for c in self.avoid)
        if self.restricted:
            fields.append("INVARIANT NOT ENTER RESTRICTED")
        if self.collision_free:
            fields.append("INVARIANT NOT COLLIDE")
        if self.nearest:
            fields.append("SELECT NEAREST")
        if self.minimize:
            fields.append("PREFERENCE MINIMIZE_DISTANCE")
        fields.append("POSTCONDITION EXACT_COUNTS")
        return " ; ".join(fields)

    def natural(self):
        goals = ["all " + q.color.value.lower() + " objects" if q.count is None else
                 "exactly " + str(q.count) + " " + q.color.value.lower() + " objects" for q in self.goals]
        sentences = ["Collect " + " and ".join(goals) + " in the container."]
        if self.order:
            sentences.append("Finish collecting each color before picking up the next in this order "
                             + " then ".join(c.value.lower() for c in self.order) + ".")
        if self.avoid:
            sentences.append("Never pick up " + " or ".join(c.value.lower() for c in self.avoid) + " objects.")
        if self.nearest:
            sentences.append("Pick the object nearest the initial agent by traversable path.")
        if self.restricted:
            sentences.append("Never enter a restricted cell.")
        if self.collision_free:
            sentences.append("Never collide.")
        if self.minimize:
            sentences.append("Prefer shorter traversable paths.")
        return " ".join(sentences)


def tokens(source):
    return re.findall(r"[A-Za-z_]+|\d+|[.;]", source)


def parse(source):
    lex = tokens(source)
    if re.sub(r"\s+", "", source) != "".join(lex):
        raise ValueError("Invalid DSL token")
    fields = [shlex.split(field) for field in source.split(";")]
    options = {}
    quantities = {}
    avoided = []
    for field in fields:
        match field:
            case ["TARGET", *values] if values and "targets" not in options:
                options["targets"] = tuple(map(Color, values))
            case ["QUANTITY", color, value] if Color(color) not in quantities:
                quantities[Color(color)] = None if value == "ALL" else int(value)
            case ["PRECONDITION", "SUFFICIENT_TARGETS"] if "pre" not in options:
                options["pre"] = True
            case ["POSTCONDITION", "EXACT_COUNTS"] if "post" not in options:
                options["post"] = True
            case ["ORDER", *values] if "order" not in options and len(values) >= 3 and all(
                    word == "BEFORE" for word in values[1::2]) and len(values) % 2:
                options["order"] = tuple(map(Color, values[::2]))
            case ["INVARIANT", "NOT", "PICK", color] if Color(color) not in avoided:
                avoided.append(Color(color))
            case ["INVARIANT", "NOT", "ENTER", "RESTRICTED"] if "restricted" not in options:
                options["restricted"] = True
            case ["INVARIANT", "NOT", "COLLIDE"] if "collision_free" not in options:
                options["collision_free"] = True
            case ["SELECT", "NEAREST"] if "nearest" not in options:
                options["nearest"] = True
            case ["PREFERENCE", "MINIMIZE_DISTANCE"] if "minimize" not in options:
                options["minimize"] = True
            case _:
                raise ValueError(f"Unknown or duplicate clause: {field}")
    targets = options.pop("targets", ())
    if not options.pop("pre", False) or not options.pop("post", False) or set(targets) != set(quantities):
        raise ValueError("Target, quantity, precondition, and postcondition clauses must agree")
    options.setdefault("collision_free", False)
    options.setdefault("minimize", False)
    return Strategy(tuple(Quantity(c, quantities[c]) for c in targets), tuple(avoided), **options)


def task(color, count=None, *, avoid=None, restricted=False, nearest=False, minimize=True):
    return Strategy((Quantity(color, count),), (avoid,) if avoid else (), restricted=restricted,
                    nearest=nearest, minimize=minimize)


def ordered(first, second):
    return Strategy((Quantity(first, 1), Quantity(second, 1)), order=(first, second), restricted=True)


R, G, B = COLORS
TRAIN = {
    **{f"all_{c.value}": task(c) for c in COLORS},
    **{f"near_{c.value}": task(c, 1, nearest=True) for c in COLORS},
    **{f"one_{c.value}": task(c, 1) for c in COLORS},
    "two_R": task(R, 2), "two_B": task(B, 2), "three_G": task(G, 3),
    "R_avoid_B": task(R, avoid=B), "G_avoid_R": task(G, avoid=R),
    "B_avoid_G": task(B, avoid=G), "R_restricted": task(R, restricted=True),
    "B_restricted": task(B, restricted=True), "G_no_preference": task(G, minimize=False),
    "R_before_B": ordered(R, B), "B_before_G": ordered(B, G), "G_before_R": ordered(G, R),
    "R_restricted_avoid_B": task(R, avoid=B, restricted=True),
}
HOLDOUT = {
    "R_avoid_G": task(R, avoid=G), "three_R": task(R, 3), "B_before_R": ordered(B, R),
    "G_restricted": task(G, restricted=True), "B_restricted_avoid_G": task(B, avoid=G, restricted=True),
}
EDIT_PAIRS = {
    "target_and_avoid": ("R_avoid_B", "G_avoid_R"),
    "quantity": ("one_RED", "three_R"),
    "order": ("R_before_B", "B_before_R"),
    "restricted": ("all_GREEN", "G_restricted"),
    "preference": ("all_GREEN", "G_no_preference"),
    "selection": ("one_BLUE", "near_BLUE"),
    "add_avoidance": ("R_restricted", "R_restricted_avoid_B"),
}
TASKS = {**TRAIN, **HOLDOUT}
