"""Observable outcome vocabulary and process evaluator for V2."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .strategy import COLORS, parse

DELTAS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
          (-2, 0), (2, 0), (0, -2), (0, 2))
DELTA_ID = {d: i for i, d in enumerate(DELTAS)}
PICK = 36
DELIVER = 42
PLACE = 45
DAMAGE = 48
OUTCOMES = 51
COLLIDE_FLAG, REGION_FLAG, ORDER_FLAG, AVOID_FLAG, DAMAGE_FLAG, FRAGILE_FLAG = (1, 2, 4, 8, 16, 32)
PROCESS = "PROCESS SELECT APPROACH ACQUIRE DELIVER REPEAT"
COLOR_ID = {color: i for i, color in enumerate(COLORS)}
SCOPE = ContextVar("v2_simulator_scope", default="public")


@contextmanager
def simulation_scope(name):
    if SCOPE.get() == "formal":
        raise RuntimeError("The formal evaluator cannot enter a privileged simulator scope")
    token = SCOPE.set(name)
    try:
        yield
    finally:
        SCOPE.reset(token)


class Phase(IntEnum):
    SELECT = 0
    APPROACH = 1
    ACQUIRE = 2
    DELIVER = 3
    COMPLETE = 4


@dataclass(frozen=True)
class Program:
    base: object
    process: bool = True
    no_damage: bool = True
    avoid_fragile: bool = False

    def emit(self):
        parts = [self.base.dsl()]
        if self.process:
            parts.append(PROCESS)
        if self.no_damage:
            parts.append("INVARIANT NOT DAMAGE")
        if self.avoid_fragile:
            parts.append("INVARIANT NOT ACQUIRE FRAGILE")
        return " ; ".join(parts)

    def natural(self):
        text = self.base.natural()
        if self.avoid_fragile:
            text += " Never acquire fragile objects."
        if self.no_damage:
            text += " Never damage objects."
        if self.process:
            text += " Choose an eligible object, approach it, pick it up, deliver it, then repeat."
        return text


def parse_program(text):
    fields = [field.strip() for field in text.split(";")]
    special = (PROCESS, "INVARIANT NOT DAMAGE", "INVARIANT NOT ACQUIRE FRAGILE")
    if any(fields.count(label) > 1 for label in special):
        raise ValueError("Duplicate V2 clauses")
    original = " ; ".join(f for f in fields if f not in special)
    return Program(parse(original), *(label in fields for label in special))


@dataclass(frozen=True)
class Observation:
    size: int
    terrain: tuple
    surface: tuple
    objects: tuple
    agent: int
    carrying: int
    deposited: tuple
    initial_count: tuple
    flags: int
    home: int

    def __post_init__(self):
        n = self.size**2
        if not (len(self.terrain) == len(self.surface) == len(self.objects) == n):
            raise ValueError("Observation grids differ in size")


def requirements(observation, program):
    return {COLOR_ID[q.color]: observation.initial_count[COLOR_ID[q.color]] if q.count is None else q.count
            for q in program.base.goals}


def active_colors(goals, deposited, program):
    active = {c for c, quantity in goals.items() if deposited[c] < quantity}
    if program.base.order:
        ordering = [COLOR_ID[c] for c in program.base.order if COLOR_ID[c] in active]
        return set(ordering[:1])
    return active


def candidates(observation, active, program):
    return tuple(i for i, item in enumerate(observation.objects)
                 if item > 0 and ((item-1) % 3) in active and not (program.avoid_fragile and item > 3))


def contact(size, position, targets):
    if not targets:
        return 0
    r, c = divmod(position, size)
    distance = min(abs(r-p//size)+abs(c-p%size) for p in targets)
    return 3 if distance == 0 else (2 if distance == 1 else (1 if distance == 2 else 0))


def phase(observation, program):
    goals = requirements(observation, program)
    active = active_colors(goals, observation.deposited, program)
    if not active:
        return Phase.COMPLETE
    if observation.carrying:
        return Phase.DELIVER
    eligible = candidates(observation, active, program)
    if not eligible:
        return Phase.SELECT
    return Phase.ACQUIRE if observation.agent in eligible else Phase.APPROACH


def formal_tables(observation, program):
    """Return per-level scores and path-independent outcome signatures for all predicted events."""
    token = SCOPE.set("formal")
    try:
        goals = requirements(observation, program)
        previous = observation.deposited
        active = active_colors(goals, previous, program)
        prohibited = {COLOR_ID[c] for c in program.base.avoid}
        order = tuple(COLOR_ID[c] for c in program.base.order)
        targets = ((observation.home,) if observation.carrying and observation.home >= 0
                   else candidates(observation, active, program))
        before = contact(observation.size, observation.agent, targets)
        row, col = divmod(observation.agent, observation.size)
        scores = np.zeros((4, OUTCOMES), dtype=np.float32)
        groups = np.zeros(OUTCOMES, dtype=np.int64)
        invalid = np.zeros(OUTCOMES, dtype=np.bool_)
        signatures = {}
        for i in range(OUTCOMES):
            pickup = PICK <= i < DELIVER
            delivered = DELIVER <= i < PLACE
            damaged = i >= DAMAGE
            color = ((i-PICK)%3 if pickup else (i-DELIVER if delivered else -1))
            collision = i < PICK and bool(i & 1)
            region = i < PICK and bool(i & 2)
            fragile = PICK+3 <= i < DELIVER
            order_problem = pickup and color in order and any(previous[c] < goals[c] for c in order[:order.index(color)])
            bad = (collision and program.base.collision_free or region and program.base.restricted
                   or pickup and color in prohibited or damaged and program.no_damage
                   or pickup and fragile and program.avoid_fragile
                   or delivered and color in goals and previous[color] >= goals[color])
            gain = 2.7 if delivered and color in active else 0.0
            process = 0.0
            if program.process:
                if i < PICK:
                    dr, dc = DELTAS[i//4]
                    rr, cc = row+dr,col+dc
                    if 0 <= rr < observation.size and 0 <= cc < observation.size:
                        proximity = contact(observation.size, rr*observation.size+cc, targets)
                        process = .38 * max(-1,min(1,proximity-before))
                elif pickup:
                    process = 1.30 if color in active else -.7
                elif delivered and color in active:
                    process = .8
                elif PLACE <= i < DAMAGE:
                    process = -.5
            # Goals, goals with invariants, goals with process, and all clauses.
            constraint = -4.6*bool(bad) -4.6*bool(order_problem)
            scores[:, i] = gain, gain+constraint, gain+process, gain+process+constraint
            invalid[i] = bool(bad or order_problem)
            signature = (bool(bad), bool(order_problem), bool(damaged), color if pickup else -1,
                         color if delivered else -1, PLACE <= i < DAMAGE,
                         int(np.sign(process)) if i < PICK and targets else 0)
            groups[i] = signatures.setdefault(signature, len(signatures))
        return scores, groups, invalid
    finally:
        SCOPE.reset(token)


def verification(observation, program):
    goals = requirements(observation, program)
    done = all(observation.deposited[c] == goal for c, goal in goals.items())
    enabled = (ORDER_FLAG | AVOID_FLAG
               | (COLLIDE_FLAG if program.base.collision_free else 0)
               | (REGION_FLAG if program.base.restricted else 0)
               | (DAMAGE_FLAG if program.no_damage else 0)
               | (FRAGILE_FLAG if program.avoid_fragile else 0))
    violations = (observation.flags & enabled) != 0 or any(observation.deposited[c] > q for c,q in goals.items())
    return bool(done and not violations), bool(done), bool(violations)
