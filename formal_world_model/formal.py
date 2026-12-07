"""Strategy interpreter, verifier, randomized BFS expert, and reference PMF."""
from dataclasses import dataclass, replace

import numpy as np

from .environment import (Action, COLLISION, DEPOSITED, ENTERED, ORDER, RESTRICTED,
                          WRONG_PICK, WRONG_SELECTION, counts, transition)
from .strategy import COLORS

COLOR_ID = {color: i for i, color in enumerate(COLORS)}
SMOOTHING = 0.01


@dataclass
class Interpreter:
    layout: object
    strategy: object

    def __post_init__(self):
        strategy, layout = self.strategy, self.layout
        requested = {COLOR_ID[goal.color]: goal.count for goal in strategy.goals}
        self.targets = tuple((color, layout.colors.count(color) if count is None else count)
                             for color, count in sorted(requested.items()))
        self.target_ids = frozenset(color for color, _ in self.targets)
        self.order = tuple(COLOR_ID[color] for color in strategy.order)
        self.avoid = frozenset(COLOR_ID[color] for color in strategy.avoid)
        self.restricted = strategy.restricted
        self.hard_mask = (ORDER | WRONG_PICK | WRONG_SELECTION
                          | (COLLISION if strategy.collision_free else 0)
                          | (ENTERED if strategy.restricted else 0))
        self.home_distance = layout.distance(layout.home, self.restricted)
        self.nearest = None
        if strategy.nearest:
            color = self.targets[0][0]
            candidates = [(layout.distance(pos, self.restricted)[layout.init.agent], i)
                          for i, (actual, pos) in enumerate(zip(layout.colors, layout.init.items)) if actual == color]
            minimum = min((distance for distance, _ in candidates), default=10_000)
            self.nearest = frozenset(i for distance, i in candidates if distance == minimum and distance < 10_000)

    def step(self, state, action, deposited=None):
        return self.verify_transition(state, transition(self.layout, state, action), action, deposited)

    def verify_transition(self, state, next_state, action, deposited=None):
        if action != Action.PICK or next_state.carrying == state.carrying:
            return next_state
        item = next_state.carrying
        color = self.layout.colors[item]
        flags = next_state.flags
        if color in self.avoid:
            flags |= WRONG_PICK
        if self.nearest is not None and color in self.target_ids and item not in self.nearest:
            flags |= WRONG_SELECTION
        if color in self.order:
            before = self.order[:self.order.index(color)]
            if before:
                deposited = counts(self.layout, state) if deposited is None else deposited
                if any(deposited[c] < q for c, q in self.targets if c in before):
                    flags |= ORDER
        return replace(next_state, flags=flags)

    def result(self, state):
        deposited = counts(self.layout, state)
        complete = all(deposited[color] == goal for color, goal in self.targets)
        compliant = not bool(state.flags & self.hard_mask) and all(
            deposited[color] <= goal for color, goal in self.targets)
        return complete, compliant, complete and compliant

    def active(self, deposited):
        ordered = [color for color in self.order if any(c == color and deposited[c] < q for c, q in self.targets)]
        return set(ordered[:1]) if self.order else {c for c, q in self.targets if deposited[c] < q}

    def eligible(self, state, active):
        return [(i, pos) for i, (c, pos) in enumerate(zip(self.layout.colors, state.items))
                if c in active and pos >= 0 and (self.nearest is None or i in self.nearest)]

    def feasible(self, state, deposited):
        if self.restricted and self.layout.terrain[state.agent] == RESTRICTED:
            return False
        if self.home_distance[state.agent] == 10_000:
            return False
        for color, target in self.targets:
            if deposited[color] > target:
                return False
            reachable = deposited[color] + int(
                state.carrying >= 0 and self.layout.colors[state.carrying] == color
                and (self.nearest is None or state.carrying in self.nearest))
            reachable += sum(self.home_distance[pos] < 10_000 for _, pos in self.eligible(state, {color}))
            if reachable < target:
                return False
        return True

    def distance(self, state, deposited):
        active = self.active(deposited)
        if not active:
            return 0
        if state.carrying >= 0:
            color = self.layout.colors[state.carrying]
            if color in active and (self.nearest is None or state.carrying in self.nearest):
                return self.home_distance[state.agent] + 1
            return 10_000
        return min((self.layout.distance(pos, self.restricted)[state.agent] + 2 + self.home_distance[pos]
                    for _, pos in self.eligible(state, active)), default=10_000)

    def abstract(self, state, deposited):
        unit = [min(deposited[color], goal) for color, goal in self.targets]
        active = self.active(deposited)
        carried = state.carrying >= 0
        target_carry = carried and self.layout.colors[state.carrying] in active
        prohibited_collected = sum(deposited[color] for color in self.avoid)
        return (tuple(unit), prohibited_collected, bool(state.flags & COLLISION), bool(state.flags & ENTERED),
                bool(state.flags & ORDER), bool(state.flags & WRONG_PICK), bool(state.flags & WRONG_SELECTION),
                bool(target_carry), tuple(sorted(active)), not active)

    def reference(self, state, temperature=1.0):
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        deposited = counts(self.layout, state)
        before = min(self.distance(state, deposited), 80)
        active = self.active(deposited)
        scores, groups, invalid, table = [], [], [], {}
        for action in Action:
            new = self.step(state, action, deposited)
            following = counts(self.layout, new) if action == Action.DROP else deposited
            flags = new.flags & ~state.flags & self.hard_mask
            overshoot = any(following[c] > q and following[c] > deposited[c] for c, q in self.targets)
            ineffective = action in (Action.PICK, Action.DROP) and state.carrying == new.carrying
            violation = bool(flags & ~ORDER) or overshoot
            ordering = bool(flags & ORDER)
            deadend = not self.feasible(new, following)
            progress = 2.4 * sum(following[c] > deposited[c] for c in active)
            if new.carrying >= 0 and state.carrying != new.carrying:
                progress += 1.5 if self.layout.colors[new.carrying] in active else -1.6
            distance_change = max(-2, min(2, before - min(self.distance(new, following), 80)))
            potential = (0.68 if self.strategy.minimize else 0.18) * distance_change
            score = progress + potential - 5.0 * violation - 5.0 * ordering - 3.0 * deadend - 2.0 * ineffective
            if action == Action.STAY:
                score -= 0.22 if self.strategy.minimize else 0.04
            scores.append(score)
            invalid.append(violation or ordering or ineffective or deadend)
            key = self.abstract(new, following)
            groups.append(table.setdefault(key, len(table)))
        logits = np.array(scores, dtype=np.float32) / temperature
        probability = np.exp(logits - logits.max())
        probability = (1 - SMOOTHING) * probability / probability.sum() + SMOOTHING / len(Action)
        return probability, np.asarray(groups, dtype=np.uint8), np.asarray(invalid), logits


def expert(interpreter, rng, deterministic=False):
    """Plan eligible deliveries over the connected BFS component, varying targets and paths."""
    layout = interpreter.layout
    state = layout.init
    if not interpreter.feasible(state, (0, 0, 0)):
        return None
    states, actions = [state], []
    for _ in range(len(layout.colors)):
        deposited = counts(layout, state)
        if interpreter.result(state)[2]:
            return states, actions
        eligible = interpreter.eligible(state, interpreter.active(deposited))
        reachable = [(layout.distance(pos, interpreter.restricted)[state.agent] + interpreter.home_distance[pos],
                      item, pos) for item, pos in eligible if interpreter.home_distance[pos] < 10_000]
        if not reachable:
            return None
        best = min(t[0] for t in reachable)
        if interpreter.nearest is not None or deterministic:
            radius = 0
        else:
            radius = 2 if interpreter.strategy.minimize else 10_000
        candidates = [pos for cost, _, pos in reachable if cost <= best + radius]
        target = candidates[0] if deterministic else candidates[int(rng.integers(len(candidates)))]
        for goal, terminal in ((target, Action.PICK), (layout.home, Action.DROP)):
            distance = layout.distance(goal, interpreter.restricted)
            detour = (not deterministic and rng.random() < (0.09 if interpreter.strategy.minimize else 0.65))
            while state.agent != goal:
                here = distance[state.agent]
                moves = [a for a, pos in enumerate(layout.neighbors[state.agent]) if pos >= 0
                         and distance[pos] == here - 1]
                if detour:
                    alternative = [a for a, pos in enumerate(layout.neighbors[state.agent]) if pos >= 0
                                   and here <= distance[pos] <= here + 1]
                    if alternative:
                        moves = alternative
                    detour = False
                action = moves[0] if deterministic else moves[int(rng.integers(len(moves)))]
                state = interpreter.step(state, action)
                actions.append(action)
                states.append(state)
            state = interpreter.step(state, terminal)
            actions.append(int(terminal))
            states.append(state)
    return (states, actions) if interpreter.result(state)[2] else None
