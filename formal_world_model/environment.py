"""Deterministic gridworld. Objects are tracked individually by the simulator."""
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

EMPTY, WALL, RESTRICTED, CONTAINER = range(4)
CARRIED, DEPOSITED = -1, -2
COLLISION, ENTERED, ORDER, WRONG_PICK, WRONG_SELECTION = (1, 2, 4, 8, 16)
MAX_GRID = 10
MAX_COUNT = 6


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    PICK = 4
    DROP = 5
    STAY = 6


@dataclass(frozen=True, slots=True)
class State:
    agent: int
    items: tuple[int, ...]
    carrying: int = -1
    flags: int = 0


@dataclass
class Layout:
    size: int
    terrain: tuple[int, ...]
    colors: tuple[int, ...]
    init: State
    home: int
    neighbors: tuple[tuple[int, ...], ...] = field(init=False, repr=False)
    distances: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        n = self.size
        self.neighbors = tuple(tuple(
            rr * n + cc if 0 <= rr < n and 0 <= cc < n and self.terrain[rr * n + cc] != WALL else -1
            for rr, cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
        ) for r in range(n) for c in range(n))

    def distance(self, target, restricted):
        key = (target, restricted)
        if key not in self.distances:
            distances = [10_000] * len(self.terrain)
            if self.terrain[target] != WALL and not (restricted and self.terrain[target] == RESTRICTED):
                distances[target] = 0
                queue = deque([target])
                while queue:
                    source = queue.popleft()
                    for destination in self.neighbors[source]:
                        if destination < 0 or distances[destination] != 10_000:
                            continue
                        if restricted and self.terrain[destination] == RESTRICTED:
                            continue
                        distances[destination] = distances[source] + 1
                        queue.append(destination)
            self.distances[key] = distances
        return self.distances[key]


def transition(layout, state, action):
    pos, items, carrying, flags = state.agent, state.items, state.carrying, state.flags
    if action < Action.PICK:
        destination = layout.neighbors[pos][action]
        if destination < 0:
            flags |= COLLISION
        else:
            pos = destination
            if layout.terrain[pos] == RESTRICTED:
                flags |= ENTERED
    elif action == Action.PICK and carrying == -1 and pos in items:
        carrying = items.index(pos)
        items = items[:carrying] + (CARRIED,) + items[carrying+1:]
    elif action == Action.DROP and carrying != -1 and pos not in items:
        destination = DEPOSITED if pos == layout.home else pos
        items = items[:carrying] + (destination,) + items[carrying+1:]
        carrying = -1
    return State(pos, items, carrying, flags)



def transition_many(layouts, states, actions):
    """Apply a batch of primitive actions across heterogeneous layouts."""
    if not (len(layouts) == len(states) == len(actions)):
        raise ValueError("Layout, state, and action batch sizes differ")
    if not states:
        return []
    rows = np.arange(len(states))
    a = np.asarray(actions, dtype=np.intp)
    if (a < 0).any() or (a > Action.STAY).any():
        raise ValueError("Unknown primitive action")
    positions = np.asarray([state.agent for state in states], dtype=np.intp)
    neighbors = np.asarray([layout.neighbors[pos] for layout, pos in zip(layouts, positions)], dtype=np.intp)
    terrain_destination = neighbors[rows, np.minimum(a, 3)]
    move = a < Action.PICK
    blocked = move & (terrain_destination < 0)
    positions = np.where(move & ~blocked, terrain_destination, positions)
    new_terrain = np.asarray([layout.terrain[pos] for layout, pos in zip(layouts, positions)])
    flags = np.asarray([state.flags for state in states], dtype=np.intp)
    flags |= np.where(blocked, COLLISION, 0)
    flags |= np.where(move & ~blocked & (new_terrain == RESTRICTED), ENTERED, 0)

    widths = [len(state.items) for state in states]
    items = np.full((len(states), max(widths)), -3, dtype=np.intp)
    for row, state in enumerate(states):
        items[row, :widths[row]] = state.items
    holding = np.asarray([state.carrying for state in states], dtype=np.intp)
    if items.shape[1]:
        occupied = items == positions[:, None]
        pick = (a == Action.PICK) & (holding < 0) & occupied.any(axis=1)
        drop = (a == Action.DROP) & (holding >= 0) & ~occupied.any(axis=1)
        picked = occupied.argmax(axis=1)
        items[rows[pick], picked[pick]] = CARRIED
        home = np.asarray([layout.home for layout in layouts], dtype=np.intp)
        items[rows[drop], holding[drop]] = np.where(positions[drop] == home[drop], DEPOSITED, positions[drop])
        holding[pick] = picked[pick]
        holding[drop] = -1
    return [State(int(pos), tuple(items[row, :width].tolist()), int(carry), int(flag))
            for row, (pos, width, carry, flag) in enumerate(zip(positions, widths, holding, flags))]

def counts(layout, state):
    result = [0, 0, 0]
    for color, position in zip(layout.colors, state.items):
        if position == DEPOSITED:
            result[color] += 1
    return tuple(result)


def layout_from_seed(seed, size=8, long=False):
    rng = np.random.default_rng(seed)
    n = size * size
    order = rng.permutation(n).tolist()
    home, agent = order[:2]
    number = rng.integers(2, 5 if size == 8 else 6, size=3)
    colors = tuple(c for c, count in enumerate(number) for _ in range(count))
    cursor = 2 + len(colors)
    objects = tuple(order[2:cursor])
    terrain = [EMPTY] * n
    terrain[home] = CONTAINER
    wall_count = int(rng.integers(size - 3, size + (8 if long else 2)))
    for pos in order[cursor:cursor + wall_count]:
        terrain[pos] = WALL
    for pos in order[cursor + wall_count:cursor + wall_count + size]:
        terrain[pos] = RESTRICTED
    return Layout(size, tuple(terrain), colors, State(agent, objects), home)


def global_position(position, size):
    return position // size * MAX_GRID + position % size


def static_observation(layout):
    grid = np.full((MAX_GRID, MAX_GRID), WALL, dtype=np.uint8)
    grid[:layout.size, :layout.size] = np.asarray(layout.terrain, dtype=np.uint8).reshape(layout.size, layout.size)
    return grid.ravel()


def dynamic_observation(layout, state):
    grid = np.zeros(MAX_GRID**2, dtype=np.uint8)
    for color, position in zip(layout.colors, state.items):
        if position >= 0:
            grid[global_position(position, layout.size)] = color + 1
    carried_color = layout.colors[state.carrying] + 1 if state.carrying >= 0 else 0
    scalars = np.asarray((global_position(state.agent, layout.size), carried_color, *counts(layout, state)),
                         dtype=np.uint8)
    return grid, scalars


def fingerprint(layout):
    return (layout.size, layout.terrain, layout.init.agent, tuple(sorted(zip(layout.colors, layout.init.items))))
