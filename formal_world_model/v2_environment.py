"""Stochastic extension of the existing 8x8 collection gridworld."""
from dataclasses import dataclass

import numpy as np

from .environment import Action, RESTRICTED, layout_from_seed
from .v2_protocol import (AVOID_FLAG, COLLIDE_FLAG, COLOR_ID, DAMAGE, DAMAGE_FLAG, DELIVER,
                          DELTA_ID, FRAGILE_FLAG, ORDER_FLAG, PICK, PLACE, REGION_FLAG, SCOPE,
                          Observation, active_colors, requirements)

PROFILES = np.array(((.85,.08,.05,.02),(.06,.85,.05,.04),(.06,.05,.85,.04),(.07,.04,.04,.85)), np.float64)
RIGHT = (Action.RIGHT, Action.LEFT, Action.UP, Action.DOWN)
LEFT = (Action.LEFT, Action.RIGHT, Action.DOWN, Action.UP)
CARRIED, DELIVERED = -1, -2
ALLOWED = frozenset(("data","execute","oracle","test"))


def guard():
    if SCOPE.get() not in ALLOWED:
        raise RuntimeError(f"Unauthorized privileged simulator access in {SCOPE.get()} scope")


@dataclass(frozen=True)
class PhysicalState:
    agent: int
    positions: tuple
    carrying: int = -1
    flags: int = 0


class UncertainWorld:
    def __init__(self, layout, seed, noise, *, held_out=False, radius=None, independent_movement=False):
        guard()
        if not 0 <= noise <= 1:
            raise ValueError("Transition noise must be in [0,1]")
        self._layout = layout
        rng = np.random.default_rng(seed)
        self._noise = noise
        self._radius = radius
        self._surface = tuple(rng.integers(0, 4, size=layout.size**2).tolist())
        profile = int(rng.integers(4))
        local = PROFILES[rng.permutation(4)]
        learned = PROFILES[profile]
        if held_out:
            learned = .56*learned + .44*PROFILES[(profile+1)%4]
            local = .75*local + .25*local[::-1]
        self._movement = .78*learned[None,:]+.22*local
        if independent_movement:
            self._movement = np.broadcast_to(PROFILES.mean(axis=0),(4,4))
        self._difficulty = rng.uniform(.60,2.0 if not held_out else 2.7,size=len(layout.colors))
        self._fragile = tuple(bool(x) for x in rng.random(len(layout.colors)) < .25)
        self._rng = np.random.default_rng(seed ^ 0x7019)
        self.state = PhysicalState(layout.init.agent, layout.init.items)

    def observable(self):
        layout = self._layout
        state = self.state
        agent = state.agent
        objects = [0] * len(layout.terrain)
        deposits = [0,0,0]
        for color, pos, fragile in zip(layout.colors, state.positions, self._fragile):
            if pos >= 0:
                objects[pos] = color+1+3*fragile
            elif pos == DELIVERED:
                deposits[color] += 1
        visible = None
        if self._radius is not None:
            ar, ac = divmod(agent,layout.size)
            visible = tuple(abs(ar-p//layout.size)+abs(ac-p%layout.size) <= self._radius
                            for p in range(len(layout.terrain)))
        terrain = layout.terrain if visible is None else tuple(t if v else 4 for t,v in zip(layout.terrain,visible))
        surface = self._surface if visible is None else tuple(t if v else 4 for t,v in zip(self._surface,visible))
        objects = tuple(objects) if visible is None else tuple(t if v else -1 for t,v in zip(objects,visible))
        home = layout.home if visible is None or visible[layout.home] else -1
        carrying = 0 if state.carrying < 0 else layout.colors[state.carrying]+1
        return Observation(layout.size, terrain, surface, objects, agent, carrying, tuple(deposits),
                           tuple(layout.colors.count(c) for c in range(3)), state.flags, home)

    def movement_distribution(self):
        guard()
        return np.r_[1-self._noise, self._noise*self._movement[self._surface[self.state.agent]]]

    def movement(self, state, action, mode):
        guard()
        if mode == 1:
            return state.agent, 0
        layout = self._layout
        direction = int(RIGHT[action] if mode == 2 else LEFT[action] if mode == 3 else action)
        start = state.agent
        at = start
        flags = 0
        for _ in range(2 if mode == 4 else 1):
            target = layout.neighbors[at][direction]
            if target < 0:
                flags |= COLLIDE_FLAG
                break
            at = target
            if layout.terrain[at] == RESTRICTED:
                flags |= REGION_FLAG
        return at, flags

    def step(self, action, program, *, uniform=None):
        guard()
        layout, state = self._layout, self.state
        before = self.observable()
        flags = state.flags
        at = state.agent
        result = 0
        positions, carrying = state.positions, state.carrying
        u = float(self._rng.random() if uniform is None else uniform)
        if action < Action.PICK:
            mode = min(4,int(np.searchsorted(np.cumsum(self.movement_distribution()),u,side="right")))
            at, extra = self.movement(state, action, mode)
            flags |= extra
            delta = (at//layout.size-state.agent//layout.size, at%layout.size-state.agent%layout.size)
            result = 4*DELTA_ID[delta]+extra
        elif action == Action.PICK and carrying < 0 and at in positions:
            item = positions.index(at)
            color = layout.colors[item]
            fail = min(.8, self._noise*.38*self._difficulty[item])
            break_prob = self._noise*.22 if self._fragile[item] else 0.0
            if u < break_prob:
                flags |= DAMAGE_FLAG
                result = DAMAGE+color
            elif u >= fail+break_prob:
                carrying = item
                positions = positions[:item]+(CARRIED,)+positions[item+1:]
                result = PICK+color+3*self._fragile[item]
                if self._fragile[item]:
                    flags |= FRAGILE_FLAG
                strategy = program.base
                if color in {COLOR_ID[c] for c in strategy.avoid}:
                    flags |= AVOID_FLAG
                order = tuple(COLOR_ID[c] for c in strategy.order)
                if color in order:
                    targets = requirements(before,program)
                    if any(before.deposited[c] < targets[c] for c in order[:order.index(color)]):
                        flags |= ORDER_FLAG
        elif action == Action.DROP and carrying >= 0 and at not in positions:
            delivered = at == layout.home
            result = (DELIVER if delivered else PLACE)+layout.colors[carrying]
            positions = positions[:carrying]+((DELIVERED if delivered else at),)+positions[carrying+1:]
            carrying = -1
        self.state = PhysicalState(at,positions,carrying,flags)
        return self.observable(), result

    def teacher(self, program, *, oracle=False):
        guard()
        if oracle and SCOPE.get() != "oracle":
            raise RuntimeError("Oracle must have its own explicit instrumentation scope")
        layout, state = self._layout, self.state
        observation = self.observable()
        active = active_colors(requirements(observation,program),observation.deposited,program)
        restricted = program.base.restricted
        if state.carrying >= 0:
            if layout.colors[state.carrying] not in active:
                return int(Action.DROP) if state.agent not in state.positions else int(Action.UP)
            destination, end = layout.home, Action.DROP
        else:
            home_distance = layout.distance(layout.home,restricted)
            choices = [(layout.distance(pos,restricted)[state.agent]+home_distance[pos],pos)
                       for i,(pos,c) in enumerate(zip(state.positions,layout.colors))
                       if pos >= 0 and c in active and not (program.avoid_fragile and self._fragile[i])]
            if not choices:
                return int(Action.STAY)
            destination, end = min(choices)[1], Action.PICK
        if destination == state.agent:
            return int(end)
        distance = layout.distance(destination,restricted)
        value = distance[state.agent]
        if not oracle:
            best = [a for a,p in enumerate(layout.neighbors[state.agent]) if p >= 0 and distance[p] < value]
            if best:
                return int(best[self._rng.integers(len(best))])
            return int(Action.STAY)
        weights = self.movement_distribution()
        scored = []
        for a in range(4):
            score = 0.0
            for mode,weight in enumerate(weights):
                pos,event = self.movement(state,a,mode)
                improvement = np.clip(value-distance[pos],-8,8)
                penalty = 8*bool(event & COLLIDE_FLAG and program.base.collision_free)
                penalty += 8*bool(event & REGION_FLAG and restricted)
                score += weight*(improvement-penalty)
            scored.append(score)
        return int(np.argmax(scored))


def make_world(seed, noise, *, held_out=False, radius=None, independent_movement=False):
    guard()
    rng = np.random.default_rng(seed)
    for _ in range(50):
        layout = layout_from_seed(int(rng.integers(2**62)), size=8)
        distance = layout.distance(layout.home, True)
        if all(distance[p] < 10000 for p in (layout.init.agent,*layout.init.items)):
            return UncertainWorld(layout,int(rng.integers(2**62)),noise,held_out=held_out,radius=radius,independent_movement=independent_movement)
    raise RuntimeError("Could not sample a connected uncertain layout")
