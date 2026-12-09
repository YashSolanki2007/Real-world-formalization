"""Locked numeric goals and their V10 language equivalents."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from v6.cases import ACTION, OBS
from v6.interface import compile, execute

from .arm import HALF, TIP_RADIUS


GEOMETRY = np.array([[[TIP_RADIUS, 0.], [HALF, .005], [HALF, .005], [.016, 0.], [.016, 0.]]], np.float32)
SPLIT_SEEDS = {"development": 812241, "train": 506318, "validation": 121776, "locked": 672528,
               "full_locked": 967951}
TRAIN = ("place_a", "place_b", "midpoint", "separation")
TEST = TRAIN+("weighted", "coupled", "live_edit")


@dataclass(frozen=True)
class Goal:
    center: tuple[float, float]
    radius: float
    weight: float
    separation: float = 0.

    def source(self):
        requirements = []
        if self.radius:
            if self.weight in (0., 1.):
                target = "object_A" if self.weight == 1. else "object_B"
                requirements.append(f"REQUIRE INSIDE({target}, region_1)")
            else:
                definition = f"DEFINE weighted_point: {self.weight:.8f}*POSITION(object_A)+{1-self.weight:.8f}*POSITION(object_B)"
                requirements.extend((definition, f"REQUIRE DISTANCE(weighted_point, CENTER(region_1)) <= {self.radius:.8f}"))
        if self.separation:
            requirements.append(f"REQUIRE DISTANCE(object_A, object_B) >= {self.separation:.8f}")
        return "\n".join((OBS, *requirements, ACTION))

    def regions(self):
        return np.array([[(*self.center, self.radius), (0.,0.,0.), (0.,0.,0.)]], np.float32)

    def numeric(self):
        return np.array((*self.center, self.radius, self.weight, self.separation), np.float32)


@dataclass(frozen=True)
class Scene:
    identity: str
    family: str
    xy: tuple
    goal: Goal
    previous_goal: Goal | None
    friction: float
    mass: float


def scenes(split, family, n):
    rng = np.random.default_rng(SPLIT_SEEDS[split]+TEST.index(family)*39563)
    output = []
    for i in range(n):
        xy = np.array([[.49,.085],[.49,-.085]])+rng.uniform([-.038,-.021],[.038,.021], (2,2))
        direction = rng.choice([-1,1])
        offsets = rng.uniform(.056,.093,2)*direction
        witness = xy.copy()
        witness[:,0] += offsets
        witness[:,1] += rng.uniform(-.028,.028,2)
        if family in ("separation", "coupled"):
            witness[:,1] += [.037, -.037]
        weight = {"place_a":1., "place_b":0., "weighted":.8, "coupled":.65, "live_edit":.8}.get(family,.5)
        center = tuple(weight*witness[0]+(1-weight)*witness[1])
        radius = 0. if family=="separation" else (.032 if family=="live_edit" else .027)
        separation = 0. if family not in ("separation", "coupled") else float(np.linalg.norm(witness[0]-witness[1])-.012)
        previous = Goal(center,radius,.5) if family=="live_edit" else None
        goal = Goal(center,radius,weight,separation)
        state = np.zeros((1,5,6),np.float32)
        state[0,1:3,:2] = witness
        if not execute(compile(goal.source()),state,GEOMETRY,goal.regions(),derivatives=False).success[0]:
            raise ValueError("Goal fixture has no geometric witness")
        friction, mass = rng.uniform(.52,.72), rng.uniform(.052,.078)
        digest = hashlib.sha256(np.array([*xy.ravel(), friction, mass],np.float64).tobytes()).hexdigest()[:20]
        output.append(Scene(digest,family,tuple(map(tuple,xy)),goal,previous,float(friction),float(mass)))
    return output
