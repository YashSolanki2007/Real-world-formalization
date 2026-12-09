"""Panda table-friction intervention and observable push history."""
from dataclasses import replace
import hashlib

import numpy as np

from v11.arm import Panda
from v11.tasks import SPLIT_SEEDS, TRAIN, TEST, scenes


N_HISTORY = 8
REFERENCE_FRICTION = .62
TRAIN_FRICTION = (.42,.84)
HELD_FRICTION = {"friction_low":(.27,.36),"friction_high":(.90,.99)}
FRICTION = ("friction_reference", *HELD_FRICTION)
SPLIT = {"scale_train":42759103,"scale_validation":89502233,"scale_test":30617279,"scale_contact":47159791,
         "scale_development":67115827}


class ContactPanda(Panda):
    def __init__(self, assets):
        super().__init__(assets)
        # Use the table's friction for cube-table pairs, including the low band.
        # Tool-cube friction and all other surfaces retain their original values.
        self.model.geom_priority[self.table_id] = 1
        self.history = np.zeros(N_HISTORY,np.float32)

    def reset(self, xy, friction=.62, mass=.065):
        self.model.geom_friction[self.table_id,0] = friction
        self.history.fill(0)
        super().reset(xy,.62,mass)

    def observe_push(self, push):
        move = push.move
        delta = self.cubes[move.body,:2]-push.origin
        self.history = np.array([*(8*move.delta),*(8*delta),float(push.contact),
                                 float(move.body==0),float(move.body==1),min(push.age,105)/105],np.float32)

    def observation(self):
        return np.r_[super().observation(),self.history]

    def save(self):
        return super().save(),self.history.copy()

    def restore(self, saved):
        super().restore(saved[0])
        self.history[:] = saved[1]


def regular(split, per_family):
    SPLIT_SEEDS.update(SPLIT)
    families = TRAIN if split in ("scale_train","scale_validation") else TEST
    rng = np.random.default_rng(SPLIT[split]^9639)
    result = []
    for family in families:
        for scene in scenes(split,family,per_family):
            if split in ("scale_train","scale_validation"):
                goal = scene.goal
                if family in ("place_a","place_b"):
                    goal = replace(goal,radius=float(rng.uniform(.017,.031)))
                scene = replace(scene,goal=goal,friction=float(rng.uniform(*TRAIN_FRICTION)))
            else:
                scene = replace(scene,friction=REFERENCE_FRICTION)
            result.append(scene)
    return result


def friction_cases(per_family):
    SPLIT_SEEDS.update(SPLIT)
    rng = np.random.default_rng(SPLIT["scale_contact"]^32891)
    result = []
    pairs = {}
    for family in ("place_a","place_b"):
        for original in scenes("scale_contact",family,per_family):
            goal = replace(original.goal,radius=.019)
            pair = {}
            values = {"friction_reference":REFERENCE_FRICTION,
                      **{key:float(rng.uniform(*bounds)) for key,bounds in HELD_FRICTION.items()}}
            for group,value in values.items():
                identity = hashlib.sha256(f"{original.identity}-{group}".encode()).hexdigest()[:20]
                result.append(replace(original,identity=identity,goal=goal,friction=value,family=group))
                pair[group] = identity
            pairs[original.identity] = pair
    return result,pairs
