"""Closed-loop task interpreter. Only local goal and skill reach the controller."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from v24.dsl import Conditional
from v24.geometry import MOVE, TURN, STAND, wrap
from v24.native import DT


@dataclass(frozen=True)
class Request:
    skill: int
    goal: np.ndarray
    speed: float


class Runtime:
    def __init__(self, code, points):
        self.pending = deque(code)
        self.points = points
        self.active = None
        self.goal = None
        self.initial_pose = None
        self.age = self.dwell = 0
        self.completed = []
        self.status = "running"
        self.current_tick = 0

    def replace(self, code, points):
        self.pending = deque(code)
        self.points = points
        self.active = None

    def start(self, skill, sample):
        self.active = skill
        self.goal = sample.pose.copy()
        self.initial_pose = sample.pose.copy()
        self.age = self.dwell = 0
        if skill.name == "Move":
            self.goal[:2] = self.points[skill.value]
        elif skill.name == "Face":
            delta = np.asarray(self.points[skill.value])-sample.pose[:2]
            self.goal[2] = math.atan2(delta[1], delta[0])
        elif skill.name == "Turn":
            self.goal[2] = float(wrap(self.goal[2]+skill.value))

    def update(self, sample):
        self.current_tick += 1
        if self.status != "running":
            return None
        if sample.fallen:
            self.status = "fall"
            return None
        if self.active is not None:
            current = self.active
            dist = float(np.linalg.norm(self.goal[:2]-sample.pose[:2]))
            angle = abs(float(wrap(self.goal[2]-sample.pose[2])))
            if current.name == "Move":
                ok = dist <= .19 and np.linalg.norm(sample.proprio[:2]) <= .24 and sample.up > .87
                needed = 5
            elif current.name in ("Turn", "Face"):
                ok = angle <= .18 and abs(sample.proprio[5]) < .30 and sample.up > .87
                needed = 6
            else:
                ok = sample.stable
                needed = math.ceil(current.value/DT)
            self.dwell = self.dwell+1 if ok else 0
            if self.dwell >= needed:
                self.completed.append((current.name, self.age, sample.pose.tolist(), self.goal.tolist(), dist, angle,
                                       self.initial_pose.tolist()))
                self.active = None
            elif self.age >= (410 if current.name == "Move" else 350 if current.name != "Stand" else needed+220):
                self.status = f"{current.name.lower()}_timeout"
                return None
        while self.active is None and self.pending:
            item = self.pending.popleft()
            if isinstance(item, Conditional):
                self.pending.extendleft(reversed(item.yes if sample.stable else item.no))
            else:
                self.start(item, sample)
        if self.active is None:
            self.status = "finished"
            return None
        self.age += 1
        kind = MOVE if self.active.name == "Move" else STAND if self.active.name == "Stand" else TURN
        return Request(kind, self.goal, self.active.speed)
