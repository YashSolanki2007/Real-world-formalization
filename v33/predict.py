"""Short-horizon tracking MPC with fixed nominal dynamics and observed state."""

from dataclasses import replace

import mujoco as mj
import numpy as np

from .arena import Arm


class Tracker:
    def __init__(self, c):
        # The visible constrained mechanism and collision geometry are known.
        self.model = Arm(replace(c, mass=0.12, friction=0.27))
        self.adjustment = 1.0

    def step(self, actual, goal, grip, tick):
        sim = self.model
        origin = actual.tip.copy()
        delta = np.asarray(goal) - origin
        if tick % 3 == 0:
            # Shoot constant Cartesian setpoints for 60 ms, replan at 20 ms
            # during motion via the reference servo, refresh gains at 60 ms.
            best = float("inf")
            for gain in (0.85, 1.0, 1.15):
                d = sim.d
                d.qpos[:] = actual.d.qpos
                d.qvel[:] = actual.d.qvel
                d.qacc_warmstart[:] = actual.d.qacc_warmstart
                d.ctrl[:] = actual.d.ctrl
                mj.mj_forward(sim.m, d)
                cost = 0.0
                for i in range(3):
                    sim.tick(origin + gain * delta, grip)
                    err = sim.tip - goal
                    cost += err @ err + 0.000001 * (d.qvel[:7] @ d.qvel[:7])
                if cost < best:
                    best = cost
                    self.adjustment = gain
        return origin + self.adjustment * delta
