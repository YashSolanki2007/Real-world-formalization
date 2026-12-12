"""Native MuJoCo evaluation using the same Playground model and joint interface."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from mujoco_playground._src.locomotion.go1 import joystick

DT = .02


@dataclass
class Sample:
    pose: np.ndarray
    proprio: np.ndarray
    height: float
    up: float
    feet: np.ndarray
    power: float

    @property
    def fallen(self):
        return self.height < .14 or self.up < .50

    @property
    def stable(self):
        return self.up > .94 and .20 < self.height < .37 and np.linalg.norm(self.proprio[:2]) < .17 and abs(self.proprio[5]) < .22


class Simulator:
    def __init__(self, terrain="flat_terrain"):
        config = joystick.default_config()
        config.impl = "jax"
        self.env = joystick.Joystick(task=terrain, config=config)
        self.model = self.env.mj_model
        self.home = self.model.keyframe("home").qpos.copy()
        self.joint_home = self.home[7:]
        self.adr = {}
        for name in ("local_linvel", "gyro", "upvector"):
            item = self.model.sensor(name)
            self.adr[name] = slice(int(item.adr[0]), int(item.adr[0]+item.dim[0]))
        self.foot_adr = [int(self.model.sensor(f"{name}_floor_found").adr[0]) for name in ("FR", "FL", "RR", "RL")]

    def new(self, seed, yaw=None):
        rng = np.random.default_rng(seed)
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.home
        data.qpos[:2] = rng.uniform(-.12, .12, 2)
        angle = rng.uniform(-math.pi, math.pi) if yaw is None else yaw
        data.qpos[3:7] = math.cos(angle/2), 0., 0., math.sin(angle/2)
        data.qvel[:] = rng.uniform(-.045, .045, self.model.nv)
        data.ctrl[:] = self.joint_home
        mujoco.mj_forward(self.model, data)
        return data

    def sense(self, data, previous):
        w, x, y, z = data.qpos[3:7]
        yaw = math.atan2(2.*(w*z+x*y), 1.-2.*(y*y+z*z))
        pose = np.array((data.qpos[0], data.qpos[1], yaw))
        matrix = data.site_xmat[self.env._imu_site_id].reshape(3, 3)
        gravity = -matrix[2]
        sensed = np.concatenate((data.sensordata[self.adr["local_linvel"]],
                                 data.sensordata[self.adr["gyro"]], gravity, data.qpos[7:]-self.joint_home,
                                 data.qvel[6:], previous)).astype(np.float32)
        return Sample(pose, sensed, float(data.qpos[2]), float(-gravity[-1]),
                      data.sensordata[self.foot_adr] > 0,
                      float(np.abs(data.actuator_force*data.qvel[6:]).sum()))

    def step(self, data, action):
        data.ctrl[:] = self.joint_home + .5*np.clip(action, -1., 1.)
        mujoco.mj_step(self.model, data, nstep=5)
