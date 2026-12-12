"""Independent sampled physical subgoals for the instructor and direct baseline."""

import jax
import jax.numpy as jp
from mujoco_playground import wrapper

from v24.actors import actor
from v24.geometry import MOVE, TURN, STAND, command, goal_features, relative, wrap


def pose(data):
    w, x, y, z = data.qpos[3:7]
    yaw = jp.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return jp.array([data.qpos[0], data.qpos[1], yaw])


class GoalEnv(wrapper.Wrapper):
    def __init__(self, env, kind, motor_path=None, motor_width=128):
        super().__init__(env)
        self.kind = kind
        self.motor = actor(motor_path, motor_width, 48, 12) if kind == "instructor" else None

    @property
    def action_size(self):
        return 2 if self.kind == "instructor" else 12

    @property
    def observation_size(self):
        return {"state": 52}

    def features(self, state):
        obs = goal_features(state.obs["state"], relative(pose(state.data), state.info["goal"], jp),
                            state.info["skill"], state.info["speed"], jp)
        return {"state": obs}

    def reset(self, rng):
        env_rng, goal_rng = jax.random.split(rng)
        state = self.env.reset(env_rng)
        return self.reset_goal(state, goal_rng)

    def reset_goal(self, state, rng):
        current = pose(state.data)
        u = jax.random.uniform(rng, (6,))
        skill = jp.where(u[0] < .62, MOVE, jp.where(u[0] < .87, TURN, STAND))
        angle = current[2]+(u[1]-.5)*2.8
        distance = .45 + 2.75*u[2]
        xy = current[:2] + jp.array([jp.cos(angle), jp.sin(angle)])*distance*(skill == MOVE)
        yaw = wrap(current[2] + (u[3]-.5)*2*jp.pi, jp)
        goal = jp.concatenate((xy, jp.array([yaw])))
        speed = jp.where(u[4] < .55, 0., jp.where(u[4] < .66, -.35, .35+.55*u[5]))
        state.info.update(goal=goal, skill=skill, speed=speed, goal_age=jp.zeros((), dtype=jp.int32),
                          sample_rng=rng)
        state.metrics.update(goal_progress=jp.zeros(()), goal_distance=jp.zeros(()))
        return state.replace(obs=self.features(state))

    def step(self, state, action):
        old = state.obs["state"]
        skill, speed = state.info["skill"], state.info["speed"]
        error = relative(pose(state.data), state.info["goal"], jp)
        desired = command(error, skill, speed, action if self.motor is not None else None, jp)
        state.info["command"] = desired
        state.info["steps_until_next_cmd"] = 500
        if self.motor is not None:
            action = self.motor(jp.concatenate([old[:45], desired]))
        state = self.env.step(state, action)
        err = relative(pose(state.data), state.info["goal"], jp)
        before, after = jp.linalg.norm(error[:2]), jp.linalg.norm(err[:2])
        progress = jp.where(skill == TURN, .55*(jp.abs(error[2])-jp.abs(err[2])), before-after)
        settled = jp.linalg.norm(self.env.get_local_linvel(state.data)[:2]) < .15
        reached = jp.where(skill == TURN, jp.abs(err[2]) < .13, after < .16)
        score = .65*state.reward + 1.8*progress + .012*(reached & settled) - .25*state.done
        state.metrics.update(goal_progress=progress, goal_distance=after)
        state.info["goal_age"] += 1
        return state.replace(obs=self.features(state), reward=score)
