"""Geometric goal and command interface shared by training and deployment."""

import numpy as np

MOVE, TURN, STAND = range(3)


def wrap(x, lib=np):
    return lib.arctan2(lib.sin(x), lib.cos(x))


def relative(pose, target, lib=np):
    delta = target[..., :2] - pose[..., :2]
    heading = pose[..., 2]
    c, s = lib.cos(heading), lib.sin(heading)
    x, y = c*delta[..., 0]+s*delta[..., 1], -s*delta[..., 0]+c*delta[..., 1]
    return lib.stack((x, y, wrap(target[..., 2]-heading, lib)), axis=-1)


def goal_features(proprio, err, skill, speed, lib=np):
    flags = (skill[..., None] == lib.arange(3)).astype(proprio.dtype)
    return lib.concatenate((proprio[..., :45], err, flags, speed[..., None]), axis=-1)


def command(err, skill, speed, residual=None, lib=np):
    x, y, yaw = (err[..., i] for i in range(3))
    distance = lib.sqrt(x*x+y*y)
    reverse = speed < 0.
    bearing = wrap(lib.arctan2(y, x) + lib.pi*reverse, lib)
    delegated = speed == 0.
    cap = lib.where(delegated, .85, lib.abs(speed))
    # Stop translating before the waypoint and finish the orientation in place.
    v = lib.minimum(cap, 1.55*distance) * lib.maximum(0., lib.cos(bearing))
    v = lib.where((skill == MOVE) & (distance > .09), lib.where(reverse, -v, v), 0.)
    angle = lib.where(skill == MOVE, bearing, yaw)
    turn = lib.where((skill == STAND) | ((skill == MOVE) & (distance <= .09)),
                     0., lib.clip(2.4*angle, -1.1, 1.1))
    if residual is not None:
        v = lib.where((skill == MOVE) & delegated, v*(1.+.55*residual[..., 0]), v)
        turn = turn*(1.+.40*residual[..., 1])
    return lib.stack((v, lib.zeros_like(v), lib.clip(turn, -1.2, 1.2)), axis=-1)
