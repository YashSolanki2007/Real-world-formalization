"""One short calibration on a reset copy of the target scene."""

import numpy as np

from .arena import DT, TABLE, Z, arm, wrist


def measure(c, mode, monitor=None):
    if mode == "N":
        return dict(mode=mode, ticks=0)
    a = arm(c)
    x, y, w, z = c.x, c.y, c.width, TABLE + Z
    a.reset(c, [x, y, z + 0.095], 0.04)
    obs = []

    def line(target, grip, n):
        start = a.tip.copy()
        for point in np.linspace(start, target, n + 1)[1:]:
            a.tick(point, grip, mode == "D")
            if monitor:
                monitor(a)
            obs.append([*a.pos, a.contact() | a.hit, wrist(a)])

    if mode == "D":
        start = x - w - (0.013 + c.rig * 0.001)
        line([start - 0.024, y, z + 0.08], 0.001, 12)
        line([start - 0.024, y, z], 0.001, 17)
        line([start - 0.002, y, z], 0.001, 9)
        line([start + 0.041, y, z], 0.001, 5)
        line([start - 0.016, y, z], 0.001, 7)
        line([start - 0.016, y, z], 0.001, 27)
        # Fit a quadratic to free motion, excluding the stationary tail.
        r = np.array(obs)
        hit = np.flatnonzero(r[:, 3])
        free = r[hit[-1] + 1 :, 0] if len(hit) else np.array([])
        pts = free[:-1][np.diff(free) > 0.001]
        estimate = None
        if len(pts) >= 3:
            estimate = float(
                np.clip(-2 * np.polyfit(np.arange(len(pts)) * DT, pts, 2)[0] / 9.81, 0.06, 0.8)
            )
        return dict(mode=mode, ticks=len(obs) + 1, mu=estimate, samples=len(pts), trace=obs)
    assert mode == "W"
    line([x, y, z], 0.04, 20)
    line([x, y, z], w - 0.005, 14)
    line([x, y, z + 0.023], w - 0.005, 10)
    line([x, y, z + 0.023], w - 0.005, 14)
    read = np.array(obs)[-5:]
    mass = float(np.clip(read[:, 4].mean() / 9.81, 0.03, 0.65)) if np.all(read[:, 3] == 3) else None
    return dict(mode=mode, ticks=len(obs) + 1, mass=mass, trace=obs)
