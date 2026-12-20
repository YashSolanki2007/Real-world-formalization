"""Shared Cartesian skills and physical success criteria."""

import math
from dataclasses import dataclass

import numpy as np

from .arena import DT, TABLE, Z, arm

STAGES = {
    "push": ("make_contact", "push", "brake", "separate"),
    "slide": ("make_contact", "accelerate", "separate", "coast"),
    "lift": ("pinch", "lift", "hold"),
    "carry": ("pinch", "lift", "transport", "lower", "release"),
    "drawer": ("make_contact", "guide", "separate"),
    "door": ("make_contact", "follow_arc", "separate"),
    "stack": ("pinch", "lift", "transport", "lower", "support", "release"),
}


@dataclass(frozen=True)
class Plan:
    skill: str
    speed: float
    squeeze: float
    arc: float
    height: float


def expert(c):
    return Plan(
        c.task,
        min(0.72, 1.04 * math.sqrt(2 * 9.81 * c.friction * 0.35 * c.distance)),
        min(0.016, 0.0004 + 0.005 * c.mass),
        c.radius,
        0.044,
    )


def episode(c, p, record=False, mpc=False, world=None, resume=False, monitor=None, reflex=None):
    if mpc:
        from .predict import Tracker

        tracker = Tracker(c)
    a = world if world is not None else arm(c)
    x, y, w, L = c.x, c.y, c.width, c.distance
    z = TABLE + Z
    hand = 0.013 + c.rig * 0.001
    offset = hand + w
    grasp = p.skill in ("lift", "carry", "stack")
    # Start just above the manipulation site, no contact.
    if not resume:
        a.reset(c if world is None else world.c, [x, y, z + 0.095], 0.04)
    log = []

    def tick(x0, y0, z0, grip):
        if reflex is not None:
            grip = reflex(a, grip, w)
        if mpc:
            x0, y0, z0 = tracker.step(a, [x0, y0, z0], grip, len(log))
        a.tick([x0, y0, z0], grip, p.skill == "slide")
        if monitor:
            monitor(a)
        log.append(
            [
                *a.tip,
                *a.pos,
                *a.d.qpos[7:9],
                a.contact() | a.hit,
                a.d.qvel[9],
                a.d.qpos[9],
                x0,
                y0,
                z0,
                grip,
            ]
        )

    def line(to, grip, n):
        start = a.tip.copy()
        delta = (np.asarray(to) - start) / n
        for j in range(n):
            tick(*(start + (j + 1) * delta), grip)

    def hold(to, grip, n):
        for _ in range(n):
            tick(*to, grip)

    if resume:
        line([*a.tip[:2], z + 0.095], 0.001, 19)
        line([x, y, z + 0.095], 0.04, 27)
    if grasp:
        gap = max(0.001, w - p.squeeze)
        line([x, y, z], 0.04, 20)
        hold([x, y, z], 0.04, 5)
        hold([x, y, z], gap, 12)
        peak = z + (L if p.skill == "lift" else 0.105)
        line([x, y, peak], gap, 22)
        hold([x, y, peak], gap, 7)
        if p.skill == "lift":
            hold([x, y, peak], gap, 28)
        else:
            line([x + L, y, peak], gap, 28)
            hold([x + L, y, peak], gap, 6)
            place = z + (0.003 if p.skill == "carry" else p.height + 0.003)
            line([x + L, y, place], gap, 22)
            hold([x + L, y, place], gap, 7)
            hold([x + L, y, place], 0.041, 10)
            line([x + L, y, peak], 0.041, 16)
            hold([x + L, y, peak], 0.041, 18)
    else:
        start = x - offset - 0.026
        line([start, y, z + 0.08], 0.001, 12)
        line([start, y, z], 0.001, 17)
        line([x - offset - 0.002, y, z], 0.001, 9)
        if p.skill == "slide":
            # Follow a constant-speed pushing stroke, then let the object coast.
            n = max(5, round(0.65 * L / (p.speed * DT) + 1.0))
            for k in range(n):
                d = (0.33 if k == 0 else k) * p.speed * DT
                tick(x - offset + d, y, z, 0.001)
            hold([x - offset - 0.02, y, z], 0.001, 42)
        elif p.skill == "door":
            for theta in np.linspace(0, L / p.arc, 40):
                tick(
                    x + p.arc * math.sin(theta) - offset * math.cos(theta),
                    y + p.arc * (math.cos(theta) - 1) + offset * math.sin(theta),
                    z,
                    0.001,
                )
            hold(a.tip.copy(), 0.001, 6)
            line([x - offset - 0.02, y, z], 0.001, 22)
        else:
            n = 38 if p.skill == "push" else 30
            line([x + L - offset, y, z], 0.001, n)
            hold([x + L - offset, y, z], 0.001, 10)
            line([x + L - offset - 0.045, y, z], 0.001, 12)
        hold(a.tip.copy(), 0.001, 12)
    r = np.asarray(log)
    hit = np.flatnonzero(r[:, 8])
    last = int(hit[-1]) if len(hit) else -1
    coast = float(r[-1, 3] - r[last, 3]) if last >= 0 else 0.0
    goal = np.array([x + L, y, z])
    if c.task == "lift":
        goal = np.array([x, y, z + L])
    if c.task == "stack":
        goal[2] += 0.044
    if c.task == "door":
        t = L / c.radius
        goal = np.array([x + c.radius * math.sin(t), y + c.radius * (math.cos(t) - 1), z + 0.006])
    if c.task == "drawer":
        goal[2] += 0.006
    err = float(np.linalg.norm(r[-1, 3:6] - goal))
    speed = float(np.linalg.norm(r[-1, 3:6] - r[-6, 3:6]) / (DT * 5))
    lifted = float(r[:, 5].max() - z)
    ok = last >= 0 and err < 0.016 and speed < 0.035
    if c.task == "slide":
        ok = ok and coast > 0.018 and r[last, 3] < x + 0.82 * L
    if c.task == "lift":
        ok = ok and np.all(r[-10:, 8] == 3)
    if c.task in ("carry", "stack"):
        ok = ok and lifted > 0.06 and last < len(log) - 12
    if c.task == "stack":
        base = a.d.qpos[16:19]
        ok = (
            ok
            and np.linalg.norm(base - [x + L, y, TABLE + 0.022]) < 0.015
            and abs(a.pos[2] - base[2] - 0.046) < 0.004
        )
    if c.task == "door":
        ok = ok and abs(a.d.qpos[9] - L / c.radius) < 0.1
    return dict(
        ok=bool(ok),
        error=err,
        coast=coast,
        lift=lifted,
        ticks=len(log),
        last=last,
        contacts=len(hit),
        speed=speed,
        final=r[-1, 3:6].tolist(),
        **({"trace": r.tolist()} if record else {}),
    )
