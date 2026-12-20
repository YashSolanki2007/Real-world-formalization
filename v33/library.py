"""Evaluate candidate physical relations on three disjoint source streams."""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from .arena import ROOT, cases
from .control import Plan, episode
from .logic import observe, probe_type, program
from .probe import measure

DEFAULT = {"slide": 1.0, "lift": 0.005, "door": 1.0}
GRID = {
    "slide": [0.90, 0.96, 1.0, 1.04, 1.08],
    "lift": [0.002, 0.003, 0.004, 0.005, 0.007],
    "door": [0.88, 0.94, 1.0, 1.06, 1.12],
}


def compile_plan(s, skill, sensor, bank=DEFAULT):
    # SI. Ignore measurements from irrelevant diagnostics.
    mu = sensor.get("mu") or 0.27
    m = sensor.get("mass") or 0.12
    speed = min(0.72, bank["slide"] * math.sqrt(2 * 9.81 * mu * 0.35 * s.path_length))
    squeeze = min(0.016, 0.0004 + bank["lift"] * m)
    radius = (s.pivot_distance or 0.15) * bank["door"]
    return Plan(skill, speed, squeeze, radius, s.terminal_support)


def donor(c):
    s = observe(c)
    mode = probe_type(s)
    meas = measure(c, mode)
    meas.pop("trace", None)
    k = program(s)
    records = []
    for scale in GRID[k]:
        p = compile_plan(s, k, meas, {**DEFAULT, k: scale})
        r = episode(c, p)
        # Prefer lower displacement error and lower commanded normal force
        # after minimizing the number of failures.
        loss = r["error"] + 0.5 * p.squeeze if k == "lift" else r["error"]
        records.append(dict(scale=scale, ok=r["ok"], error=r["error"], loss=loss))
    return dict(case=asdict(c), sensor=meas, trials=records)


def learn():
    src = []
    for rig, task in enumerate(GRID):
        src.extend(c for c in cases("learn", 24, 71 + rig, rig) if c.task == task)
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(donor, src))
    bank = {}
    for k, choices in GRID.items():
        family = [r["trials"] for r in rows if r["case"]["task"] == k]
        scores = [
            (sum(not a[i]["ok"] for a in family), sum(a[i]["loss"] for a in family), v)
            for i, v in enumerate(choices)
        ]
        print(k, scores)
        bank[k] = min(scores)[-1]
    (ROOT / "sources.json").write_text(json.dumps(rows, indent=2))
    (ROOT / "bank.json").write_text(json.dumps(bank, indent=2))


if __name__ == "__main__":
    learn()
