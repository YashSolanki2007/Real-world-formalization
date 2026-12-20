"""Independent slip evaluation on 180 new objects. Frozen threshold and increments."""

import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from .arena import DT, ROOT, arm, cases
from .control import episode
from .library import compile_plan
from .logic import observe, program
from .reflex import Slip


class Delayed(Slip):
    def __init__(self, seed, lag, sigma):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.lag = lag
        self.sigma = sigma
        self.buffer = deque(maxlen=lag + 1)

    def sense(self, a):
        self.buffer.append(super().sense(a) + self.rng.normal(0, self.sigma))
        return self.buffer[0]


def conditions():
    for seed in (341, 379, 433):
        rng = np.random.default_rng([3311, seed])
        for c in cases("extra", 20, seed, 3):
            if c.task not in ("lift", "carry", "stack"):
                continue
            yield (
                replace(c, mass=c.mass * rng.uniform(1.0, 1.5)),
                float(rng.uniform(0.33, 0.75)),
                int(rng.integers(2**31)),
            )


def run_one(args):
    c, mu, seed = args
    a = arm(c)
    a.m.geom_friction[a.pads, 0] = mu
    s = observe(c)
    p = compile_plan(s, program(s), {})
    results = {}
    for name, ctrl in [
        ("firm", None),
        ("maximum", None),
        ("exact", Slip()),
        ("noise", Delayed(seed, 0, 0.0005)),
        ("delay", Delayed(seed, 3, 0.0)),
        ("both", Delayed(seed, 3, 0.0005)),
    ]:
        force = []

        def log(sim):
            force.append(float(abs(sim.d.actuator_force[7:]).sum()) if sim.contact() else 0.0)

        r = episode(
            c, replace(p, squeeze=0.0125 if name == "maximum" else 0.0035), monitor=log, reflex=ctrl
        )
        results[name] = dict(
            ok=r["ok"],
            error=r["error"],
            impulse=sum(force) * DT,
            adjustments=ctrl.adjustments if ctrl else 0,
        )
    return dict(key=c.key, mass=c.mass, mu=mu, seed=seed, methods=results)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(run_one, conditions()))
    (ROOT / "noise.json").write_text(json.dumps(rows))
    for m in rows[0]["methods"]:
        print(
            m,
            sum(r["methods"][m]["ok"] for r in rows),
            round(np.mean([r["methods"][m]["impulse"] for r in rows]), 2),
        )
