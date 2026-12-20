"""Exploratory in-motion slip response, with a matched fixed-force comparison."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from .arena import DT, ROOT, arm
from .control import episode
from .library import compile_plan
from .logic import observe, program
from .stress import fresh


class Slip:
    def __init__(self):
        self.extra = 0.0
        self.initial = None
        self.adjustments = 0

    def sense(self, a):
        return a.tip[2] - a.pos[2]

    def __call__(self, a, gap, width):
        if gap >= width:
            return gap
        # Reading at the preceding tick. Observe relative vertical displacement.
        separation = self.sense(a)
        if self.initial is None:
            self.initial = separation
        if separation - self.initial > 0.0009 and self.extra < 0.009:
            self.initial = separation
            self.extra = min(0.009, self.extra + 0.003)
            self.adjustments += 1
        return max(0.001, gap - self.extra)


def compare(args):
    base, mu, load = args
    c = replace(base, mass=base.mass * load)
    a = arm(c)
    a.m.geom_friction[a.pads, 0] = mu
    s = observe(c)
    p = compile_plan(s, program(s), {})
    outcomes = {}
    for name, closure in [("firm", 0.0035), ("maximum", 0.0125), ("feedback", 0.0035)]:
        ctrl = Slip() if name == "feedback" else None
        force = []

        def log(sim):
            force.append(float(abs(sim.d.actuator_force[7:]).sum()) if sim.contact() else 0.0)

        r = episode(c, replace(p, squeeze=closure), monitor=log, reflex=ctrl)
        outcomes[name] = dict(
            ok=r["ok"],
            error=r["error"],
            peak=max(force),
            impulse=sum(force) * DT,
            adjustments=ctrl.adjustments if ctrl else 0,
        )
    return dict(key=c.key, mu=mu, load=load, methods=outcomes)


def run():
    jobs = [t for t in fresh() if t[0].task in ("lift", "carry", "stack")]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(compare, jobs))
    (ROOT / "reflex.json").write_text(json.dumps(rows))
    for mu, load in ((1.25, 1.0), (1.25, 1.5), (0.45, 1.0), (0.45, 1.5)):
        group = [r for r in rows if r["mu"] == mu and r["load"] == load]
        print(
            mu,
            load,
            {
                m: (
                    sum(r["methods"][m]["ok"] for r in group),
                    round(sum(r["methods"][m]["impulse"] for r in group) / len(group), 2),
                )
                for m in rows[0]["methods"]
            },
        )


if __name__ == "__main__":
    run()
