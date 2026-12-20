"""Fresh paired conditions on the fourth pad geometry. Material changes stay private."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

from .arena import ROOT, arm, cases
from .control import episode
from .library import compile_plan
from .logic import observe, probe_type, program
from .probe import measure
from .study import physical_key


def fresh():
    for seed in (113, 127, 151):
        for c in cases("extra", 10, seed, 3):
            yield c, 1.25, 1.0
            if c.task in ("lift", "carry", "stack"):
                for mu, load in ((1.25, 1.5), (0.45, 1.0), (0.45, 1.5)):
                    yield c, mu, load


def evaluate(args):
    base, mu, load = args
    c = replace(base, mass=base.mass * load)
    a = arm(c)
    a.m.geom_friction[a.pads, 0] = mu
    s = observe(c)
    skill = program(s)
    sensor = measure(c, probe_type(s))
    sensor.pop("trace", None)
    original = compile_plan(s, skill, {})
    adjusted = compile_plan(s, skill, sensor)
    plans = dict(
        strict=original,
        firm=replace(original, squeeze=0.0035),
        calibrated=adjusted,
        firm_tap=replace(adjusted, squeeze=0.0035),
    )
    cache = {}
    results = {}
    for name, p in plans.items():
        sig = physical_key(p)
        if sig not in cache:
            cache[sig] = episode(c, p)
        results[name] = cache[sig]
    return dict(case=asdict(c), pad_friction=mu, mass_scale=load, sensor=sensor, methods=results)


def aggregate(rows):
    for mu, load in ((1.25, 1.0), (1.25, 1.5), (0.45, 1.0), (0.45, 1.5)):
        subset = [r for r in rows if r["pad_friction"] == mu and r["mass_scale"] == load]
        groups = [subset, [r for r in subset if r["case"]["task"] in ("lift", "carry", "stack")]]
        for group in groups if len(subset) > 90 else groups[1:]:
            print(
                mu,
                load,
                len(group),
                {m: sum(r["methods"][m]["ok"] for r in group) for m in group[0]["methods"]},
            )


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(evaluate, fresh()))
    (ROOT / "stress.json").write_text(json.dumps(rows))
    aggregate(rows)
