"""Post hoc load audit at the controller frequency, including probe contact."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import mujoco as mj
import numpy as np

from .arena import DT, ROOT
from .control import episode
from .library import compile_plan
from .logic import observe, program, suite
from .probe import measure


def audit(c):
    s = observe(c)
    values = []

    def record(a):
        normal = 0.0
        f = np.zeros(6)
        for i, h in enumerate(a.d.contact):
            if a.part in h.geom and any(g in a.pads for g in h.geom):
                mj.mj_contactForce(a.m, a.d, i, f)
                normal += f[0]
        values.append(float(normal))

    def metrics(ok):
        row = dict(ok=ok, peak=max(values), impulse=sum(values) * DT)
        values.clear()
        return row

    reading = measure(c, "W", record)
    out = {"probe": metrics(reading["mass"] is not None)}
    for name in ("strict", "firm", "calibrated"):
        p = compile_plan(s, program(s), reading if name == "calibrated" else {})
        if name == "firm":
            p = replace(p, squeeze=0.0035)
        result = episode(c, p, monitor=record)
        out[name] = metrics(result["ok"])
    return c.key, out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        data = dict(ex.map(audit, [c for c in suite() if c.task in ("lift", "carry", "stack")]))
    (ROOT / "effort.json").write_text(json.dumps(data))
    for k in ("firm", "calibrated", "probe"):
        print(
            k,
            np.mean([v[k]["impulse"] for v in data.values()]),
            np.mean([v[k]["peak"] for v in data.values()]),
        )
