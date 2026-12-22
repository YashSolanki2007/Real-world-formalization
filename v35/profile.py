"""Measure only CPU selection, excluding sensors, fitting, actuation and decoding."""

import json
import platform
import time

import numpy as np

from .index import Index
from .learn import BASE_RULES, initial, split
from .solver import ROOT, error, read


def measure(fast=False):
    probes = np.load(ROOT / "probes.npz")["probes"]
    plan = read("plan")["full"]
    timings = []
    for rep in range(4):
        bank = []
        index = Index()
        trial = []
        for i, p in enumerate(probes):
            s = split(p)[0]
            start = time.perf_counter_ns()
            if fast:
                stage, ref = index.select(s)
                idx = ref if stage == "reuse" else None
            else:
                stage, rule = initial(s)
                idx = None
                if bank and stage == "probe":
                    j, r = min(bank, key=lambda t: error(t[1], s))
                    if error(r, s) < min(0.33, 0.5 * error(None, s)):
                        idx = j
            trial.append((time.perf_counter_ns() - start) / 1e6)
            assert idx == plan[i]["from_id"]
            if fast:
                expected = plan[i]["stage"]
                assert stage == (
                    expected if expected in ("healthy", "known", "reuse") else "probe"
                )
                if stage == "known":
                    assert BASE_RULES[ref] == plan[i]["rule"]
            if plan[i]["stage"] == "discovery":
                bank.append((i, plan[i]["rule"]))
                index.add(i, plan[i]["rule"])
        if rep:
            timings.append(trial)
    mid = np.median(timings, axis=0)
    data = dict(
        machine=platform.machine(),
        numpy=np.__version__,
        python=platform.python_version(),
        times_ms=timings,
        median=float(np.median(mid)),
        p95=float(np.percentile(mid, 95)),
        cycle_ms=[float(np.median(g)) for g in np.split(mid, 7)],
    )
    (ROOT / ("fast.json" if fast else "timing.json")).write_text(json.dumps(data))
    print(data["median"], data["p95"], data["cycle_ms"])


if __name__ == "__main__":
    measure()
    measure(True)
