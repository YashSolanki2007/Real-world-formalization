"""Run a fresh LIBERO trajectory through each finalist before admitting a rule."""

import json
import sys

import numpy as np

from . import probe
from .solver import Controller, error, read, split
from .world import ROOT, Plant


def verify(item):
    idx, s, hold, rule = item
    env = probe.env
    plant = Plant(s)
    env.seed(35)
    env.reset()
    env.robots[0].gripper.current_action = np.zeros(env.robots[0].gripper.dof)
    env.set_init_state(probe.state)
    for _ in range(15):
        obs, *_ = env.step([0.0] * 6 + [-1.0])
    ctrl = Controller(rule)
    delta = []
    for t, row in enumerate(hold):
        u = np.r_[row[:3], 0.0, 0.0, 0.0, -1.0]
        v = ctrl.action(u, [])
        x = obs["robot0_eef_pos"][0]
        obs, *_ = env.step(plant.apply(v, t))
        delta.append(float((obs["robot0_eef_pos"][0] - x) * 1000))
    return idx, delta


def jobs(group):
    data = np.load(ROOT / "probes.npz")["probes"]
    pre = read("preflight")
    schedule = read("schedule")
    advanced = read("fits27") if group == "advanced" else {}
    for i, p in enumerate(data):
        row = pre[str(i)]
        if row["stage"] != "probe":
            continue
        fit = advanced.get(str(i), row["fit"])
        rule = fit["rule"]
        if not rule or (group == "advanced" and rule == row["fit"]["rule"]):
            continue
        yield i, schedule[i], split(p)[3], rule


def audit(data, rule, measured):
    _, _, _, hold = split(data)
    repaired = hold.copy()
    repaired[:, 3] = measured
    raw = error(None, hold)
    forecast = error(rule, hold)
    after = error(None, repaired)
    accept = forecast < 0.80 * raw and after < 0.80 * raw
    return dict(raw=raw, forecast=forecast, after=after, accept=accept)


if __name__ == "__main__":
    import multiprocessing as mp

    group = sys.argv[1]
    todo = list(jobs(group))
    print(group, len(todo), flush=True)
    outcomes = {}
    if todo:
        with mp.get_context("spawn").Pool(4, initializer=probe.init) as pool:
            for i, arr in pool.imap(verify, todo):
                outcomes[str(i)] = arr
                if len(outcomes) % 40 == 0:
                    print(len(outcomes), flush=True)
    (ROOT / f"verify_{group}.json").write_text(json.dumps(outcomes))
