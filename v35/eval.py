"""Matched closed-loop policy trials with the same camera timing as V34."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from v34.discover import adjust
from v34.memory import retrieve
from v34.run import Frozen, reset

from .world import ROOT, TASKS, Plant


def scene(case):
    from v34.run import scene as build

    return build(*TASKS[case])


def render(e, raw):
    return hashlib.sha256(
        raw["agentview_image"].tobytes() + raw["robot0_eye_in_hand_image"].tobytes()
    ).hexdigest()


def run(net, scene_data, s, arm, fit, plan):
    e, task, states = scene_data
    raw = reset(e, states[s["init"]])
    state = hashlib.sha256(e.get_sim_state().tobytes()).hexdigest()
    start = time.perf_counter()
    plant = Plant(s)
    last = np.zeros(7)
    rule = {}
    label = None
    trace = []
    ts = []
    if arm in ("no_lm", "no_memory", "full"):
        from .solver import Controller

        ctrl = Controller(plan[arm][s["id"]]["rule"])
    else:
        ctrl = None
    first = None
    for t in range(220):
        if t % 10 == 0:
            image = render(e, raw)
            if t == 0:
                first = image
            begin = time.perf_counter()
            act = net.chunk(raw, task, s["seed"] + t)
            ts.append(time.perf_counter() - begin)
            assert np.isfinite(act).all()
        u = act[t % 10].astype(float).clip(-1, 1)
        if arm == "v34" and t == 24:
            label, _ = retrieve(
                [(a[:3], a[3] * 0.001) for a in trace],
                fit["library"],
                np.array(fit["fir"]),
            )
            if label != "factory":
                rule = fit["library"][label]["search"]["rule"]
        v = ctrl.action(u, trace) if ctrl is not None else adjust(u, last, rule)
        assert np.max(abs(v)) <= 1.0
        x = raw["robot0_eef_pos"][0]
        raw, _, ok, _ = e.step(plant.apply(v, t))
        trace.append([*v[:3], (raw["robot0_eef_pos"][0] - x) * 1000, u[0]])
        last = v
        if ok:
            break
    return dict(
        id=s["id"],
        arm=arm,
        task=task,
        initial=first,
        state=state,
        ok=bool(ok),
        ticks=t + 1,
        elapsed=time.perf_counter() - start,
        ms=round(1000 * np.median(ts[1:] or ts), 3),
        label=label,
        events=ctrl.events if ctrl else [],
        altered=int(sum(abs(r[0] - r[4]) > 0.001 for r in trace)),
        prefix=hashlib.sha256(np.array(trace[:24]).tobytes()).hexdigest(),
        trajectory=hashlib.sha256(np.array(trace).tobytes()).hexdigest(),
        job=os.environ.get("SLURM_JOB_ID"),
    )


def main(arm, shard, net=None):
    shard = int(shard)
    case = shard % 6
    sched = json.loads((ROOT / "schedule.json").read_text())
    trials = [s for s in sched if s["case"] == case][shard // 6 :: 2]
    assert len(trials) == 42
    fit = json.loads(Path("results/v34/fits.json").read_text())
    plan = (
        json.loads(
            (ROOT / ("early.json" if arm == "no_lm" else "plan.json")).read_text()
        )
        if arm in ("no_lm", "no_memory", "full")
        else None
    )
    path = ROOT / f"{arm}-{shard:02d}.jsonl"
    saved = (
        {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    if len(saved) == len(trials):
        return
    data = scene(case)
    env, _, states = data
    from OpenGL import GL

    print(
        "renderer",
        GL.glGetString(GL.GL_RENDERER),
        os.getenv("CUDA_VISIBLE_DEVICES"),
        flush=True,
    )
    # Confirm rendering and reset stability against repeated poses before writing scores.
    fl = [render(env, reset(env, states[1])) for _ in range(3)]
    print("preflight", fl)
    assert len(set(fl)) == 1, "unstable camera"
    if case < 4:
        ref = json.loads((ROOT / "starts.json").read_text())[case]
        assert fl[0] == ref, (fl[0], ref)
    if net is None:
        net = Frozen("pi05" if arm == "pi05" else "smolvla")
    for s in trials:
        if s["id"] in saved:
            continue
        row = run(net, data, s, arm, fit, plan)
        with path.open("a") as f:
            print(json.dumps(row), file=f)
        print(
            arm,
            s["id"],
            row["ok"],
            row["ticks"],
            round(row["elapsed"], 2),
            row["initial"][:8],
            flush=True,
        )
    env.close()
    return net


if __name__ == "__main__":
    main(*sys.argv[1:])
