import hashlib
import json
import sys
import time

import cv2
import numpy as np
import torch

from .discover import adjust
from .identify import ROOT, servo
from .policy import Frozen


def scene(suite, idx):
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()[suite]()
    task = bench.get_task(idx)
    env = OffScreenRenderEnv(
        bddl_file_name=bench.get_task_bddl_file_path(idx),
        camera_heights=256,
        camera_widths=256,
        hard_reset=False,
    )
    states = bench.get_task_init_states(idx)
    print("scene", task.language, len(states))
    return env, task.language, states


def reset(env, state):
    env.seed(34)
    env.reset()
    env.robots[0].gripper.current_action = np.zeros(env.robots[0].gripper.dof)
    raw = env.set_init_state(state)
    for _ in range(10):
        raw, *_ = env.step([0.0] * 6 + [-1.0])
    return raw


def pilot(name):
    net = Frozen(name)
    env, task, states = scene("libero_object", 0)
    raw = reset(env, states[0])
    m = env.sim.model
    print(m.body_names)
    print(
        "pads",
        [
            (j, g, m.geom_friction[j], m.geom_priority[j])
            for j, g in enumerate(m.geom_names)
            if g and "finger" in g
        ],
    )
    start = time.time()
    for t in range(240):
        if t % 10 == 0:
            a = net.chunk(raw, task, 3400 + t)
            print(
                t,
                np.round(raw["robot0_eef_pos"], 3),
                np.round(a[0], 3),
                round(time.time() - start, 2),
            )
        raw, _, done, _ = env.step(a[t % 10].copy())
        if done:
            break
    print("pilot", t, done, time.time() - start)
    env.close()


TASKS = [
    ("libero_object", 0),
    ("libero_object", 7),
    ("libero_spatial", 2),
    ("libero_goal", 0),
]
LIMIT = 220


def stress(env, kind):
    m = env.sim.model
    meta = {}
    if kind == "contact":
        # Modify freely movable task objects, preserving their shape and CoM.
        for j, name in enumerate(m.body_names):
            if (
                name
                and name.endswith("_main")
                and "basket" not in name
                and m.body_mass[j] > 0
                and m.body_jntnum[j]
                and m.jnt_type[m.body_jntadr[j]] == 0
            ):
                meta[name] = float(m.body_mass[j])
                m.body_mass[j] *= 3.0
                m.body_inertia[j] *= 3.0
        for j, name in enumerate(m.geom_names):
            if name and "finger" in name and "collision" in name:
                m.geom_priority[j] = 2
                m.geom_friction[j, 0] = 0.48
        import mujoco

        mujoco.mj_setConst(m._model, env.sim.data._data)
    return meta


def play(net, scene_data, init, case, key, method, rule, level, prefix, memory=None):
    env, task, states = scene_data
    raw = reset(env, states[init])
    before = hashlib.sha256(
        raw["agentview_image"].tobytes() + raw["robot0_eye_in_hand_image"].tobytes()
    ).hexdigest()
    numeric = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
    trace = []
    times = []
    imgs = []
    start = time.perf_counter()
    last = np.zeros(7)
    ticks = 0
    holds = 0
    was_closed = False
    done = False
    selection = {}
    records = []
    queue = [np.array([0.0] * 6 + [-1.0]) for _ in range(2)]
    for i in range(LIMIT):
        if memory is not None and i == 24:
            from .memory import retrieve

            begin = time.perf_counter()
            label, scores = retrieve(
                records, memory["library"], np.array(memory["fir"])
            )
            rule = (
                {} if label == "factory" else memory["library"][label]["search"]["rule"]
            )
            selection = dict(
                selected=label, scores=scores, retrieval_s=time.perf_counter() - begin
            )
        if i % 10 == 0:
            t = time.perf_counter()
            view = raw
            if method == "dim":
                view = raw.copy()
                for cam in ["agentview_image", "robot0_eye_in_hand_image"]:
                    view[cam] = (raw[cam] * 0.35).astype(np.uint8)
            actions = net.chunk(view, task, 34000 + case * 500 + init * 20 + i)
            times.append(time.perf_counter() - t)
            assert np.isfinite(actions).all()
        u = np.clip(actions[i % 10], -1.0, 1.0).astype(float)
        # Local feedback: pause for closure, moderate motion while holding.
        close = bool(u[-1] > 0)
        gap = float(np.diff(raw["robot0_gripper_qpos"])[0] * -1)
        if method == "guard" and close and not was_closed:
            holds += 1
            for _ in range(4):
                raw, _, done, _ = env.step(np.array([0.0] * 6 + [1.0]))
                ticks += 1
                if done or ticks >= LIMIT:
                    break
            if done or ticks >= LIMIT:
                break
        if method == "guard" and close and gap > 0.007:
            u[:3] *= min(1.0, 0.55 / max(1.0e-5, np.linalg.norm(u[:3])))
        was_closed = close
        v = adjust(u, last, rule)
        moved = servo(v, last, key)
        if method == "delay":
            queue.append(moved)
            moved = queue.pop(0)
        last = v.copy()
        if init == 1 and i % 5 == 0:
            imgs.append(cv2.resize(raw["agentview_image"][::-1, ::-1], (160, 160)))
        pos = raw["robot0_eef_pos"].copy()
        raw, _, done, _ = env.step(moved.copy())
        ticks += 1
        if memory is not None and i < 24:
            records.append((v.copy(), float(raw["robot0_eef_pos"][0] - pos[0])))
        trace.append([*pos, gap, *u, *v, *raw["robot0_eef_pos"]])
        if done or ticks >= LIMIT:
            break
    period = time.perf_counter() - start
    tag = f"{prefix}-{case}-{init}-{key}-{method}"
    np.savez_compressed(
        ROOT / (tag + ".npz"),
        trace=np.asarray(trace),
        frames=np.asarray(imgs, dtype=np.uint8),
    )
    return dict(
        **selection,
        tag=tag,
        model=net.name,
        params=net.nparams,
        task=task,
        case=case,
        init=init,
        key=key,
        method=method,
        level=level,
        rule=rule,
        ok=bool(done),
        ticks=ticks,
        holds=holds,
        seconds=period,
        chunk_seconds=times,
        initial=before,
        numeric=numeric,
        peakGB=torch.cuda.max_memory_allocated() / 1.0e9,
    )


def study(name, part, stage):
    net = Frozen(name)
    prefix = f"{name}-{stage}-{part}"
    path = ROOT / (prefix + ".jsonl")
    saved = (
        {r["tag"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    library = json.loads(
        (
            ROOT / ("fits.json" if stage in ("model", "paired") else "search.json")
        ).read_text()
    )["library"]
    for case in range(int(part), len(TASKS), 2):
        suite, idx = TASKS[case]
        for level in (
            ["ordinary", "contact"]
            if stage in ("main", "paired") and case != 3
            else ["ordinary"]
        ):
            scene_data = scene(suite, idx)
            env = scene_data[0]
            changed = stress(env, level)
            print("world", suite, idx, level, changed)
            for init in (1, 2, 3):
                key = "ABCD"[(case + init - 1) % 4]
                methods = ["none", "search", "linear"]
                if stage == "paired":
                    methods += ["qwen4", "qwen27"]
                if stage == "model":
                    methods = ["qwen4", "qwen27"]
                if level == "contact":
                    requests = [("factory", "contact"), ("factory", "guard")]
                else:
                    requests = (
                        [("factory", "original")] if stage in ("main", "paired") else []
                    ) + [(key, m) for m in methods]
                recorded = []
                for k, method in requests:
                    tag = f"{prefix}-{case}-{init}-{k}-{method}"
                    rule = {} if k == "factory" else library[k][method]["rule"]
                    if k != "factory" and rule in recorded:
                        continue
                    if k != "factory":
                        recorded.append(rule)
                    if tag in saved:
                        continue
                    if stage == "model" and any(
                        rule == library[k][other]["rule"]
                        for other in ["none", "linear", "search"]
                        + (["qwen4"] if method == "qwen27" else [])
                    ):
                        continue
                    r = play(
                        net, scene_data, init, case, k, method, rule, level, prefix
                    )
                    r["mass_before"] = changed
                    print(
                        tag,
                        r["ok"],
                        r["ticks"],
                        round(r["seconds"], 3),
                        r["initial"][:8],
                    )
                    with path.open("a") as f:
                        print(json.dumps(r), file=f)
            env.close()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        pilot(sys.argv[1])
    else:
        study(*sys.argv[1:])
