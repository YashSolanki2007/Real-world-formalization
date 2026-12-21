"""Blind retrieval on new commissioning trajectories and gain changes."""

import json

import numpy as np

from .discover import BASE, adjust, feature, lag
from .identify import FAULTS, ROOT, excite


def retrieve(records, library, fir, method="search"):
    # records are a list of (sent command, actual displacement).
    xs = np.array([u[:3] for u, _ in records])
    x = np.column_stack((xs, np.vstack((np.zeros(3), xs[:-1]))))
    d = dict(zip(BASE, x.T))
    y = np.array([r for _, r in records]) * 1000
    target = y - (lag(xs[:, 0]) @ fir) * 1000
    scores = {}
    for name, rule in [
        ("factory", {}),
        *((key, vals[method]["rule"]) for key, vals in library.items()),
    ]:
        predictions = np.zeros(len(xs))
        for term, w in rule.items():
            predictions += w * ((lag(feature(term, d)) @ fir) * 1000)
        scores[name] = (
            float(np.sqrt(np.mean((target - predictions) ** 2))) + len(rule) * 0.035
        )
    winner = min(scores, key=scores.get)
    return winner, scores


def test():
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = benchmark.get_benchmark_dict()["libero_object"]()
    env = ControlEnv(
        bddl_file_name=suite.get_task_bddl_file_path(7),
        use_camera_obs=False,
        has_offscreen_renderer=False,
        hard_reset=False,
    )
    init = suite.get_task_init_states(7)
    info = json.loads((ROOT / "search.json").read_text())
    bank = info["library"]
    zero = np.array([0.0] * 6 + [-1.0])

    def probe(state, u, key, scale, rule):
        env.seed(41)
        env.reset()
        env.robots[0].gripper.current_action = np.zeros(env.robots[0].gripper.dof)
        env.set_init_state(state)
        for _ in range(15):
            obs, *_ = env.step(zero.copy())
        last = zero.copy()
        records = []
        for v in u:
            b = adjust(v, last, rule)
            a = b.copy()
            cross, square, memory = FAULTS[key]
            a[0] += scale * (
                cross * b[1] + square * b[2] ** 2 + memory * (last[0] - b[0])
            )
            nxt, *_ = env.step(a.clip(-1, 1))
            records.append(
                (v.copy(), float(nxt["robot0_eef_pos"][0] - obs["robot0_eef_pos"][0]))
            )
            last = b
            obs = nxt
        return records

    rows = []
    for i in range(6):
        scale = [0.65, 0.8, 0.95, 1.0, 1.1, 1.2][i]
        state = init[21 + i]
        query = excite(4510 + i, 24)
        future = excite(7710 + i, 32)
        ref = probe(state, future, "factory", 1.0, {})
        target = np.array([x for _, x in ref])
        for key in FAULTS:
            trace = probe(state, query, key, scale, {})
            name, scores = retrieve(trace, bank, np.array(info["fir"]))
            metrics = {}
            cache = {}
            for label, selection in [
                ("nominal", "factory"),
                ("retrieval", name),
                ("oracle_id", key),
                ("last_updated", "D"),
            ]:
                rule = (
                    bank[selection]["search"]["rule"] if selection != "factory" else {}
                )
                if selection not in cache:
                    result = probe(state, future, key, scale, rule)
                    actual = np.array([x for _, x in result])
                    cache[selection] = float(
                        np.mean(((actual - target) * 1000) ** 2) ** 0.5
                    )
                metrics[label] = cache[selection]
            rows.append(
                dict(
                    index=i,
                    scale=scale,
                    actual=key,
                    selected=name,
                    scores=scores,
                    rmse_mm=metrics,
                    observations=[[u[:3].tolist(), dx] for u, dx in trace],
                )
            )
            print(i, key, name, metrics, flush=True)
    env.close()
    (ROOT / "memory.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    test()
