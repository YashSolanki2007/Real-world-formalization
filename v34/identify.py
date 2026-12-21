"""Closed-loop actuator identification using only end effector displacements."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("results/v34")
# These transformations belong to the test apparatus, never the observer.
FAULTS = {
    "factory": (0.0, 0.0, 0.0),
    "A": (0.63, 0.0, 0.0),
    "B": (0.0, -0.75, 0.0),
    "C": (0.0, 0.0, 0.48),
    "D": (-0.48, 0.52, 0.31),
}


def servo(u, last, device):
    if device == "unseen":
        # A dead zone with a cross-axis step outside the search grammar.
        v = np.array(u, dtype=float)
        if abs(u[1]) > 0.15:
            v[0] += 0.35 * np.sign(u[1])
        return np.clip(v, -1, 1)
    cross, quadratic, lag = FAULTS[device]
    v = np.array(u, dtype=float)
    v[0] += cross * u[1] + quadratic * u[2] ** 2 + lag * (last[0] - u[0])
    return np.clip(v, -1, 1)


def excite(seed, n):
    rng = np.random.default_rng(seed)
    # Matched symmetric reversal pairs, no motions around the gripper axis.
    seq = rng.uniform(-0.51, 0.51, (n // 2, 3))
    seq = np.stack([seq, -seq], axis=1).reshape(n, 3)
    rng.shuffle(seq)
    return np.column_stack([seq, np.zeros((n, 3)), -np.ones(n)])


def collect(clean=False):
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = benchmark.get_benchmark_dict()["libero_object"]()
    env = ControlEnv(
        bddl_file_name=suite.get_task_bddl_file_path(0),
        use_camera_obs=False,
        has_offscreen_renderer=False,
        hard_reset=False,
    )
    init = suite.get_task_init_states(0)[45]
    rows = []
    for key in FAULTS:
        for sample, (seed, n) in enumerate([(409, 96), (717, 64)]):
            env.seed(34)
            env.reset()
            if clean:
                env.robots[0].gripper.current_action = np.zeros(
                    env.robots[0].gripper.dof
                )
            env.set_init_state(init)
            zero = np.array([0.0] * 6 + [-1.0])
            for _ in range(15):
                obs, *_ = env.step(zero.copy())
            last = zero.copy()
            for i, u in enumerate(excite(seed, n)):
                obs2, _, done, _ = env.step(servo(u, last, key))
                rows.append(
                    dict(
                        key=key,
                        sample=sample,
                        tick=i,
                        command=u[:3].tolist(),
                        last=last[:3].tolist(),
                        pos=obs["robot0_eef_pos"].copy().tolist(),
                        after=obs2["robot0_eef_pos"].copy().tolist(),
                        touch=int(env.sim.data.ncon),
                    )
                )
                obs = obs2
                last = u.copy()
    env.close()
    (ROOT / ("clean_probes.json" if clean else "probes.json")).write_text(
        json.dumps(rows)
    )
    return rows


if __name__ == "__main__":
    collect()
