"""Independent commissioning movements performed in the LIBERO calibration scene."""

import numpy as np

from .world import ROOT, Plant, schedule


def commands(seed, n):
    rng = np.random.default_rng(seed)
    # Independent excitation with local reversals to limit drift.
    blocks = []
    for _ in range(n // 8):
        a = rng.uniform([-0.39, -0.68, -0.48], [0.39, 0.68, 0.48], (4, 3))
        blocks.extend(rng.permutation(np.vstack([a, -a])))
    return np.column_stack((blocks, np.zeros((n, 3)), -np.ones(n)))


def init():
    global env, state
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    b = benchmark.get_benchmark_dict()["libero_object"]()
    env = ControlEnv(
        bddl_file_name=b.get_task_bddl_file_path(0),
        use_camera_obs=False,
        has_offscreen_renderer=False,
        hard_reset=False,
    )
    state = b.get_task_init_states(0)[45]


def collect(s):
    raw = []
    for j, n in enumerate([24, 64, 32, 40]):
        plant = Plant(s)
        env.seed(35)
        env.reset()
        env.robots[0].gripper.current_action = np.zeros(env.robots[0].gripper.dof)
        env.set_init_state(state)
        for _ in range(15):
            obs, *_ = env.step([0.0] * 6 + [-1.0])
        for t, u in enumerate(commands(s["seed"] + j, n)):
            x = obs["robot0_eef_pos"][0]
            obs, *_ = env.step(plant.apply(u, t))
            raw.append([*u[:3], float(obs["robot0_eef_pos"][0] - x) * 1000])
    return np.array(raw)


if __name__ == "__main__":
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(5, initializer=init) as pool:
        rows = []
        for a in pool.imap(collect, schedule()):
            rows.append(a)
            if len(rows) % 12 == 0:
                print(len(rows), flush=True)
                np.savez_compressed(ROOT / "probes.npz", probes=np.array(rows))
