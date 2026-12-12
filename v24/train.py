"""Train and export a command-conditioned Go1 motor with Brax PPO."""

import argparse
from functools import partial
import json
from pathlib import Path
import pickle
from time import perf_counter

import jax
import numpy as np
from brax.training.agents.ppo import networks
from brax.training.agents.ppo import train
from mujoco_playground import wrapper
from mujoco_playground._src.locomotion.go1 import joystick


def environment(impl, core=False, tracking=False):
    config = joystick.default_config()
    config.impl = impl
    config.naconmax = 32768
    if core:
        config.command_config.a = [1.16, .30, 1.20]
        config.command_config.b = [.87, .14, .62]
    if tracking:
        config.reward_config.scales.tracking_lin_vel = 3.5
        config.reward_config.scales.tracking_ang_vel = 1.8
        config.reward_config.scales.pose = .22
    return joystick.Joystick(task="flat_terrain", config=config)


def architecture(width):
    return partial(networks.make_ppo_networks,
                   policy_hidden_layer_sizes=(width, width, width),
                   value_hidden_layer_sizes=(128, 128, 128),
                   policy_obs_key="state", value_obs_key="state")


def export(path, params):
    normalizer, actor, _ = params
    # The tree is generated locally by Brax, then read back only from trusted run outputs.
    with path.open("wb") as stream:
        pickle.dump(jax.device_get((normalizer, actor)), stream)


def run(args):
    if args.require_gpu and not any(d.platform in ("gpu", "cuda") for d in jax.devices()):
        raise RuntimeError(f"Expected GPU acceleration, found {jax.devices()}.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kind == "motor":
        env = environment(args.impl, args.core, args.tracking)
    else:
        from v24.goals import GoalEnv
        env = GoalEnv(environment(args.impl), args.kind, args.motor, args.motor_width)
    model = env.mj_model
    if model.nu != 12 or model.nq != 19 or model.nv != 18:
        raise ValueError("Unexpected Unitree Go1 model dimensions.")
    print("devices", jax.devices(), "physics", env.mjx_model.impl, "observation", env.observation_size, flush=True)
    trace, start = [], perf_counter()
    tracker = None
    if args.wandb:
        import wandb
        tracker = wandb.init(project="v24-go1-blueprints", mode="offline", dir=str(args.out),
                             config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})

    def progress(step, metrics):
        result = {key: float(np.asarray(value).mean()) for key, value in metrics.items() if np.asarray(value).size}
        row = {"steps": int(step), "seconds": perf_counter()-start, **result}
        trace.append(row)
        (args.out / "training.json").write_text(json.dumps(trace, indent=2)+"\n")
        if tracker is not None:
            tracker.log(row, step=int(step))
        print("progress", row["steps"], {key: round(value, 4) for key, value in result.items()
                                        if key.startswith("eval/episode_reward") or key.endswith("sps")}, flush=True)

    def milestone(step, _, params):
        export(args.out / f"actor-{int(step)}.pkl", params)

    resume = None
    if args.warm:
        with args.warm.open("rb") as stream:
            normalizer, policy = pickle.load(stream)
        resume = (normalizer, policy, None)
    try:
        _, params, _ = train.train(
            environment=env, wrap_env_fn=wrapper.wrap_for_brax_training,
            num_timesteps=args.steps, num_evals=args.evals, episode_length=args.episode,
            num_envs=args.envs, num_eval_envs=min(64, args.envs), batch_size=args.batch,
            num_minibatches=args.minibatches, num_updates_per_batch=4, unroll_length=20,
            action_repeat=1, discounting=.97, learning_rate=args.lr, entropy_cost=.004,
            max_grad_norm=1., normalize_observations=True, seed=args.seed,
            network_factory=architecture(args.width), progress_fn=progress, policy_params_fn=milestone,
            run_evals=True, restore_params=resume, restore_value_fn=False,
        )
        export(args.out / "actor.pkl", params)
        leaves = jax.tree.leaves(params[1])
        metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        metadata.update(parameters=sum(np.asarray(x).size for x in leaves), actual_steps=trace[-1]["steps"],
                        wall_seconds=perf_counter()-start, devices=[str(x) for x in jax.devices()])
        (args.out / "run.json").write_text(json.dumps(metadata, indent=2)+"\n")
    finally:
        if tracker is not None:
            tracker.finish()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--kind", choices=("motor", "instructor", "direct"), default="motor")
    cli.add_argument("--motor", type=Path)
    cli.add_argument("--motor-width", type=int, default=128)
    cli.add_argument("--impl", choices=("jax", "warp"), default="jax")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--steps", type=int, default=30_000_000)
    cli.add_argument("--envs", type=int, default=4096)
    cli.add_argument("--batch", type=int, default=256)
    cli.add_argument("--minibatches", type=int, default=16)
    cli.add_argument("--episode", type=int, default=500)
    cli.add_argument("--evals", type=int, default=5)
    cli.add_argument("--warm", type=Path, help="Import weights and normalization from a trusted V24 PPO export")
    cli.add_argument("--core", action="store_true", help="Use the narrower command curriculum for the core V24 skills")
    cli.add_argument("--tracking", action="store_true", help="Increase velocity tracking weight during motor training")
    cli.add_argument("--lr", type=float, default=.0003)
    cli.add_argument("--wandb", action="store_true")
    cli.add_argument("--require-gpu", action="store_true")
    args = cli.parse_args()
    if args.kind == "instructor" and args.motor is None:
        cli.error("--motor is required for instructor training")
    run(args)


if __name__ == "__main__":
    main()
