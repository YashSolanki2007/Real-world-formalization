"""Distil a public Go1 joystick teacher using physical primitive rollouts."""

import argparse
import json
from pathlib import Path
import pickle
from time import perf_counter

from brax.training.acme import running_statistics
import jax
import jax.numpy as jp
import numpy as np
import optax

from v24.actors import actor, network
from v24.geometry import command, goal_features, relative, wrap
from v24.native import Simulator


def collect(path, teacher_path, *, kind, seed, batches=5, size=64, steps=260, dwell=65,
            behavior=None, behavior_width=136):
    start = perf_counter()
    teacher = jax.jit(jax.vmap(actor(teacher_path, 128, 48, 12)))
    student = jax.jit(jax.vmap(actor(behavior, behavior_width, 52 if kind == "direct" else 48, 12))) if behavior else None
    rng = np.random.default_rng(seed)
    sim = Simulator()
    inputs, outputs = [], []
    for _ in range(batches):
        data = [sim.new(int(value)) for value in rng.integers(1_300_000, 2_100_000, size=size)]
        prev = last = np.zeros((size, 12), np.float32)
        for tick in range(steps):
            obs = [sim.sense(d, a) for d, a in zip(data, prev)]
            phys = np.stack([o.proprio for o in obs])
            pose = np.stack([o.pose for o in obs])
            done = np.asarray([o.fallen for o in obs])
            if tick % dwell == 0:
                skill = rng.choice(3, size=size, p=[.32, .53, .15] if student else [.64, .23, .13])
                speed = rng.choice([0., .4, .7, .95, -.4], size=size)
                delta = rng.uniform(-1.1, 1.1, size)+pose[:,2]+np.pi*(speed<0)
                distance = rng.uniform(.36, 1.62, size)
                target = pose.copy()
                target[:,0] += distance*np.cos(delta)*(skill==0)
                target[:,1] += distance*np.sin(delta)*(skill==0)
                target[:,2] = wrap(target[:,2]+rng.uniform(-2.9, 2.9, size))
            e = relative(pose, target).astype(np.float32)
            terms = command(e, skill, speed).astype(np.float32)
            if kind == "motor":
                inputs_raw = np.concatenate((phys, terms), axis=1)
            else:
                inputs_raw = goal_features(phys, e, skill, speed).astype(np.float32)
            action = np.asarray(teacher(np.concatenate((phys, terms), axis=1)))
            inputs.append(inputs_raw[~done])
            outputs.append(action[~done])
            if student is not None:
                prediction = np.asarray(student(inputs_raw))
                learner_rows = rng.random(size) < .80
                action = np.where(learner_rows[:,None], prediction, action)
            for i, d in enumerate(data):
                if done[i]:
                    data[i] = sim.new(int(rng.integers(1_300_000, 2_100_000)))
                    target[i] = sim.sense(data[i], np.zeros(12)).pose
                else:
                    sim.step(d, action[i])
            prev, last = last, action
    x, y = np.concatenate(inputs), np.concatenate(outputs)
    np.savez_compressed(path, x=x, y=y, attempted_interactions=batches*size*steps, seconds=perf_counter()-start)


def fit(path, out, seed, width, updates, extra=None, warm=None):
    receipt = np.load(path)
    interactions = int(receipt["attempted_interactions"])
    x, y = jp.asarray(receipt["x"]), jp.asarray(receipt["y"])
    if extra is not None:
        other = np.load(extra)
        x,y = jp.concatenate((other["x"],x)), jp.concatenate((other["y"],y))
        interactions += int(other["attempted_interactions"])
    key = jax.random.PRNGKey(seed)
    params = network(width, x.shape[1], 12)
    nobs = {"state": jax.ShapeDtypeStruct((x.shape[1],), np.float32)}
    normalization = running_statistics.update(running_statistics.init_state(nobs), {"state": x[:-2500]})
    policy = params.policy_network.init(key)
    if warm is not None:
        with warm.open("rb") as stream:
            normalization, policy = pickle.load(stream)
    optimizer = optax.adam(8e-4)
    state = optimizer.init(policy)
    train = len(x)-2500
    trace = []
    start = perf_counter()

    def loss(p, xs, ys):
        prediction = params.policy_network.apply(normalization, p, {"state": xs})
        return jp.mean((jp.tanh(prediction[:, :12])-ys)**2)

    @jax.jit
    def iteration(weights, opt, k):
        ix = jax.random.randint(k, (512,), 0, train)
        value, grad = jax.value_and_grad(loss)(weights, x[ix], y[ix])
        delta, opt = optimizer.update(grad, opt, weights)
        return optax.apply_updates(weights, delta), opt, value

    validation = jax.jit(loss)
    for i in range(updates):
        key, k = jax.random.split(key)
        policy, state, value = iteration(policy, state, k)
        if i in (99, 299, 599, 999, updates-1):
            trace.append({"step": i+1, "validation_mse": float(validation(policy, x[-2500:], y[-2500:]))})
            print(trace[-1], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    with (out/"actor.pkl").open("wb") as stream:
        pickle.dump(jax.device_get((normalization, policy)), stream)
    params_count = sum(v.size for v in jax.tree.leaves(policy))
    (out/"run.json").write_text(json.dumps({"parameters": params_count, "width": width, "seed": seed,
                                           "samples": len(x), "optimizer_seconds": perf_counter()-start,
                                           "simulator_interactions": interactions,
                                           "trace": trace}, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=("motor", "direct"), default="motor")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--updates", type=int, default=1300)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--dwell", type=int, default=65)
    parser.add_argument("--behavior", type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--warm", type=Path)
    args = parser.parse_args()
    if not args.data.exists():
        if args.teacher is None:
            parser.error("The teacher is required to generate the dataset.")
        args.data.parent.mkdir(parents=True, exist_ok=True)
        collect(args.data, args.teacher, kind=args.kind, seed=args.seed, batches=args.batches,
                steps=args.steps, dwell=args.dwell, behavior=args.behavior, behavior_width=args.width)
    fit(args.data, args.out, args.seed, args.width, args.updates, extra=args.extra, warm=args.warm)


if __name__ == "__main__":
    main()
