"""Native MuJoCo frozen-policy skill gates, compositions and paired edits."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from v24.actors import actor, counts
from v24.dsl import Skill, compile_program
from v24.geometry import command, goal_features, relative, wrap
from v24.native import DT, Simulator
from v24.runtime import Runtime


@dataclass
class Trial:
    source: str
    points: dict
    script: tuple
    seed: int
    yaw: float
    group: str
    edit_at: int = -1
    edit_source: str = ""
    edit_script: tuple = ()


def course(seed, length, split, reverse=False):
    rng = np.random.default_rng(seed)
    yaw = float(rng.uniform(-math.pi, math.pi))
    body = np.array([0., 0.])
    labels, points, script = [], {}, []
    for index in range(length):
        mode = ("Move", "Turn", "Stand")[index%3] if split == "familiar" else (
            ("Move", "Stand", "Turn", "Move", "Face", "Stand", "Turn")[index%7])
        if mode in ("Move", "Face"):
            target = f"P{index}"
            back = reverse and mode == "Move"
            delta = yaw + (math.pi if back else 0.) + rng.uniform(-.45, .45)
            step = rng.uniform(.75, 1.32) if split != "layout" else rng.uniform(1.35, 2.05)
            xy = body + step*np.array((math.cos(delta), math.sin(delta)))
            points[target] = xy.tolist()
            speed = -.42 if back else round(float(rng.uniform(.93, 1.10)),4) if split == "numeric_ood" else 0.
            labels.append(f"{mode}({target}{', '+f'{speed:.4f}' if speed else ''})")
            script.append((mode, target, speed if mode == "Move" else 0.))
            if mode == "Move":
                body = xy
            yaw = delta
        elif mode == "Turn":
            rad = float(rng.uniform(.60, 1.6))*float(rng.choice((-1, 1)))
            labels.append(f"Turn({math.degrees(rad):.5f})")
            script.append((mode, math.radians(round(math.degrees(rad),5)), 0.))
            yaw = float(wrap(yaw+rad))
        else:
            duration = round(float(rng.uniform(.40, .93)),4) if split != "numeric_ood" else 1.6
            labels.append(f"Stand({duration:.4f})")
            script.append((mode, duration, 0.))
    return Trial(f"Sequence({', '.join(labels)})", points, tuple(script), seed,
                 float(np.random.default_rng(seed).uniform(-math.pi, math.pi)), split)


def gate_trials(seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        yaw = float(rng.uniform(-math.pi, math.pi))
        point = [1.35*math.cos(yaw+.25), 1.35*math.sin(yaw+.25)]
        angle = float(rng.uniform(.55, 2.5))*float(rng.choice((-1, 1)))
        yield Trial("Move(A,0.65)", {"A": point}, (("Move", "A", .65),), seed+4*i, yaw, "move")
        yield Trial(f"Turn({math.degrees(angle):.5f})", {}, (("Turn", angle, 0.),), seed+4*i+1, yaw, "turn")
        yield Trial("Stand(1.5)", {}, (("Stand", 1.5, 0.),), seed+4*i+2, yaw, "stand")
        yield course(seed+4*i+3, 4, "familiar")


def transition_trials(seed, count, first, second):
    for i in range(count):
        rng = np.random.default_rng(seed+i)
        yaw = start = float(rng.uniform(-math.pi, math.pi))
        body = np.zeros(2)
        points, terms, expected = {}, [], []
        for k, name in enumerate((first,second)):
            if name == "Move":
                target = f"A{k}"
                direction = yaw+float(rng.uniform(-.36,.36))
                body += rng.uniform(.75,1.45)*np.array([math.cos(direction), math.sin(direction)])
                points[target] = body.tolist()
                terms.append(f"Move({target})")
                expected.append((name,target,0.))
                yaw = direction
            elif name == "Turn":
                deg = float(rng.choice((-1,1)))*float(rng.uniform(36.,100.))
                angle = math.radians(round(deg,5))
                terms.append(f"Turn({deg:.5f})")
                expected.append((name,angle,0.))
                yaw += angle
            else:
                terms.append("Stand(0.65)")
                expected.append((name,.65,0.))
        yield Trial(f"Sequence({', '.join(terms)})",points,tuple(expected),seed+i,start,f"{first}>{second}")


def structural(seed):
    point = (1., .2)
    return Trial("let goal = A; If(IsStanding(), Sequence(Move(goal), Repeat(3, Stand(0.35))), Sequence(Stand(0.35), Move(goal), Repeat(2, Stand(0.35))))",
                 {"A": point}, (("Move", "A", 0.), ("Stand", .35, 0.), ("Stand", .35, 0.), ("Stand", .35, 0.)), seed, 0., "structural")


def paired_edits(seed):
    shared = {"A": [1.45, .1], "B": [1.28, .82], "C": [1.92, .82]}
    sources = (
        ("Move(A)", "Move(B)", (("Move", "A", 0.),), (("Move", "B", 0.),)),
        ("Move(A,0.4)", "Move(A,0.8)", (("Move", "A", .4),), (("Move", "A", .8),)),
        ("Turn(90)", "Turn(180)", (("Turn", math.pi/2, 0.),), (("Turn", math.pi, 0.),)),
        ("Sequence(Move(A),Stand(0.5))", "Sequence(Move(A),Face(B),Move(B),Stand(0.5))",
         (("Move", "A", 0.), ("Stand", .5, 0.)), (("Move", "A", 0.), ("Face", "B", 0.), ("Move", "B", 0.), ("Stand", .5, 0.))),
    )
    for i, (a, b, sa, sb) in enumerate(sources):
        yield Trial(a, shared, sa, seed+i, 0., f"pair_{i}_a")
        yield Trial(b, shared, sb, seed+i, 0., f"pair_{i}_b")
    for i, item in enumerate(((sources[0][0], "Move(B)", sources[0][2], sources[0][3]),
                              (sources[1][0], "Move(A,0.8)", sources[1][2], sources[1][3]),
                              (sources[3][0], "Sequence(Move(B),Move(C),Stand(0.5))", sources[3][2],
                               (("Move", "B", 0.), ("Move", "C", 0.), ("Stand", .5, 0.))))):
        a, b, sa, sb = item
        yield Trial(a, shared, sa, seed+20+i, 0., f"live_{i}_a")
        yield Trial(a, shared, sa, seed+20+i, 0., f"live_{i}_b", 34, b, sb)


def score(trial, runtime):
    desired = trial.edit_script if trial.edit_at > 0 else trial.script
    actual = runtime.completed
    count = 0
    for requested, finished in zip(desired, actual):
        name, value, _ = requested
        observed, duration, final, _, _, _, initial = finished
        if name != observed:
            break
        if name == "Move" and np.linalg.norm(np.asarray(final[:2])-trial.points[value]) > .21:
            break
        if name == "Face":
            delta = np.asarray(trial.points[value])-final[:2]
            if abs(float(wrap(math.atan2(delta[1], delta[0])-final[2]))) > .25:
                break
        if name == "Turn" and abs(float(wrap(final[2]-initial[2]-value))) > .20:
            break
        if name == "Stand" and duration*DT+.001 < value:
            break
        count += 1
    return count == len(desired) and len(actual) == count and runtime.status == "finished", count, len(desired)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path is not None else None


def run_batch(sim, trials, method, motor, instructor=None, direct=None, film=False, residual_gain=1.):
    batch = len(trials)
    data = [sim.new(t.seed, t.yaw) for t in trials]
    def authored(trial, replacement=False):
        script = trial.edit_script if replacement else trial.script
        source = trial.edit_source if replacement else trial.source
        return tuple(Skill(*s) for s in script) if method == "G" else compile_program(source, trial.points)
    machines = [Runtime(authored(t), t.points) for t in trials]
    previous = np.zeros((batch, 12), dtype=np.float32)
    last = np.zeros_like(previous)
    travelled = np.zeros(batch)
    stats = np.zeros((batch, 9))
    applied = set()
    logs = []
    control_seconds = runtime_seconds = simulation_seconds = 0.
    for tick in range(8200):
        samples = [sim.sense(d, p) for d, p in zip(data, previous)]
        stamp = perf_counter()
        for index, (trial, runtime) in enumerate(zip(trials, machines)):
            if tick == trial.edit_at and runtime.status == "running":
                runtime.replace(authored(trial, True), trial.points)
                applied.add(index)
        requests = [machine.update(sample) for machine, sample in zip(machines, samples)]
        runtime_seconds += perf_counter()-stamp
        running = [i for i, req in enumerate(requests) if req is not None]
        if not running:
            break
        physical = np.stack([s.proprio for s in samples])
        positions = np.stack([s.pose for s in samples])
        targets = np.stack([req.goal if req else s.pose for req, s in zip(requests, samples)])
        errors = relative(positions, targets).astype(np.float32)
        skills = np.asarray([req.skill if req else 2 for req in requests], dtype=np.int32)
        speed = np.asarray([req.speed if req else 0. for req in requests], dtype=np.float32)
        stamp = perf_counter()
        residual = residual_gain * np.asarray(instructor(goal_features(physical, errors, skills, speed))) if instructor else None
        desired = command(errors, skills, speed, residual).astype(np.float32)
        if direct:
            actions = np.asarray(direct(goal_features(physical, errors, skills, speed)))
        else:
            actions = np.asarray(motor(np.concatenate((physical, desired), axis=1)))
        control_seconds += perf_counter()-stamp
        stamp = perf_counter()
        for i in running:
            p = samples[i]
            sim.step(data[i], actions[i])
            travelled[i] += np.linalg.norm(data[i].qpos[:2]-p.pose[:2])
            command_err = abs(p.proprio[0]-desired[i, 0])
            cruise = skills[i] == 0 and np.linalg.norm(errors[i, :2]) > .56 and machines[i].age > 14
            stats[i] += (1., command_err, abs(p.proprio[5]-desired[i, 2]), p.power*DT,
                         float(np.abs(actions[i]).mean()), p.up, np.sum(p.feet), float(cruise), p.proprio[0]*cruise)
        simulation_seconds += perf_counter()-stamp
        previous, last = last, actions
        if film and requests[0] is not None and tick % 3 == 0:
            logs.append({"qpos": data[0].qpos.tolist(), "program": trials[0].edit_source if 0 <= trials[0].edit_at <= tick else trials[0].source,
                         "skill": machines[0].active.name, "command": desired[0].tolist(), "proprio": samples[0].proprio[:6].tolist(),
                         "action": actions[0].tolist(), "feet": samples[0].feet.tolist(), "tick": tick})
    rows = []
    for index, (trial, machine, row, distance) in enumerate(zip(trials, machines, stats, travelled)):
        success, passed, total = score(trial, machine)
        if trial.edit_at >= 0 and index not in applied:
            success = False
        ticks, speed_error, yaw_error, energy, action_norm, up, contacts, cruise_ticks, cruise_speed = row
        n = max(ticks, 1.)
        rows.append({"group": trial.group, "seed": trial.seed, "success": success, "skills": total, "passed": passed,
                     "status": machine.status if machine.status != "running" else "course_timeout",
                     "duration": DT*ticks, "distance": float(distance), "speed_mae": speed_error/n, "yaw_rate_mae": yaw_error/n,
                     "energy_proxy": energy, "mean_action_magnitude": action_norm/n, "mean_upvector": up/n,
                     "mean_feet_on_ground": contacts/n, "completions": machine.completed, "program": trial.source,
                     "edited_program": trial.edit_source, "edit_tick": trial.edit_at if index in applied else None,
                     "cruise_speed": cruise_speed/cruise_ticks if cruise_ticks else None, "expectations": list(trial.edit_script or trial.script)})
    return rows, logs, {"inference_seconds": control_seconds, "runtime_seconds": runtime_seconds,
                         "simulation_seconds": simulation_seconds, "control_ticks": float(stats[:, 0].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motor", type=Path)
    parser.add_argument("--instructor", type=Path)
    parser.add_argument("--direct", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--instructor-width", type=int, default=32)
    parser.add_argument("--direct-width", type=int, default=144)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--method", choices=("C", "D", "E", "G"), default="D")
    parser.add_argument("--stage", choices=("gate", "transition", "course"), default="gate")
    parser.add_argument("--residual-gain", type=float, default=1.)
    parser.add_argument("--gate", type=Path, help="Independent threshold results for the exact frozen actor(s)")
    parser.add_argument("--terrain", default="flat_terrain")
    args = parser.parse_args()
    baseline = args.stage == "gate"
    pths = [args.motor, args.instructor, args.direct]
    before = list(map(checksum, pths))
    if args.method in ("E", "G") and args.instructor is None or args.method == "C" and args.direct is None:
        parser.error("The selected method requires a matching checkpoint.")
    if args.method != "C" and args.motor is None:
        parser.error("--motor is required for a staged controller.")
    if not baseline:
        if args.gate is None:
            parser.error("Long courses require an independent skill-gate receipt.")
        receipt = json.loads(args.gate.read_text())
        if (receipt["stage"] != "gate" or receipt["hashes_after"] != before
                or receipt.get("residual_gain", 1.) != args.residual_gain):
            parser.error("The gate must certify these exact checkpoints.")
        for group, threshold in (("move", .95), ("turn", .95), ("stand", .95), ("familiar", .90)):
            scores = [r["success"] for r in receipt["results"] if r["group"] == group]
            if not scores or sum(scores)/len(scores) < threshold:
                parser.error(f"The {group} gate did not reach {threshold:.0%}.")
    sim = Simulator(args.terrain)
    policy = None if args.motor is None else jax.jit(jax.vmap(actor(args.motor, args.width, 48, 12)))
    instructor = None if args.instructor is None else jax.jit(jax.vmap(actor(args.instructor, args.instructor_width, 52, 2)))
    direct = None if args.direct is None else jax.jit(jax.vmap(actor(args.direct, args.direct_width, 52, 12)))
    if baseline:
        groups = [list(gate_trials(221_000+args.seed*1000, args.count))]
    elif args.stage == "transition":
        kinds = ("Move", "Turn", "Stand")
        groups = [list(transition_trials(460_000+args.seed*1000+120*i+40*j,args.count,a,b))
                  for i,a in enumerate(kinds) for j,b in enumerate(kinds)]
    else:
        groups = [[course(730_000+args.seed*10_000+size*300+i, size, "composition") for i in range(args.count)]
                  for size in (1, 2, 4, 6, 8, 10, 15, 20)]
        groups.extend(([course(615_000+args.seed*100+mix*30+i, 4, mode, reverse=mode=="reverse")
                        for i in range(args.count)] for mix, mode in enumerate(("familiar", "numeric_ood", "layout", "reverse"))))
        groups.append([structural(8_760+args.seed*100+i) for i in range(args.count)])
        groups.append(list(paired_edits(820_000+args.seed*100)))
    results, timings, films = [], [], {}
    for group in groups:
        rows, frames, costs = run_batch(sim, group, args.method, policy, instructor, direct, film=True,
                                        residual_gain=args.residual_gain)
        results.extend(rows)
        timings.append(costs)
        films[f"{group[0].group}-{len(group[0].script)}"] = frames
        print(group[0].group, len(group[0].script), sum(row["success"] for row in rows), "/", len(rows), flush=True)
    if before != list(map(checksum, pths)):
        raise RuntimeError("Frozen weights changed during evaluation.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    params = {"method": args.method, "terrain": args.terrain, "seed": args.seed, "stage": args.stage,
              "hashes_before": before, "hashes_after": before, "results": results, "timings": timings,
              "parameter_counts": [counts(path) for path in pths], "residual_gain": args.residual_gain}
    args.out.write_text(json.dumps(params, indent=2)+"\n")
    args.out.with_suffix(".replay.json").write_text(json.dumps(films, separators=(",", ":")))


if __name__ == "__main__":
    main()
