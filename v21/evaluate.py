"""Independent evaluation, blueprint edits, frozen hashes and physical diagnostics."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from v5.artifacts import Artifacts
from v21.baselines import LearnedSelector, TaskPolicy, neural_roll
from v21.dsl import compile_program
from v21.environment import DT, SKILLS
from v21.models import COMMAND_DIM, GOAL_DIM, SkillNetwork, executor_teacher, instructor_teacher
from v21.rollout import roll
from v21.runtime import Machine, distance
from v21.static_code import PythonMachine
from v21.tasks import EDITS, SEEDS, evaluate, suite

METHODS = ("A", "B", "C", "D", "E", "F", "G")
NAMES = {
    "A": "End-to-end neural", "B": "Neural hierarchy", "C": "Static Python + classical motor",
    "D": "DSL + classical instructor + neural motor", "E": "DSL + learned instructor and motor",
    "F": "DSL with learned target selection", "G": "DSL + classical control",
}
FILM_CASES = {"red", "blue", "nearest", "farthest", "red_a", "red_b", "two_place", "swap", "obstacle", "wind",
              "fixed_nested_two", "repeat_reds"}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count(model):
    return sum(p.numel() for p in model.parameters()) if model is not None else 0


def load(root, kind, seed, width, suffix=""):
    if kind in ("A", "B", "F"):
        network = TaskPolicy(kind)
        name = f"baseline-{kind}-{seed}"
    else:
        network = SkillNetwork(COMMAND_DIM if kind == "executor" else GOAL_DIM, width)
        name = f"{kind}-{width}-{seed}"
    path = root / (f"progress/{name}-{suffix}.pt" if suffix else f"checkpoints/{name}.pt")
    network.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return network.eval().requires_grad_(False), path


class Diagnostics:
    def __init__(self, n):
        self.errors = {skill: [[] for _ in range(n)] for skill in SKILLS}
        self.tracking = []
        self.commands = []

    def record(self, scenes, instructions, physical, geometry, skills, commands, actions, mask):
        if mask.any():
            teacher_command = instructor_teacher(physical, geometry, skills)
            teacher_action = executor_teacher(physical, commands, skills)
            self.tracking.append(float((actions[mask] - teacher_action[mask]).abs().mean()))
            self.commands.append(float((commands[mask] - teacher_command[mask]).abs().mean()))
        for index, (scene, instruction) in enumerate(zip(scenes, instructions)):
            if instruction is None:
                continue
            goal = (instruction.goal.x, instruction.goal.y)
            pos = scene.state[:2] if instruction.skill in ("Navigate", "Carry") else scene.tip
            self.errors[instruction.skill][index].append(distance(pos, goal))


def outcome(case, final, status, error, collisions, steps, targets, diagnostics=None, index=0):
    independent = evaluate(case, final)
    if case.name == "repeat_reds":
        grounded = set(targets) == set(case.targets)
    else:
        grounded = tuple(targets) == tuple(case.targets)
    values = {"case": case.name, "split": case.split, "program": case.program, **independent,
              "expected_targets": case.targets, "resolved_targets": targets, "grounding_correct": grounded,
              "runtime_status": status, "error": error, "collisions": collisions, "seconds": DT*steps,
              "initial_held": case.scene.held, "actual_held": final.held}
    if diagnostics is not None:
        values["last_skill_errors"] = {name: history[index][-1] for name, history in diagnostics.errors.items()
                                       if history[index]}
    return values


def run_one(method, width, seed, root, cases, *, film=False, checkpoints=None):
    executor, instructor, task_model = None, None, None
    used = []
    if method in ("B", "D", "E", "F"):
        executor, path = load(root, "executor", seed, width, checkpoints or "")
        used.append(path)
    if method in ("E", "F"):
        instructor, path = load(root, "instructor", seed, width, checkpoints or "")
        used.append(path)
    if method in ("A", "B", "F"):
        task_model, path = load(root, method, seed, width)
        used.append(path)
    pre = {path.name: checksum(path) for path in used}
    diagnostic = Diagnostics(len(cases))
    if method in ("A", "B"):
        initial, final, collisions, time, statuses, steps, targets = neural_roll(cases, task_model, method, executor)
        frames = {}
        rows = [outcome(case, state, status, None, hit, ticks, ids)
                for case, state, status, hit, ticks, ids in zip(cases, final, statuses, collisions, steps, targets)]
        if method == "A":
            for row in rows:
                row["grounding_correct"] = None
    else:
        learned = LearnedSelector(task_model) if method == "F" else None
        machines = [PythonMachine(case.name) if method == "C" else Machine(compile_program(case.program), selector=learned)
                    for case in cases]
        capture = tuple(i for i, c in enumerate(cases) if film and c.name in FILM_CASES)
        initial, final, collisions, time, frames, _ = roll(machines, [case.fixture for case in cases],
                                                          instructor=instructor, executor=executor,
                                                          capture=capture, collector=diagnostic.record)
        rows = []
        for i, (case, state, collision, machine) in enumerate(zip(cases, final, collisions, machines)):
            events = [value for _, event, value in machine.events if event == "ground"]
            result = outcome(case, state, machine.status, machine.error, collision, machine.steps, events, diagnostic, i)
            result["transitions"] = machine.events
            rows.append(result)
        time["executor_teacher_agreement_mae"] = mean(diagnostic.tracking) if diagnostic.tracking else None
        time["instructor_teacher_agreement_mae"] = mean(diagnostic.commands) if diagnostic.commands else None
    post = {path.name: checksum(path) for path in used}
    if pre != post:
        raise RuntimeError("Evaluation changed a checkpoint.")
    params = sum(count(model) for model in (executor, instructor, task_model))
    return {"method": method, "width": width, "seed": seed, "rows": rows, "parameters": params,
            "hash_before": pre, "hash_after": post, "timing": time}, frames


def encode_frames(cases, frames):
    return {cases[i].name: {"program": cases[i].program,
                             "frames": [{"scene": asdict(scene), "request": asdict(op) if op else None,
                                         "command": command, "motor": motor, "status": status, "predicate": predicate}
                                        for scene, op, command, motor, status, predicate in sequence]}
            for i, sequence in frames.items()}


def interventions(out, root, width, seed, cases):
    executor, a = load(root, "executor", seed, width)
    instructor, b = load(root, "instructor", seed, width)
    before = {p.name: checksum(p) for p in (a, b)}
    named = {case.name: case for case in cases}
    base, target = named["red"], named["blue"]
    if base.scene != target.scene:
        raise ValueError("Mid-execution intervention requires identical initial scenes.")
    m = [Machine(compile_program(base.program)), Machine(compile_program(base.program))]
    _, final, _, _, frames, applied = roll(m, [base.fixture, base.fixture], instructor=instructor, executor=executor,
                                         capture=(0, 1), replacements={1: lambda: Machine(compile_program(target.program))})
    store = Artifacts(out)
    replay = encode_frames([base, target], frames)
    edit_version = None
    for frame in replay[target.name]["frames"]:
        request = frame["request"]
        if edit_version is None and request is not None and request["target"] == target.held:
            edit_version = frame["scene"]["version"]
        frame["program"] = base.program if edit_version is None else target.program
    store.json("replays/live_edit.json", replay)
    if before != {p.name: checksum(p) for p in (a, b)}:
        raise RuntimeError("A live edit changed a checkpoint.")
    return {"edit_applied": 1 in applied, "edit_tick": edit_version, "original_success": evaluate(base, final[0])["success"],
            "edited_success": evaluate(target, final[1])["success"], "same_initial_scene": True}


def mean_ci(seeds):
    center = mean(seeds)
    rad = (4.303 * stdev(seeds) / len(seeds)**.5) if len(seeds) >= 2 else 0.
    return [center, max(0., center-rad), min(1., center+rad)]


def run(args):
    torch.set_num_threads(2)
    records, edits = [], []
    store = Artifacts(args.out)
    for width in args.widths:
        for seed in args.seeds:
            cases = suite(seed)
            selected = args.methods if width == args.widths[0] else ["E"]
            for method in selected:
                record, frames = run_one(method, width, seed, args.models, cases,
                                         film=args.film and method == "E" and width == args.widths[0] and seed == args.seeds[0])
                records.append(record)
                if frames:
                    store.json("replays/primary.json", encode_frames(cases, frames))
                print(method, width, seed, sum(case["success"] for case in record["rows"]), "/", len(cases), flush=True)
                if method == "E":
                    by_name = {row["case"]: row for row in record["rows"]}
                    by_case = {case.name: case for case in cases}
                    edits += [{"width": width, "seed": seed, "before": a, "after": b,
                               "paired_success": by_name[a]["success"] and by_name[b]["success"],
                               "same_initial_scene": by_case[a].scene == by_case[b].scene} for a, b in EDITS]
    live = interventions(args.out, args.models, args.widths[0], args.seeds[0], suite(args.seeds[0])) if args.film else None
    store.json("evaluation.json", {"runs": records, "edits": edits, "live_edit": live, "names": NAMES})


def diagnostics(args):
    from dataclasses import replace
    import json

    torch.set_num_threads(2)
    samples, templates = [], []
    seen_variants = {"red": "PickUp(Select(Red))", "blue": "PickUp(Select(Blue))",
                     "red_a": "Place(Select(Red),ZoneA)", "blue_b": "Place(Select(Blue),ZoneB)"}
    for width in args.widths:
        for seed in args.seeds:
            cases = suite(seed)
            with (args.models / f"training/executor-{width}-{seed}.json").open() as stream:
                receipt = json.load(stream)
            updates = receipt["updates"]
            for step in (updates // 10, updates // 2, updates):
                result, _ = run_one("E", width, seed, args.models, cases, checkpoints=str(step))
                samples.append({"updates_per_model": step, "samples_per_model": receipt["samples"] * step // updates,
                                "result": result})
            if width == args.widths[0]:
                with (args.models / f"training/baseline-A-{seed}.json").open() as stream:
                    seen = set(json.load(stream)["programs"])
                if seen & {case.program for case in cases}:
                    raise ValueError("Primary evaluation contains a training source string.")
                matched = [replace(case, program=seen_variants[case.name]) for case in cases if case.name in seen_variants]
                if any(case.program not in seen for case in matched):
                    raise ValueError("A familiar diagnostic template was absent from training.")
                for method in ("A", "B"):
                    result, _ = run_one(method, width, seed, args.models, matched)
                    templates.append(result)
    Artifacts(args.out).json("diagnostics.json", {"sample_checkpoints": samples, "matched_training_templates": templates})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    cli.add_argument("--widths", type=int, nargs="+", default=(64, 128))
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    cli.add_argument("--film", action="store_true")
    cli.add_argument("--diagnostics", action="store_true", help="measure checkpoint learning curves and familiar neural templates")
    args = cli.parse_args()
    (diagnostics if args.diagnostics else run)(args)


if __name__ == "__main__":
    main()
