"""Locked, paired evaluation of frozen ranking and blueprint edits."""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v52.physics import Simulator
from v6.cases import ACTION, OBS, SAFETY, SEEDS, generate, scene_hash, source
from v6.rollout import play
from v8.interpreter import OP, OP_ID
from v8.language import compile_program
from v9.control import Controller, PROCEDURE

from .contact_edit import AtEdit
from .fixtures import SPLITS, make, scenes
from .planner import Planner
from .ranking import collect, fit


OUT = Path("results/blueprint_push_ranking")
RUN_SEEDS = (1741, 2647, 3571)


def training_cases(split, size):
    seed = {"ranking_train": 65300231, "ranking_validation": 25903419}[split]
    SPLITS[split] = seed
    cases = [scenes(split, kind, size, disturbance=disturbed)
             for kind in ("formation", "anchor_b") for disturbed in (False, True)]
    for index, size_literal in enumerate((.43, .49, .53)):
        c = generate("v10_"+split, "separate", size, physics="disturbance", repeat=20+index)
        body = source("separate").replace(".47", f"{size_literal:.2f}")+"\n"+SAFETY
        cases.append(replace(c, phases=((0, body),)))
    return cases


def contact_cases(sim, size):
    SEEDS["ranking_live"] = 70425091
    authored = {
        "literal_in_range": ("separate", source("separate").replace(".47", ".49"), source("separate").replace(".47", ".53")),
        "literal_extrapolation": ("separate", source("separate").replace(".47", ".49"), source("separate").replace(".47", ".65")),
        "weighted_definition": ("midpoint", source("midpoint"), source("weighted")),
        "unseen_composition": ("place_a", source("place_a"), source("dual")),
        "temporal_order": ("place_a", source("place_a"), source("ordered")),
    }
    held = []
    for item, (label, (family, initial, edited)) in enumerate(authored.items()):
        for disturbed in (False, True):
            physics = "disturbance" if disturbed else "familiar"
            case = generate("ranking_live", family, size*5, physics=physics, repeat=9+2*item+int(disturbed))
            case = replace(case, name=label, suite="live_edit", phases=((0, initial+"\n"+SAFETY),))
            tracker = Controller(teacher=True)
            _, _, trace = play(sim, case, "warmup", tracker)
            during_push = np.stack(tracker.trace, axis=1)[..., OP] == OP_ID["PUSH"]
            during_contact = trace["contact"][..., :3].any(axis=-1)
            # The first injected impulse is at tick 30. Restrict the shared
            # warmup to settings where regrouping cannot change its noise draw.
            ready = during_push[:, 6:30] & during_contact[:, 6:30]
            chosen = np.flatnonzero(ready.any(axis=1))[:size]
            edit_ticks = ready[chosen].argmax(axis=1)+7
            for tick in np.unique(edit_ticks):
                kept = chosen[edit_ticks == tick]
                held.append(replace(case.choose(kept), phases=case.phases+((int(tick), edited+"\n"+SAFETY),)))
    return held


def blocked_case():
    SEEDS["ranking_blocked"] = 93075117
    case = generate("ranking_blocked", "place_a", 48)
    regions = case.regions.copy()
    regions[:, 1] = regions[:, 0]
    regions[:32, 1, 0] += .16
    regions[32:, 1, 0] += .012
    # Keep the same fixed edit schedule for the incompatible and overlapping goals.
    goal = "\n".join((OBS, "REQUIRE INSIDE(object_A, region_1)", "REQUIRE INSIDE(object_A, region_2)", SAFETY, ACTION))
    return replace(case, name="disjoint_regions", suite="blocked", regions_after=regions,
                   phases=((0, source("place_a")+"\n"+SAFETY), (32, goal)))


def play_case(sim, case, label, ranker, seed, counterfactual=None):
    program = compile_program(counterfactual, PROCEDURE) if counterfactual else None
    planner = Planner(2, program=program, ranker=ranker)
    policy = AtEdit(planner) if len(case.phases)>1 else planner
    rows, _, trace = play(sim, case, label, policy)
    machine = planner.machine
    events = [event for machine in planner.transitions for event in machine.events]
    if max((event["candidate_predictions"] for event in events), default=0)>30:
        raise ValueError("Candidate budget exceeded")
    start = case.phases[-1][0]
    for index, row in enumerate(rows):
        before_hash = hashlib.sha256(trace["observation"][index, :start+1].tobytes()
                                    +trace["action"][index, :start].tobytes()).hexdigest()
        after_hash = hashlib.sha256(trace["action"][index, start:].tobytes()).hexdigest()
        maintained = execute_common_rules(case, trace, index, start) if start else None
        row.update(controller=label, seed=seed, pre_edit_hash=before_hash, post_edit_action_hash=after_hash,
                   shared_terminal_satisfied=maintained, blocked=bool(machine.infeasible[index]),
                   post_edit_commands=int(np.count_nonzero(np.linalg.norm(trace["action"][index,start:],axis=-1)>.000001)),
                   candidate_budget=max((event["candidate_predictions"] for event in events), default=0))
        if case.suite == "live_edit" and not trace["contact"][index,start-1,:3].any():
            raise ValueError("Edit did not occur during the intended contact")
    return rows


def execute_common_rules(case, trace, row, tick):
    from v6.interface import compile

    before, after = (compile(src).program for _, src in case.phases)

    def terminal_rules(program):
        def tree(index):
            node = program.nodes[index]
            return node.op, node.identity, repr(node.value), tuple(tree(j) for j in node.args)

        return {tree(rule.node): i for i, rule in enumerate(program.rules) if rule.kind=="terminal"}

    shared = terminal_rules(before).keys() & terminal_rules(after).keys()
    if not shared:
        return None
    indices = [terminal_rules(after)[rule] for rule in shared]
    return bool(trace["records"][row, -1, indices, 4].all())


def key(row):
    return row["scene"], row["suite"], row["family"], row["physics"]


def paired_delta(left, right, metric="post_edit_success"):
    seeds = sorted({row["seed"] for row in left})
    grouped = {seed: {key(row): row for row in left if row["seed"]==seed} for seed in seeds}
    right_seeds = {row["seed"] for row in right}
    baseline_groups = {seed: {key(row): row for row in right if row["seed"]==seed} for seed in right_seeds}
    differences = []
    for seed, rows in grouped.items():
        baseline = baseline_groups[next(iter(right_seeds)) if len(right_seeds)==1 else seed]
        if set(rows) != baseline.keys():
            raise ValueError("Paired evaluation uses different scenes")
        if any(rows[k]["pre_edit_hash"] != baseline[k]["pre_edit_hash"] for k in baseline):
            raise ValueError("Edit comparisons diverged before intervention")
        differences.append([rows[k][metric]-baseline[k][metric] for k in sorted(baseline)])
    values = np.array(differences)
    rng = np.random.default_rng(94014)
    ns, ni = values.shape
    sampled = values[rng.integers(ns,size=(3500,ns,1)),rng.integers(ni,size=(3500,1,ni))].mean((1,2))
    interval = np.quantile(sampled, [.025, .975]).tolist()
    return {"delta": float(values.mean()), "95%_interval": interval, "seeds": ns, "scenes": ni}


def brief(rows):
    def rate(key):
        values = [row[key] for row in rows if row[key] is not None]
        return float(np.mean(values)) if values else None

    phases = [row["phases"][-1] for row in rows]
    return {"episodes": len(rows), "success": rate("post_edit_success"), "safety_failures": rate("persistent_safety_failure"),
            "shared_terminal_satisfaction": rate("shared_terminal_satisfied"), "stage_recovery": rate("recovered"),
            "no_post_edit_command": float(np.mean([row["post_edit_commands"]==0 for row in rows])),
            "certified_impossible": sum(row["blocked"] for row in rows),
            "response_time_seconds": duration(phases, "response_seconds"),
            "settling_time_seconds": duration(phases, "settle_seconds")}


def duration(phases, field):
    values = [phase[field] for phase in phases if phase[field] is not None]
    return {"observed": len(values), "median": float(np.median(values)) if values else None}


def summarize(out, rows, fits, mode, device, elapsed):
    summary = {}
    representations = {}
    for split, controllers in rows.items():
        nominal = controllers["nominal"]
        summary[split] = {name: {**brief(data), **({"paired_with_nominal": paired_delta(data, nominal)} if name!="nominal" else {})}
                          for name, data in controllers.items()}
        if "source" in controllers:
            representations[split] = {"full_data": paired_delta(controllers["compiled"], controllers["source"]),
                                      "quarter_data": paired_delta(controllers["compiled_quarter_data"], controllers["source_quarter_data"])}
    meta = {"device": device, "mode": mode, "elapsed_seconds": elapsed, "fits": fits, "evaluation": summary,
            "compiled_minus_source": representations}
    art = Artifacts(out)
    art.json("summary.json", meta)
    report = ["# Frozen push ranking and live blueprint edits", "",
              f"The {mode} run used {device} and completed in {elapsed:.1f} seconds.", "",
              "The same V10 planner, candidate mask, and V9 motor were used for all ranking comparisons. Training labels came from simulator branches.", "",
              "| Split | Controller | Episodes | Goal success | Safety failures | Difference from nominal |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    for split, controllers in summary.items():
        for name, score in controllers.items():
            delta = score.get("paired_with_nominal")
            comparison = "—" if not delta else (f"{delta['delta']:+.1%} [{delta['95%_interval'][0]:+.1%}, {delta['95%_interval'][1]:+.1%}]")
            report.append(f"| {split} | {name} | {score['episodes']} | {score['success']:.1%} | {score['safety_failures']:.1%} | {comparison} |")
    report += ["", "Paired 95% intervals resample scenes and training seeds. Pilot intervals reflect only scene variation."]
    if representations:
        report.append("The lexical control used the same candidate generator and network size as its compiled counterpart. Matched representation comparisons at both data budgets are in `summary.json`.")
    report.append("See `summary.json` for ranking regret, settling times, and edit diagnostics.")
    art.data("REPORT.md", ("\n".join(report)+"\n").encode())


def run(out, mode, device):
    torch.set_num_threads(2)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but Torch sees no GPU")
    name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    if device == "cuda" and "H200" not in name:
        raise RuntimeError(f"Expected an H200, got {name}")
    began = time.perf_counter()
    sim = Simulator()
    base = make(out/"v10_fixtures")
    size, live_size = {"smoke": (8, 2), "pilot": (80, 8), "full": (480, 32)}[mode]
    train_cases = training_cases("ranking_train", size)
    validation_cases = training_cases("ranking_validation", max(8, size//5))
    contact = contact_cases(sim, live_size)
    if mode == "smoke":
        base["disturbance"] = [case.choose(np.arange(4)) for case in base["disturbance"]]
    eval_cases = {"disturbance": base["disturbance"], "live_edit": contact}
    if mode == "full":
        eval_cases.update(coordination=base["coordination"], coupled_edit=base["edits"], blocked=[blocked_case()])
    locks = {group: sorted({scene_hash(case, i) for case in cases for i in range(len(case.ids))})
             for group, cases in {"train": train_cases, "validation": validation_cases, **eval_cases}.items()}
    for left, right in (("train", "validation"), *((key, split) for key in ("train", "validation") for split in eval_cases)):
        if set(locks[left]) & set(locks[right]):
            raise ValueError(f"Overlapping scene hashes between {left} and {right}")
    art = Artifacts(out)
    art.json("protocol/scenes.json", locks)
    started = time.perf_counter()
    train = collect(sim, train_cases)
    validation = collect(sim, validation_cases)
    stats = {"train_groups": len(train["scene"]), "validation_groups": len(validation["scene"]),
             "train_valid_pushes": int(train["valid"].sum()), "seconds": time.perf_counter()-started}
    stats["training_productive_contact"] = float(train["productive"][train["valid"]].mean())
    art.json("protocol/training.json", stats)
    art.arrays("training/counterfactuals.npz", **{f"{split}_{k}": v for split,d in (("train", train),("validation", validation)) for k,v in d.items()})
    print(f"Prepared training data {stats}", flush=True)
    toggles = [("compiled", "compiled", 64, len(train["scene"]))]
    if mode=="full":
        toggles.extend((("source", "source", 64, len(train["scene"])),
                        ("compiled_small", "compiled", 24, len(train["scene"])),
                        ("compiled_large", "compiled", 128, len(train["scene"])),
                        ("compiled_quarter_data", "compiled", 64, max(1, len(train["scene"])//4)),
                        ("source_quarter_data", "source", 64, max(1, len(train["scene"])//4))))
    rows = {split: {"nominal": [row for case in cases for row in play_case(sim, case, "nominal", None, 0)]}
            for split, cases in eval_cases.items()}
    models = {}
    fits = {}
    for alias, condition, width, count in toggles:
        for seed in RUN_SEEDS if mode=="full" else RUN_SEEDS[:1]:
            label = f"{alias}-{seed}"
            model, details = fit(train, validation, condition, width, count, seed,
                                 {"smoke": 10, "pilot": 700, "full": 1800}[mode], device, out, label)
            models[label] = model
            fits[label] = details
            for split, cases in eval_cases.items():
                trials = [row for case in cases for row in play_case(sim, case, alias, model, seed)]
                rows[split].setdefault(alias, []).extend(trials)
                print(f"{label} {split} {sum(row['post_edit_success'] for row in trials)}/{len(trials)}", flush=True)
            if frozen_hash(model.net)!=details["weights_hash"]:
                raise ValueError("Evaluation mutated a frozen checkpoint")
    if mode=="full":
        audit = []
        for seed in RUN_SEEDS:
            model = models[f"compiled-{seed}"]
            weighted_cases = [case for case in contact if case.name=="weighted_definition"]
            edited = [row for row in rows["live_edit"]["compiled"] if row["family"]=="weighted_definition" and row["seed"]==seed]
            for intervention in ("equivalent_rename", "no_blueprint_change", "wrong_weight"):
                results = []
                for case in weighted_cases:
                    if intervention=="equivalent_rename":
                        source_for_control = case.phases[-1][1].replace("mid", "weighted_center")
                    elif intervention=="no_blueprint_change":
                        source_for_control = case.phases[0][1]
                    else:
                        source_for_control = case.phases[-1][1].replace(".8*POSITION(object_A)+.2*POSITION(object_B)", ".2*POSITION(object_A)+.8*POSITION(object_B)")
                    results.extend(play_case(sim, case, intervention, model, seed, source_for_control))
                matches = {key(row): row for row in edited}
                audit.append({"intervention": intervention, "seed": seed, "counts": brief(results),
                              "paired_difference": paired_delta(results, edited),
                              "identical_action_trace": float(np.mean([row["post_edit_action_hash"]==matches[key(row)]["post_edit_action_hash"] for row in results]))})
        art.json("evaluation/edit_interventions.json", audit)
        certified = rows["blocked"]["nominal"]
        if sum(row["blocked"] for row in certified)!=32 or any(row["blocked"] and row["post_edit_commands"] for row in certified):
            raise ValueError("Contradictory candidates failed the exact guard")
    for split, controllers in rows.items():
        art.json(f"evaluation/{split}.json", controllers)
    summarize(out, rows, fits, mode, name, time.perf_counter()-began)
    print(f"Completed {mode} evaluation on {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--mode", choices=("smoke", "pilot", "full"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run(args.out, args.mode, args.device)
