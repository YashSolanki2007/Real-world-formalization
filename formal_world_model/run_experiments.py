"""Reproduce the controlled comparison with python -m formal_world_model.run_experiments."""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import START, STRATEGY_SEMANTICS, arrays, combine, encode, evaluation_splits, scenario, train_data
from .evaluate import (batch_inputs, cast, causal, details, diversity, dynamics, edits, means,
                       planner_reference, rollout, trace_record)
from .formal import Interpreter
from .strategy import EDIT_PAIRS, HOLDOUT, TRAIN
from .train import Logger, append_record, benchmark_batches, checkpoint, device_data, fit, write_json


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("smoke", "main"), default="main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectories", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--wandb", choices=("offline", "online", "disabled"), default="offline")
    parser.add_argument("--disable-checkpoints", action="store_true")
    parser.add_argument("--checkpoint-variants", nargs="+", default=["D"])
    args = parser.parse_args()
    smoke = args.preset == "smoke"
    args.trajectories = args.trajectories or (120 if smoke else 20_000)
    args.steps = args.steps or (12 if smoke else 2400)
    args.pilot_steps = args.pilot_steps or (8 if smoke else 500)
    args.benchmark = args.batch is None and not smoke
    args.batch = args.batch or (48 if smoke else 256)
    args.seeds = args.seeds or ([1741] if smoke else [1741, 2647, 3571])
    if args.trajectories < len(TRAIN) or args.steps < 1 or args.pilot_steps < 1:
        parser.error("Use at least one training episode per task and positive step counts")
    return args


def metrics_for(model, cases, variant, **kwargs):
    return means([details(outcome) for outcome in rollout(model, cases, variant, **kwargs)])


@torch.inference_mode()
def pmf(model, episode, variant):
    device = next(model.parameters()).device
    strategy = STRATEGY_SEMANTICS[episode.key]
    state = episode.layout.init
    batch = batch_inputs([episode], [state], [state], [START], device)
    instruction = torch.as_tensor(encode(strategy, variant)[None], device=device)
    with cast(device):
        logits, _ = model.encode(batch, instruction)
    p = logits.float().softmax(-1)[0].cpu().numpy()
    q, groups, invalid, _ = Interpreter(episode.layout, strategy).reference(state)
    return {"p": p.tolist(), "q": q.tolist(), "groups": groups.tolist(), "invalid": invalid.tolist(),
            "p_abstract": np.bincount(groups, p).tolist(), "q_abstract": np.bincount(groups, q).tolist()}


def validation_set(n, fingerprints):
    from .environment import fingerprint
    used, episodes = set(fingerprints), []
    tasks = tuple(TRAIN)
    for i in range(n):
        for attempt in range(100):
            seed = int(np.random.SeedSequence([9141, i, attempt]).generate_state(1, dtype=np.uint64)[0])
            episode = scenario(seed, tasks[i % len(tasks)])
            fp = fingerprint(episode.layout)
            if fp not in used:
                used.add(fp)
                episodes.append(episode)
                break
        else:
            raise RuntimeError("Could not create disjoint validation layout")
    return episodes, used


def main():
    args = arguments()
    smoke = args.preset == "smoke"
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    torch.set_num_threads(min(4, args.workers))
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not smoke and (device.type != "cuda" or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Main protocol requires a single BF16-capable CUDA GPU")
    architecture = {"width": 160, "heads": 5, "layers": 4}
    print(f"Generating {args.trajectories} demonstrations with {args.workers} workers", flush=True)
    training, train_fingerprints = train_data(args.trajectories, 11, workers=args.workers)
    if len(set(train_fingerprints)) != len(train_fingerprints):
        raise RuntimeError("Training generated duplicate layouts")
    validation, seen = validation_set(48 if smoke else 252, train_fingerprints)
    test, pairs = evaluation_splits(10 if smoke else 126, 3 if smoke else 24, seen=seen)
    valid_data = device_data(combine([arrays(e) for e in validation]), device)
    train = device_data(training, device)
    benchmark = {}
    manifest_path = folder / "manifest.json"
    recorded = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.benchmark:
        if recorded:
            benchmark = recorded["throughput_benchmark"]
            args.batch = recorded["batch"]
        else:
            benchmark = benchmark_batches(train, device, architecture, (128, 256))
            args.batch = max(benchmark, key=benchmark.get)
        print(f"Batch benchmark {benchmark}; selected {args.batch}", flush=True)
    run_group = f"tillicum-{folder.name}"
    manifest = {"preset": args.preset, "architecture": architecture, "dataset_seed": 856074,
                "validation_seed": 9141, "test_seed": 94621,
                "train_trajectories": args.trajectories, "train_transitions": len(training["action"]),
                "validation_trajectories": len(validation), "test_episodes_per_split": len(test["iid"]),
                "pairs_per_edit": len(next(iter(pairs.values()))), "train_tasks": {k: s.dsl() for k, s in TRAIN.items()},
                "composition_tasks": {k: s.dsl() for k, s in HOLDOUT.items()}, "edit_pairs": EDIT_PAIRS,
                "seeds": args.seeds, "torch": torch.__version__, "numpy": np.__version__,
                "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                "precision": "bfloat16 autocast" if device.type == "cuda" else "float32", "job": os.environ.get("SLURM_JOB_ID"),
                "preparation_seconds": time.perf_counter() - start,
                "batch": args.batch, "throughput_benchmark": benchmark,
                "wandb_project": "formal-strategy-world-models", "wandb_group": run_group}
    manifest["jobs"] = list(dict.fromkeys(recorded.get("jobs", [recorded["job"]] if "job" in recorded else []) + [manifest["job"]]))
    manifest["preparation_seconds_prior"] = recorded.get("preparation_seconds_prior", 0) + recorded.get("preparation_seconds", 0)
    write_json(manifest_path, manifest)
    write_json(folder / "symbolic.json", {label: planner_reference(cases) for label, cases in test.items()})
    print(f"Generated {manifest['train_transitions']} training transitions "
          f"in {manifest['preparation_seconds']:.1f} s on {manifest['device']}", flush=True)
    del training, train_fingerprints, seen

    summary_path = folder / "summary.jsonl.gz"
    cached = {}
    if summary_path.exists():
        with gzip.open(summary_path, "rt") as handle:
            for line in handle:
                item = json.loads(line)
                cached[item["config"]["run"]] = item

    def experiment(group, variant, seed, beta, regularizer, steps, fraction=1.0):
        suffix = f"{beta:g}-{regularizer}" if group == "pilot" else (f"{fraction:g}" if group == "samples" else "full")
        name = f"{group}-{variant}-{seed}-{suffix}"
        if name in cached:
            previous = cached[name]
            repeated = previous["config"]
            if (repeated["steps"], repeated["batch"], repeated["trajectories"]) != (steps, args.batch, args.trajectories):
                raise ValueError("Use a new output directory when changing the protocol")
            return previous
        configuration = {
            "run": name, "variant": variant, "seed": seed, "steps": steps, "batch": args.batch,
            "lr": 3e-4, "alpha": 1.0, "beta": beta, "regularizer": regularizer, "fraction": fraction,
            "trajectories": args.trajectories, "temperature": 1.0, "dataset_seed": manifest["dataset_seed"],
            **architecture,
        }
        logger = Logger(folder, run_group, name, configuration, args.wandb)
        model, valid, seconds = fit(configuration, train, valid_data, device, logger)
        result = {"config": configuration, "final_validation": valid, "training_seconds": seconds,
                  "logging_backend": logger.backend, "wandb_url": str(logger.run.url) if logger.run and
                  logger.mode == "online" else None}
        traces = []
        eval_start = time.perf_counter()
        if group == "pilot":
            result["validation_task"] = metrics_for(model, validation[:42], variant)
        else:
            do_full = group == "primary"
            result["raw"] = {}
            iid_outcomes = None
            for key in (test if do_full else ("iid", "composition")):
                outcomes = rollout(model, test[key], variant)
                result["raw"][key] = {"n": len(outcomes), **means([details(result) for result in outcomes])}
                if key == "iid":
                    iid_outcomes = outcomes
            if do_full:
                result["dynamics"] = dynamics(model, test["iid"], variant)
                result["dynamics_composition"] = dynamics(model, test["composition"], variant)
                result["editing"] = {label: edits(model, paired, variant) for label, paired in pairs.items()}
                result["diversity"] = diversity(model, test["iid"][:min(18, len(test["iid"]))], variant)
                if variant == "D":
                    result["guided"] = {key: metrics_for(model, test[key], variant, guidance=True)
                                        for key in ("iid", "composition")}
                if seed == args.seeds[0]:
                    case_list = []
                    for success in (True, False):
                        row = next((r for r in iid_outcomes if details(r)["success"] == success), None)
                        if row:
                            case_list.append(row.episode)
                    traces += [trace_record(o, variant) for o in rollout(model, case_list, variant, trace=True)]
                    pair = pairs["target_and_avoid"][0]
                    for case in (pair.original, pair.edited):
                        trace = trace_record(rollout(model, [case], variant, seed=354, sample=True, trace=True)[0], variant)
                        trace.update(edit="target_and_avoid", original_strategy=STRATEGY_SEMANTICS[pair.original.key].dsl(),
                                     edited_strategy=STRATEGY_SEMANTICS[pair.edited.key].dsl(), initial_pmfs=pmf(model, case, variant))
                        traces.append(trace)
                result["causal"] = causal(model, test["iid"], variant, result["raw"]["iid"])
        result["evaluation_seconds"] = time.perf_counter()-eval_start
        result["additional_editing_samples"] = 0
        result["editing_gradient_updates"] = 0
        logger.log(steps, {"phase": "evaluation complete", "training_seconds": seconds,
                           "evaluation_seconds": result["evaluation_seconds"],
                           "iid_success": result.get("raw", {}).get("iid", {}).get("success"),
                           "composition_success": result.get("raw", {}).get("composition", {}).get("success")})
        saved = None
        if group == "primary" and seed == args.seeds[0] and not args.disable_checkpoints and variant in args.checkpoint_variants:
            saved = checkpoint(model, folder / f"{name}.pt", configuration)
        result["checkpoint"] = saved.name if saved else None
        if traces:
            # Dynamic states are sparse across the board, so compression saves most trace storage.
            trace_path = folder / "traces.jsonl.gz"
            append_record(trace_path, {"run": name, "traces": traces})
            result["traces"] = trace_path.name
            logger.examples(traces)
        logger.flush()
        append_record(summary_path, result)
        cached[name] = result
        logger.finish(result, folder / "manifest.json", saved)
        print(f"COMPLETE {name}: train {seconds:.1f}s, evaluate {result['evaluation_seconds']:.1f}s", flush=True)
        return result

    pilots = [experiment("pilot", "C" if b == 0 else "D", args.seeds[0], b, "reverse", args.pilot_steps)
              for b in (0.0, 0.01, 0.1, 0.5, 1.0)]
    pilots.append(experiment("pilot", "D", args.seeds[0], 0.1, "forward", args.pilot_steps))
    chosen = max(pilots[1:5], key=lambda x: (x["validation_task"]["success"],
                                            x["validation_task"]["compliance"],
                                            x["final_validation"]["action_accuracy"]))
    chosen_beta = chosen["config"]["beta"]
    write_json(folder / "pilot-selection.json", {"criterion": ["validation task success", "validation compliance",
                                                                "validation action accuracy"],
                                                  "best_nonzero_reverse_beta": chosen_beta})
    primary = (("A", 0, "reverse"), ("B", 0, "reverse"), ("C", 0, "reverse"),
               ("D", 0.1, "reverse"), ("E", 0.1, "abstract"))
    for seed in args.seeds:
        for variant, beta, regularizer in primary:
            experiment("primary", variant, seed, beta, regularizer, args.steps)
    if not smoke:
        if chosen_beta != 0.1:
            experiment("selected", "D", args.seeds[0], chosen_beta, "reverse", args.steps)
        for fraction in (0.25, 0.50):
            for variant, beta, regularizer in primary[:4]:
                experiment("samples", variant, args.seeds[0], beta, regularizer, args.steps, fraction=fraction)
    write_json(folder / "complete.json", {"protocol_wall_seconds": time.perf_counter() - start +
                                           float(os.environ.get("FWM_PRIOR_SECONDS", "0")),
                                           "gpu": manifest["device"], "slurm_job": manifest["job"],
                                           "slurm_jobs": manifest["jobs"]})
    print(f"Experiment complete at {folder}", flush=True)


if __name__ == "__main__":
    main()
