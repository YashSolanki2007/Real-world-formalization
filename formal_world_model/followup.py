"""Run the frozen contribution ablation and retain paired evaluation outcomes."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import evaluation_splits, train_data
from .environment import Action, fingerprint
from .evaluate import details, rollout as original_rollout, trace_record
from .followup_eval import (GROUP, LAMBDAS, PROJECT, ScoreBank, Setting, bootstrap, combine_timing, diverse,
                            edit_result, expert_scale, rollout, summarize, timing_fields)
from .model import WorldModel
from .report import load
from .run_experiments import validation_set
from .train import on_quota_retry, write_json


def find_checkpoints(original, seeds):
    paths = {}
    for variant in "ABCDE":
        for seed in seeds:
            filename = original / f"primary-{variant}-{seed}-full.pt"
            if filename.is_file():
                paths[variant, seed] = filename
    return paths


def settings(models, smoke):
    result = []
    for model, seed in models:
        result.append(Setting(model, seed, 0, 0, "random" if model == "U" else "greedy"))
        if model == "U":
            result.append(Setting(model, seed, 0, 0))
        if model in ("U", "A", "C", "D", "E"):
            result.extend(Setting(model, seed, level, 1) for level in (1, 2))
        result.extend(Setting(model, seed, 3, strength) for strength in LAMBDAS[1:] if not smoke or strength == 1)
    return result


def checkpoint_model(config, path, seed, device):
    torch.manual_seed(seed)
    model = WorldModel(**config)
    if path is not None:
        stored = torch.load(path, map_location="cpu", weights_only=True)
        previous = stored["config"]
        if any(previous[k] != v for k, v in config.items()) or previous["seed"] != seed:
            raise ValueError(f"Checkpoint metadata mismatch for {path}")
        model.load_state_dict(stored["weights"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def compress(path, payload):
    data = gzip.compress(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), compresslevel=7)
    if len(data) > 112 * 1024:
        raise ValueError(f"Refusing an oversized telemetry shard, got {len(data)} bytes")
    on_quota_retry(lambda: path.write_bytes(data))


def binary(rows, key):
    return "".join(str(int(r[key])) for r in rows)


def classify(saved, splits, pairs):
    result = []

    def add(label, outcome, initial, note):
        row = trace_record(outcome, label)
        row["type"] = label
        row["initial_action"] = initial
        row["note"] = note
        result.append(row)

    symbol = saved.get("U/None/3/1/greedy", {})
    neural = saved.get("D/1741/0/0/greedy", {})
    hybrid = saved.get("D/1741/3/1/greedy", {})
    for label, condition, flag in (("symbolic-only-success", symbol, True),
                                   ("symbolic-only-failure", symbol, False),
                                   ("neural-only-success", neural, True)):
        for split in ("iid", "composition", "layout", "longer", "larger"):
            if split not in condition:
                continue
            rollouts, initial = condition[split]
            match = next((index for index, run in enumerate(rollouts) if details(run)["success"] == flag), None)
            if match is not None:
                add(label, rollouts[match], initial[match], split)
                break
    for label, h_should, u_should, must_fail_neural in (
            ("hybrid-only-success", True, False, True),
            ("hybrid-failure-symbolic-success", False, True, False)):
        for split in ("iid", "composition", "layout", "longer", "larger"):
            if not all(split in x for x in (neural, hybrid, symbol)):
                continue
            h_roll, h_initial = hybrid[split]
            u_roll = symbol[split][0]
            d_roll = neural[split][0]
            match = next((i for i, (h, u, d) in enumerate(zip(h_roll, u_roll, d_roll))
                          if details(h)["success"] == h_should and details(u)["success"] == u_should
                          and (not must_fail_neural or not details(d)["success"])), None)
            if match is not None:
                add(label, h_roll[match], h_initial[match], split)
                break
    if "paired" in hybrid:
        left, right, init_left, init_right = hybrid["paired"]
        first_label = next(iter(pairs))
        i = next((i for i in range(len(pairs[first_label]))
                  if edit_result(left[i], right[i])["appropriate_change"]), 0)
        add("counterfactual-original", left[i], init_left[i], first_label)
        add("counterfactual-edited", right[i], init_right[i], first_label)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("results/main"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    original = args.original.resolve()
    folder = args.output.resolve()
    if original == folder or folder.is_relative_to(original):
        raise ValueError("Use a distinct output folder")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        raise FileExistsError("An evaluation already finished in the target folder")
    start = time.perf_counter()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Provide one BF16-capable H200")
    device = torch.device("cuda")
    torch.set_num_threads(min(4, args.workers))
    torch.set_float32_matmul_precision("high")
    source, archive = load(original)
    seeds = source["seeds"]
    paths = find_checkpoints(original, seeds)
    if not paths:
        raise FileNotFoundError("No retained checkpoint in the original experiment")
    n, p = source["test_episodes_per_split"], source["pairs_per_edit"]
    # Recreate the exact original fingerprint exclusions before regenerating the test stream.
    train, fingerprints = train_data(source["train_trajectories"], 11, seed=source["dataset_seed"], workers=args.workers)
    if len(train["action"]) != source["train_transitions"]:
        raise ValueError("Recreated training stream differs from the original manifest")
    del train
    _, seen = validation_set(source["validation_trajectories"], fingerprints)
    splits, pairs = evaluation_splits(n, p, seed=source["test_seed"], seen=seen)
    del fingerprints, seen
    with gzip.open(original / "traces.jsonl.gz", "rt") as f:
        known = [trace for line in f for trace in json.loads(line)["traces"] if "edit" not in trace]
    derived = {(ep.key, ep.seed) for ep in splits["iid"]}
    if not all((t["task"], t["seed"]) in derived for t in known):
        raise ValueError("Regenerated IID episodes disagree with archived examples")
    if args.smoke:
        splits = {k: v[:8] for k, v in splits.items() if k in ("iid", "composition")}
        pairs = {k: v[:2] for k, v in pairs.items()}
    paired = [pair for group in pairs.values() for pair in group]
    p = len(next(iter(pairs.values())))
    edit_blocks = [np.arange(i*p, (i+1)*p) for i in range(len(pairs))]
    specs = [("U", None), *(("R", s) for s in (seeds[:1] if args.smoke else seeds)), *sorted(paths)]
    bank = ScoreBank()
    init_d = paths.get(("D", seeds[0]))
    timings = {}
    parity = {}
    if init_d is not None:
        model = checkpoint_model(source["architecture"], init_d, seeds[0], device)
        for split in ("iid", "composition"):
            for flag in (False, True):
                mode = Setting("D", seeds[0], 3 if flag else 0, float(flag))
                old = original_rollout(model, splits[split], "D", guidance=flag)
                new, clock, _ = rollout(splits[split], mode, model, bank)
                matched = sum(o.actions == n.actions and o.states == n.states for o, n in zip(old, new))
                parity[f"{split}/{int(flag)}"] = {"identical_trajectories": matched, "n": len(old),
                                                 "success": float(np.mean([details(o)["success"] for o in new]))}
                timings[f"{split}/{int(flag)}"] = timing_fields(clock)
                if matched != len(old):
                    raise RuntimeError(f"Scorer or rollout parity failed for {split=} {flag=}")
        del model
    write_json(folder / "benchmark.json", {"original_rollout_parity": parity, "timing": timings})
    if args.smoke:
        branch = Setting("U", None, 3, 1)
        _, check, _ = rollout(splits["composition"], branch, None, bank)
        assert check["neural_s"] == 0 and check["symbolic_calls"] == check["actions"]
        for level in (1, 2):
            ep = splits["iid"][0]
            first, _ = bank.score(ep, ep.layout.init, level)
            second, hit = bank.score(ep, ep.layout.init, level)
            assert hit and np.array_equal(first, second) and np.isfinite(first).all()
        write_json(folder / "complete.json", {"smoke": True, "seconds": time.perf_counter()-start,
                                              "job": os.environ.get("SLURM_JOB_ID")})
        return

    original_results = {f"{r['config']['variant']}/{r['config']['seed']}":
                        {"iid": r["raw"]["iid"]["success"], "composition": r["raw"]["composition"]["success"],
                         **({f"guided_{key}": value["success"] for key, value in r["guided"].items()}
                            if "guided" in r else {})}
                        for r in archive["primary"]}
    cases = {k: [{"seed": ep.seed, "task": ep.key,
                  "layout_sha256": hashlib.sha256(repr(fingerprint(ep.layout)).encode()).hexdigest()} for ep in v]
             for k, v in splits.items()}
    cases["edit"] = [{"label": label, "seed": pair.original.seed, "task": pair.original.key,
                      "edited_task": pair.edited.key,
                      "layout_sha256": hashlib.sha256(repr(fingerprint(pair.original.layout)).encode()).hexdigest()}
                     for label, members in pairs.items() for pair in members]
    compress(folder / "episode_index.json.gz", cases)

    all_settings = settings(specs, False)
    by_id = {}
    keep = {}
    scales = {}
    for kind, seed in specs:
        model = checkpoint_model(source["architecture"], paths.get((kind, seed)), seed, device) if kind != "U" else None
        if model is not None:
            kind_for_model = kind if kind in "ABCDE" else "D"
            scales[f"{kind}/{seed}"] = {s: expert_scale(model, kind_for_model, splits[s], bank)
                                      for s in ("iid","composition")}
        else:
            scales[f"{kind}/{seed}"] = {s: expert_scale(None, "D", splits[s], bank) for s in ("iid","composition")}
        run_results = {}
        for setting in (setting for setting in all_settings if (setting.model, setting.seed) == (kind, seed)):
            saved = (kind in ("D", "U") and ((setting.level == 3 and setting.strength == 1) or
                     (kind == "D" and seed == seeds[0] and setting.level == 0)))
            evaluations = ("iid","composition")
            if (setting.level == 3 and setting.strength == 1) or (setting.level == 0 and
                                                               (kind != "U" or setting.selection == "random")):
                evaluations = tuple(splits)
            record = {"model": setting.model, "seed": setting.seed, "level": setting.level,
                      "lambda": setting.strength, "selection": setting.selection,
                      "metrics": {}, "outcomes": {}}
            for split in evaluations:
                out, timing, initial = rollout(splits[split], setting, model, bank, record_initial=saved)
                rows = [details(x) for x in out]
                record["metrics"][split] = summarize(rows, timing)
                record["outcomes"][split] = {k: binary(rows, k) for k in ("success", "hard_violation")}
                if saved:
                    keep.setdefault(setting.key, {})[split] = out, initial
            before, t0, i0 = rollout([pair.original for pair in paired], setting, model, bank,
                                     sample=True, seed=354, edit_group_size=p, record_initial=saved)
            after, t1, i1 = rollout([pair.edited for pair in paired], setting, model, bank,
                                   sample=True, seed=354, edit_group_size=p, record_initial=saved)
            rows = [edit_result(x, y) for x, y in zip(before, after)]
            record["metrics"]["edit"] = summarize(rows, combine_timing(t0,t1), blocks=edit_blocks)
            record["outcomes"]["edit"] = {k: binary(rows, k) for k in
                ("success","hard_violation","original_success","unchanged_invariant_retention","appropriate_change")}
            record["edit_by_type"] = {
                label: {metric: float(np.mean([r[metric] for r in rows[i*p:(i+1)*p]])) for metric in
                        ("success","original_success","unchanged_invariant_retention","appropriate_change")}
                for i, label in enumerate(pairs)}
            if saved:
                keep.setdefault(setting.key, {})["paired"] = before, after, i0, i1
            copies = [ep for ep in splits["iid"][:18] for _ in range(8)]
            sample_out, _, _ = rollout(copies, setting, model, bank, sample=True)
            record["diversity"] = diverse(sample_out, 8)
            by_id[setting.key] = record
            run_results[setting.key] = record
            print(f"{setting.key}: {record['metrics']['iid']['success']:.3f} IID; "
                  f"{record['metrics']['composition']['success']:.3f} composition", flush=True)
        compress(folder / f"policy-{kind}-{seed}.json.gz", run_results)
        del model
    contributions = []
    u0 = by_id["U/None/0/0/random"]
    tie = by_id["U/None/0/0/greedy"]
    u1 = by_id["U/None/3/1/greedy"]
    for kind, seed in paths:
        pure = by_id[f"{kind}/{seed}/0/0/greedy"]
        hybrid = by_id[f"{kind}/{seed}/3/1/greedy"]
        for split in ("iid","composition","edit"):
            block = edit_blocks if split == "edit" else None
            def x(r):
                return np.fromiter((int(v) for v in r["outcomes"][split]["success"]), dtype=np.int8)
            a, b, c = x(hybrid), x(pure), x(u1)
            measurements = {"neural": a-c, "symbolic": a-b, "interaction": a-b-c+x(u0),
                            "interaction_greedy_tie": a-b-c+x(tie)}
            c_key = f"C/{seed}/3/1/greedy"
            if kind == "D" and c_key in by_id:
                measurements["kl_under_guidance"] = a-x(by_id[c_key])
            contributions.append({"model": kind, "seed": seed, "split": split,
                                  **{k: bootstrap(v, blocks=block) for k,v in measurements.items()}})

    traces = classify(keep, splits, pairs)
    compress(folder / "representative_rollouts.json.gz", traces)
    write_json(folder / "matched_contributions.json", contributions)
    write_json(folder / "logit_scale.json", scales)
    write_json(folder / "manifest.json", {
        "wandb_project": PROJECT, "wandb_group": GROUP, "job": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(), "seeds_expected": seeds, "checkpoints_present": [list(key) for key in paths],
        "checkpoint_sha256": {f"{k}/{s}": hashlib.sha256(path.read_bytes()).hexdigest() for (k,s),path in paths.items()},
        "missing_checkpoints": [[k,s] for k in "ABCDE" for s in seeds if (k,s) not in paths],
        "original_per_seed": original_results, "episode_counts": {k: len(v) for k,v in cases.items()},
        "observation": "original categorical tensors with BF16 CUDA model forwards",
        "lambda_values": list(LAMBDAS), "temperature": 1, "edit_seed": 354, "diversity_seed": 144,
        "policy_configurations": len(by_id), "symbolic_cache_entries": len(bank.scores),
        "representative_types": [r["type"] for r in traces],
    })
    write_json(folder / "complete.json", {"seconds": time.perf_counter()-start,
                                          "job": os.environ.get("SLURM_JOB_ID"), "configurations": len(by_id)})


if __name__ == "__main__":
    main()
