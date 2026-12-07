"""Report the two-width V6 replication using the unchanged frozen benchmark."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .cases import evaluation
from .data import RESULT
from .evaluate import latency, load
from .interface import Temporal, compile, enforce
from .media import render
from .model import Frozen, count
from .report import case, mean, paired, pct, read, write_csv
from .rollout import observation_history


OUT = RESULT.with_name("active_blueprint_manipulation_v6_1_scaling")
SEEDS = (1741, 2647, 3571)
NAMES = {
    "original_A": "Original numerical", "original_D": "Original compiled blueprint",
    "scaled_A": "Scaled numerical", "scaled_D": "Scaled compiled blueprint",
    "contact": "Contact-aware classical",
    "continued_A": "Continued scaled numerical", "continued_D": "Continued scaled compiled blueprint",
}
WIDTHS = {"A": 192, "D": 132}
SIZES = {"original_A": 261170, "original_D": 261170, "scaled_A": 1019954, "scaled_D": 487394, "contact": 0}
MAIN = ("familiar", "structural", "structural_edit", "numerical_edit", "axis_feasible", "dependency_edit")
METRICS = ("success", "post_edit_success", "terminal_violation", "violation_seconds",
           "terminal_position_error", "persistent_safety_failure", "end_effector_travel", "contact_steps",
           "object_object_contacts", "rotation_change_rad", "recovered", "raw_fixed_error", "enforced_fixed_error")


def suites(rows):
    result = defaultdict(list)
    for row in rows:
        suite, family, physics, _ = case(row)
        result[suite].append(row)
        if suite == "axis_swap":
            result[f"axis_{family}"].append(row)
        elif suite == "structural":
            result[f"structural/{family}"].append(row)
        elif suite == "robustness":
            label = family if physics == "familiar" else physics
            result[f"robustness/{label}"].append(row)
    return result


def digest(path):
    with path.open("rb") as source:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: source.read(2**20), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def collect(base, out):
    pack = defaultdict(dict)
    saved = []
    for design in ("original", "scaled", "continued"):
        root = {"original": base, "scaled": out, "continued": out / "continuation"}[design]
        for arch, width in WIDTHS.items():
            key = f"{design}_{arch}"
            size = SIZES[f"{'original' if design == 'original' else 'scaled'}_{arch}"]
            for seed in SEEDS:
                name = f"{arch}-s{seed}-w{96 if design == 'original' else width}"
                path = root / "evaluation" / f"full-{name}.json"
                main_run = read((base if design == "original" else out) / "runs" / f"{name}.json")
                if design == "continued" and not main_run["continuation"]["selected"]:
                    if path.exists(): raise ValueError(f"Unexpected continued evaluation for {name}")
                    continue
                ev = read(path)
                run = read(root / "runs" / f"{name}.json")
                file = root / "checkpoints" / f"{name}.pt"
                model, config, step, frozen = load(file)
                wanted = 11250 if design == "continued" else 10000
                assert count(model) == size and step == ev["step"] == wanted
                assert config["seed"] == seed and config["batch"] == 384 and config["available_trajectories"] == 5162
                assert ev["frozen_weight_hash"] == frozen == run["weight_hash"]
                expected_sha = run["checkpoint"]["sha256"]
                assert digest(file) == expected_sha
                ev["checkpoint_path"] = file
                saved.append({"controller": key, "seed": seed, "parameters": size, "updates": step,
                              "file": str(file.relative_to(out) if design != "original" else Path("..") / file.relative_to(base.parent)),
                              "sha256": expected_sha, "weight_hash": frozen})
                pack[key][seed] = ev
    pack["contact"][0] = read(base / "evaluation/full-contact.json")
    expected = {(case(r), r["id"]) for r in pack["contact"][0]["rows"] if r["mode"] == "normal"}
    for values in pack.values():
        for ev in values.values():
            rows = [r for r in ev["rows"] if r["mode"] == "normal"]
            assert len(rows) == len(expected) == 744 and {(case(r), r["id"]) for r in rows} == expected
            assert ev["settings"]["split"] == "test" and ev["settings"]["cases"] == 24
    (out / "checkpoint_manifest.json").write_text(json.dumps(saved, indent=2) + "\n")
    return pack


def compare(pack, out):
    episodes, per_seed, joint = [], [], defaultdict(list)
    for name, seeds in pack.items():
        for seed, ev in seeds.items():
            rows = [{**r, "controller": name, "updates": ev["step"]} for r in ev["rows"] if r["mode"] == "normal"]
            episodes.extend(rows)
            for suite, group in suites(rows).items():
                metrics = {m: mean(group, m) for m in METRICS}
                per_seed.append({"controller": name, "seed": seed, "suite": suite, "episodes": len(group), **metrics})
                joint[name, suite].extend(group)
    aggregate = {}
    for name, suite in joint:
        rows = [r for r in per_seed if (r["controller"], r["suite"]) == (name, suite)]
        aggregate[name, suite] = {"controller": name, "suite": suite, "seeds": len(rows) if name != "contact" else 0,
                                  "episodes": sum(r["episodes"] for r in rows), **{m: mean(rows, m) for m in METRICS}}
    effects = []
    pairs = (("scaled_A", "original_A"), ("scaled_D", "original_D"), ("scaled_D", "scaled_A"),
             ("scaled_D", "contact"), ("scaled_A", "contact"),
             ("continued_A", "scaled_A"), ("continued_D", "scaled_D"))
    for left, right in pairs:
        if not pack.get(left): continue
        for suite in sorted(s for n, s in joint if n == left):
            right_rows = joint[right, suite]
            if right == "contact":
                right_rows = [{**r, "seed": seed} for seed in pack[left] for r in right_rows]
            value = paired(joint[left, suite], right_rows)
            effects.append({"left": left, "right": right, "suite": suite, **value})
    write_csv(out / "per_seed.csv", per_seed)
    write_csv(out / "success_by_suite.csv", list(aggregate.values()))
    write_csv(out / "paired_differences.csv", effects)
    write_csv(out / "physical_metrics.csv", episodes)
    write_csv(out / "physics_robustness.csv", [r for r in per_seed if r["suite"].startswith("robustness/")])
    return aggregate, effects


@torch.inference_mode()
def timing(model, fixture):
    info = latency(model, fixture)
    trial = fixture.choose(np.array([0]))
    charge = trial.phases[-1][0]
    _, source, regions = trial.phase(charge)
    spec = compile(source)
    samples = []
    policy = Frozen(model)
    history = np.repeat(trial.state[:, None], charge + 2, axis=1)
    actions = np.zeros((1, charge + 2, 2), dtype=np.float32)
    temporal = Temporal.empty(1)
    for i in range(110):
        mark = time.perf_counter_ns()
        observed, previous = observation_history(history, actions, charge)
        raw, _ = policy(observed, previous, trial.geometry, regions, spec, charge, temporal, None, "normal")
        fixed = np.array([0 if x is None else x for x in spec.program.fixed], dtype=np.float32)
        mask = np.array([x is not None for x in spec.program.fixed])
        enforce(raw, fixed, mask)
        if i >= 10: samples.append((time.perf_counter_ns() - mark) / 1e6)
    return {**info, "observation_to_command_ms": float(np.median(samples)),
            "observation_to_command_p95_ms": float(np.quantile(samples, .95)), "samples": len(samples)}


def profile(pack, out):
    torch.set_num_threads(2)
    fixtures = evaluation("test", 24)
    nominal = next(c for c in fixtures if c.suite == "familiar" and c.name == "place_a")
    constrained = next(c for c in fixtures if c.suite == "axis_swap" and c.name == "feasible")
    data = []
    for controller, seeds in pack.items():
        if controller == "contact": continue
        for seed, ev in seeds.items():
            model, _, _, _ = load(ev["checkpoint_path"])
            for label, fixture in (("nominal", nominal), ("feasible_axis_swap", constrained)):
                data.append({"controller": controller, "seed": seed, "fixture": label, "device": "CPU",
                             "machine": platform.machine(), "torch_threads": 2, **timing(model, fixture)})
    write_csv(out / "inference_latency.csv", data)
    return data


def training(base, out, pack):
    entries = []
    selection = []
    for name, seeds in pack.items():
        if name == "contact": continue
        for seed, ev in seeds.items():
            root = base if name.startswith("original") else out / "continuation" if name.startswith("continued") else out
            run = read(root / "runs" / f"{ev['controller']}.json")
            for item in run["history"]:
                entries.append({"controller": name, "id": ev["controller"], "seed": seed, **item})
            if name.startswith("scaled"):
                selection.append({"controller": name, "seed": seed, **run["continuation"]})
    write_csv(out / "training_metrics.csv", entries)
    write_csv(out / "continuation_selection.csv", selection)
    return entries, selection


def compute(out, pack, timeline):
    job, label, state, seconds, resources, start, end, code = (out / "slurm_accounting.tsv").read_text().strip().split("\t")
    assert state == "COMPLETED" and code == "0:0" and "gres/gpu=1" in resources.split(",")
    assert int(seconds) <= 7200
    rows = [{"scope": "H200 allocation", "id": job, "name": label, "seconds": int(seconds),
             "gpu_minutes": int(seconds) / 60, "start": start, "end": end, "resources": resources}]
    for name, seeds in pack.items():
        if not name.startswith(("scaled", "continued")): continue
        for seed, ev in seeds.items():
            history = [r for r in timeline if r["controller"] == name and r["seed"] == seed]
            elapsed = history[-1]["optimizer_interval_seconds"]
            draws = history[-1]["draws"]
            start_at = 0 if name.startswith("scaled") else next(r["optimizer_interval_seconds"] for r in history if r["step"] == 10000)
            rows.append({"scope": "optimizer intervals", "name": name, "seed": seed, "seconds": elapsed-start_at,
                         "updates": ev["step"] if start_at == 0 else ev["step"]-10000, "draws": draws if start_at == 0 else 1250*384})
            rows.append({"scope": "CPU frozen evaluation", "name": name, "seed": seed,
                         "seconds": ev["accounting"]["elapsed_seconds"], "simulator_steps": ev["accounting"]["simulator_steps"]})
    write_csv(out / "compute_accounting.csv", rows)
    return rows[0]


def plot(out, timeline):
    import matplotlib.pyplot as plt

    colors = {"original_A": "#94a3b8", "original_D": "#87bdab", "scaled_A": "#3269a8", "scaled_D": "#127351"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    for ax, metric, title in zip(axes, ("train_mse", "validation_mse"), ("Training", "Validation")):
        for name, color in colors.items():
            for index, seed in enumerate(SEEDS):
                candidates = [r for r in timeline if r["controller"] == name and r["seed"] == seed and r[metric] is not None]
                ax.plot([r["step"] for r in candidates], [r[metric] for r in candidates], color=color,
                        alpha=0.72, label=NAMES[name] if index == 0 else None)
                extension = [r for r in timeline if r["controller"] == name.replace("scaled", "continued") and
                             name.startswith("scaled") and r["seed"] == seed and r["step"] >= 10000]
                if extension: ax.plot([r["step"] for r in extension], [r[metric] for r in extension], color=color, ls="--")
        ax.axvline(10000, color="#787777", linewidth=.8, linestyle=":")
        ax.set(xlabel="Optimizer updates", ylabel="Action MSE", yscale="log", title=title)
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    (out / "plots").mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / "plots" / f"learning-curves.{suffix}", dpi=170)
    plt.close(fig)


def videos(out, pack):
    selected = (
        ("held-out-midpoint", "structural/midpoint/familiar/normal", ("scaled_A", "scaled_D", "contact")),
        ("frozen-structure-edit", "structural_edit/midpoint/familiar/normal", ("original_D", "scaled_D", "contact")),
        ("feasible-axis-swap", "axis_swap/feasible/familiar/normal", ("scaled_A", "scaled_D")),
    )
    clips = {}
    for stem, fixture, names in selected:
        items = []
        for name in names:
            ev = pack[name][0 if name == "contact" else 1741]
            short = {"scaled_A": "Numerical 1.02M", "scaled_D": "Compiled 487K", "original_D": "Compiled 261K",
                     "contact": "Contact-aware classical"}[name]
            items.append((ev["traces"][fixture], short))
        ids = {item[0]["row"]["id"] for item in items}
        assert len(ids) == 1
        path = out / "media" / stem
        clips[stem] = {**render(items, path), "fixture": fixture, "episode_id": ids.pop(),
                       "file": f"media/{stem}.mp4", "seed_for_neural_controllers": 1741}
    (out / "media/manifest.json").write_text(json.dumps(clips, indent=2) + "\n")
    return clips


def report(out, pack, aggregate, effects, timings, allocation, selection, clips):
    from collections import Counter

    def score(name, suite):
        return aggregate[name, suite]["success"]

    def effect(left, right, suite):
        row = next(r for r in effects if (r["left"], r["right"], r["suite"]) == (left, right, suite))
        estimate, low, high = (100 * row[k] for k in ("paired_difference", "lower_95", "upper_95"))
        return f"{estimate:+.1f} pp (95% CI {low:+.1f} to {high:+.1f})"

    def table(names, columns):
        for k in names:
            yield f"| {NAMES[k]} | {SIZES[k]:,} | " + " | ".join(pct(score(k, s)) for s in columns) + " |"

    design = ("original_A", "original_D", "scaled_A", "scaled_D", "contact")
    ratio = SIZES["scaled_D"] / SIZES["scaled_A"]
    reached = all(score(k, "familiar") >= .85 and score(k, "structural") >= .70 for k in ("scaled_A", "scaled_D"))
    d = aggregate["scaled_D", "structural_edit"]
    a = aggregate["scaled_A", "structural_edit"]
    manifest = read(out / "dataset_manifest.json")["splits"]["train"]
    body = ["# V6.1 · Targeted neural capacity scaling", "",
            f"The 487,394-parameter compiled controller reached **{pct(score('scaled_D', 'structural'))}** on held-out "
            f"expressions, compared with **{pct(score('original_D', 'structural'))}** for its 261,170-parameter V6 counterpart "
            f"and **{pct(score('scaled_A', 'structural'))}** for the 1,019,954-parameter numerical controller. "
            f"On the midpoint-to-weighted edit, the scaled compiled and numerical controllers achieved **{pct(d['success'])}** "
            f"and **{pct(a['success'])}**, respectively.", "",
            "## Matched at 10,000 optimizer updates", "",
            "| Controller | Parameters | Familiar | Held-out expressions | Structural edits | Numerical edits | Feasible axis swap | Dependency swap |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *table(design, MAIN), "",
            "Three independent training seeds per neural controller. The same 744 frozen V6 episodes serve each seed and the "
            "classical reference. Each episode must satisfy all mandatory clauses on at least seven of its last eight observations "
            "in every phase. Safety failures persist within a phase. Dependency and numerical edit scores use the same complete-episode criterion.", "",
            "| Paired comparison | Familiar | Held-out expressions | Structural edits |",
            "| --- | ---: | ---: | ---: |"]
    for left, right in (("scaled_A", "original_A"), ("scaled_D", "original_D"), ("scaled_D", "scaled_A"),
                        ("scaled_D", "contact")):
        joined = " | ".join(effect(left, right, suite) for suite in MAIN[:3])
        body.append(f"| {NAMES[left]} minus {NAMES[right]} | {joined} |")
    body += ["", "Intervals use the existing paired bootstrap over training seeds and matched physical-scene clusters. "
             "A zero-width interval for all-zero paired differences describes the observed benchmark. The classical controller has no training seed.", "",
             "## What greater width changed", "",
             f"1. **Capacity and held-out expressions.** Widening the numerical policy changed success by "
             f"{effect('scaled_A', 'original_A', 'structural')}. Widening the compiled policy changed it by "
             f"{effect('scaled_D', 'original_D', 'structural')}.",
             f"2. **Compiled model within its own family.** Familiar success changed by {effect('scaled_D', 'original_D', 'familiar')}. "
             f"Midpoint success was {pct(score('original_D', 'structural/midpoint'))} at 261K and "
             f"{pct(score('scaled_D', 'structural/midpoint'))} at 487K. The complete held-out expression result "
             f"was {pct(score('scaled_D', 'structural'))} against the original V6 70% competency gate.",
             f"3. **487K compiled versus 1.02M numerical.** The compiled result on held-out expressions differs by "
             f"{effect('scaled_D', 'scaled_A', 'structural')}. Frozen feasible-axis performance differs by "
             f"{effect('scaled_D', 'scaled_A', 'axis_feasible')}.",
             f"4. **Frozen structural editability.** With the edited objective active, the final phase alone passed on "
             f"{pct(d['post_edit_success'])} of scaled compiled and {pct(a['post_edit_success'])} of scaled numerical trials. "
             f"Passing every phase gave the structural-edit scores in the main table. The classical controller passed "
             f"{pct(score('contact', 'structural_edit'))} of these episodes."]
    if reached:
        body.append(f"5. **Parameter efficiency.** Both scaled models crossed the V6 85% familiar and 70% structural thresholds. "
                    f"The compiled model used {ratio:.1%} as many parameters. The paired differences show where comparable performance held at these tested sizes.")
    else:
        body.append(f"5. **Parameter efficiency.** The compiled model used {ratio:.1%} as many parameters as the scaled numerical model. "
                    "The scaled comparison fell short of the joint V6 competency criteria of 85% familiar and 70% held-out structural "
                    "success, so the performance difference does not establish parameter efficiency.")
    body += ["", "## Physical robustness", "",
             "| Controller | Unfamiliar physics | Impulse | Observation noise | Motor error | Extrapolated target |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for k in design:
        vals = [pct(score(k, f"robustness/{s}")) for s in ("unfamiliar", "disturbance", "noise", "motor_noise", "extrapolate")]
        body.append(f"| {NAMES[k]} | " + " | ".join(vals) + " |")
    body += ["", "The episode ledger and per-seed metrics include safety, terminal violation, contact, and command enforcement errors.", "",
             "## CPU timing", "",
             "The table averages per-seed batch-one medians with warmed caches and two PyTorch CPU threads. Neural time includes "
             "input marshalling. Observation-to-command latency includes the observation history, runtime execution, neural output, "
             "and deterministic enforcement. The 80 ms period is the simulated control interval.", "",
             "| Controller | Nominal neural (ms) | Nominal observation to command (ms) | Axis swap observation to command (ms) |",
             "| --- | ---: | ---: | ---: |"]
    for k in design[:-1]:
        nominal = [r for r in timings if r["controller"] == k and r["fixture"] == "nominal"]
        axis = [r for r in timings if r["controller"] == k and r["fixture"] == "feasible_axis_swap"]
        body.append(f"| {NAMES[k]} | {mean(nominal, 'neural_marshalling_ms'):.3f} | "
                    f"{mean(nominal, 'observation_to_command_ms'):.3f} | {mean(axis, 'observation_to_command_ms'):.3f} |")
    counts = Counter(r["controller"] for r in selection if r["selected"])
    body += ["", "## Optional continuation at 11,250 updates", "",
             "A fit could continue for 1,250 updates at the original cosine schedule’s final learning rate. Selection used the fixed "
             "validation draws. Action MSE had to improve by at least 3% over the last two validation intervals and 1% in the last interval. "
             "The matched results above always use the 10,000-update checkpoint.", ""]
    if counts:
        body += ["The table compares only the same selected seeds within each controller. Selection counts can differ by controller.", "",
                 "| Controller | Seeds | Familiar matched → continued | Held-out matched → continued | Structural edit matched → continued |",
                 "| --- | --- | ---: | ---: | ---: |"]
        for label in ("continued_A", "continued_D"):
            if not pack.get(label): continue
            matched = label.replace("continued", "scaled")
            seeds = sorted(pack[label])
            values = []
            for suite in MAIN[:3]:
                group = [r for seed in seeds for r in suites([r for r in pack[matched][seed]["rows"] if r["mode"] == "normal"])[suite]]
                values.append(f"{pct(mean(group, 'success'))} → {pct(score(label, suite))}")
            body.append(f"| {NAMES[matched]} | {', '.join(map(str, seeds))} | " + " | ".join(values) + " |")
    else:
        body.append("All six fits ended at the matched budget because none met both validation conditions.")
    body += ["", "## Data, compute, and artifacts", "",
             f"The original training replay contains {manifest['accepted_trajectories']:,} demonstrations, {manifest['transitions']:,} "
             f"transitions and {manifest['unique_physical_states_and_actions']:,} distinct state/action pairs. Both archived replay files "
             f"matched their V6 hashes. The six new fits ran serially on one H200 for **{allocation['gpu_minutes']:.1f} GPU-minutes** "
             f"in Slurm job {allocation['id']}, including any continuations.", "",
             "![Training and validation curves. Dashed segments show qualifying continuations.](plots/learning-curves.png)", "",
             "- [Per seed](per_seed.csv), [aggregate metrics](success_by_suite.csv), [paired effects](paired_differences.csv), "
             "[all physical episodes](physical_metrics.csv), and [physical robustness](physics_robustness.csv)",
             "- [Training curves data](training_metrics.csv), [continuation decisions](continuation_selection.csv), "
             "[inference timing](inference_latency.csv), and [compute accounting](compute_accounting.csv)",
             "- [Dataset manifest](dataset_manifest.json), [frozen checkpoint hashes](checkpoint_manifest.json), and "
             "[reproduction commands](reproduce.md)",
             "- " + ", ".join(f"[{name.replace('-', ' ')}]({row['file']})" for name, row in clips.items()),
             "- [Verified offline W&B archive](wandb/offline.tar.gz)", ""]
    (out / "REPORT.md").write_text("\n".join(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=RESULT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    pack = collect(args.base, args.out)
    aggregate, effects = compare(pack, args.out)
    timings = profile(pack, args.out)
    timeline, selection = training(args.base, args.out, pack)
    allocation = compute(args.out, pack, timeline)
    plot(args.out, timeline)
    clips = videos(args.out, pack)
    report(args.out, pack, aggregate, effects, timings, allocation, selection, clips)
    print(f"V6.1 report written with {len(clips)} synchronized simulator comparisons.", flush=True)


if __name__ == "__main__":
    main()
