"""Summarize V24 training, skill gates and only the qualified course runs."""

import argparse
from collections import Counter
import csv
import json
from math import prod
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def aggregate(rows):
    return sum(row["success"] for row in rows), len(rows)


def rate(rows):
    a, b = aggregate(rows)
    return a/b if b else float("nan")


def label(rows):
    a, b = aggregate(rows)
    return f"{a}/{b}" if b else "—"


def filtered(rows, group):
    return [row for row in rows if row["group"] == group]


def report(root):
    records, training = [], {}
    for path in sorted(root.glob("*/*.json")):
        if path.name.endswith(".replay.json"):
            continue
        run = json.loads(path.read_text())
        if path.name == "run.json":
            training[path.parent.name] = run
        elif isinstance(run, dict) and "results" in run:
            records.append((path, run))
    gate = [(path, r) for path, r in records if r["stage"] == "gate"]
    courses = [(path, r) for path, r in records if r["stage"] == "course"]
    transitions = [(path,r) for path,r in records if r["stage"]=="transition"]
    learned = root/"task-pilots-calibrated/qualified-heldout.json"
    task_trials = json.loads(learned.read_text()) if learned.is_file() else []
    lines = [
        "# V24 · Executable blueprints for Unitree Go1",
        "",
        "The robot is the articulated 12-actuator MuJoCo Playground Go1. Training changes joint targets through the official "
        "position-actuation interface. The typed runtime selects the active skill and grounds a geometric target. "
        "The networks see current physical state and the local goal or command.",
        "",
        "## Skill gates",
        "",
        "The gates require 95% success separately on Move, Turn and Stand and 90% on the four-skill familiar composition. "
        "Long-course results use frozen checkpoints. The evaluation reports failures even when a controller misses a gate.",
        "",
        "| Run | Move | Turn | Stand | Four-skill transitions | Qualified |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    direct = next((r for p,r in courses if p.parent.name=="direct-dagger-17" and r["terrain"]=="flat_terrain"),None)
    staged = next((r for p,r in courses if p.parent.name=="ppo-instructor-17" and r["terrain"]=="flat_terrain"),None)
    if direct and staged:
        last = lambda r: [x for x in filtered(r["results"],"composition") if x["skills"]==20]
        lines[4:4] = [
            f"On flat 20-skill courses, the single-controller DSL system scored {label(last(direct))} and the "
            f"staged PPO system scored {label(last(staged))}. They used 46,116 and 44,718 deterministic-path neural "
            "parameters, respectively. The single controller learned from teacher-labeled simulator interactions with "
            "dataset aggregation. The staged system used a separate PPO curriculum. This is a practical comparison at "
            "similar deployed sizes with different supervision.", "",
        ]
    for path, record in gate:
        rows = record["results"]
        keys = ("move", "turn", "stand", "familiar")
        groups = [filtered(rows, group) for group in keys]
        qualified = all(rate(g) >= t for g, t in zip(groups, (.95,.95,.95,.9)))
        lines.append(f"| [{path.parent.name}/{path.stem}]({path.relative_to(root)}) | "
                     + " | ".join(label(g) for g in groups)+f" | {'Yes' if qualified else 'No'} |")
    if courses:
        length_set = (1, 2, 4, 6, 8, 10, 15, 20)
        lines.extend(["", "## Frozen course composition", "", "Cells are successful courses over total courses.",
                      "", "| Run | " + " | ".join(map(str, length_set))+" |", "|---|"+"---:|"*len(length_set)])
        figure, (axis, rough_axis) = plt.subplots(1,2,sharey=True,figsize=(12.4,4.4),
                                                  gridspec_kw={"width_ratios":(1.37,1.)})
        primary_curves = {"direct-dagger-17":"C · Single neural control", "ppo-instructor-17":"E · PPO stack",
                          "tracking-17":"D · Geometric instructor", "instructor-17":"E · Distilled motor"}
        for path, record in courses:
            rows = filtered(record["results"], "composition")
            groups = [[r for r in rows if r["skills"] == k] for k in length_set]
            name = f"{record['method']} {path.parent.name} ({record['terrain']})"
            if record["terrain"] == "flat_terrain":
                if path.parent.name in primary_curves and record["method"] != "G":
                    axis.plot(length_set,[rate(g) for g in groups],marker="o",label=primary_curves[path.parent.name])
            else:
                if path.parent.name in primary_curves:
                    rough_axis.plot(length_set,[rate(g) for g in groups],marker="o",label=primary_curves[path.parent.name])
            lines.append(f"| [{name}]({path.relative_to(root)}) | "+" | ".join(label(g) for g in groups)+" |")
            matched = next((g for _, g in gate if g["hashes_after"] == record["hashes_after"]
                            and g["seed"] == record["seed"]), None)
            if matched is not None and path.parent.name=="ppo-instructor-17" and record["terrain"]=="flat_terrain":
                individual = [r for r in matched["results"] if r["group"] in ("move", "turn", "stand")]
                p = rate(individual)
                axis.plot(length_set, [p**k for k in length_set], "--", alpha=.45, color="#4b5563",
                          label="E · Independent skills")
        if task_trials:
            groups = [[r for r in task_trials if r["length"] == k] for k in length_set]
            lines.append(f"| [B learned transition manager]({learned.relative_to(root)}) | "+" | ".join(label(g) for g in groups)+" |")
            axis.plot(length_set,[rate(g) for g in groups],marker="s",linewidth=2.1,label="B learned transition manager")
        axis.set(title="Flat terrain", ylabel="Complete success rate", ylim=(-.05,1.05))
        rough_axis.set_title("Rough terrain transfer")
        for panel in (axis,rough_axis):
            panel.set(xlabel="Number of requested skills",xticks=length_set)
            panel.legend(fontsize="small")
        figure.tight_layout()
        figure.savefig(root/"course-length.png", dpi=175)
        plt.close(figure)
        lines.extend(["", "The dashed traces use the per-skill gate rate raised to the course length. "
                      "The gate completed at ceiling for several models, so the independence reference can overstate long-course reliability. "
                      "The four-step gate covers only a subset of pairwise transitions.",
                      "", "| Run | Familiar | Higher speed and longer dwell | Geometry shift | Reverse composition | Branch and repeat | Paired edits | Live edits | Mean skills completed |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for path, record in courses:
            rows = record["results"]
            kinds = ("familiar", "numeric_ood", "layout", "reverse", "structural")
            pairs = {r["group"]: r for r in rows if r["group"].startswith(("pair_", "live_"))}
            edits = [sum(pairs[f"{prefix}_{i}_a"]["success"] and pairs[f"{prefix}_{i}_b"]["success"] for i in range(n))
                     for prefix, n in (("pair", 4), ("live", 3))]
            lines.append(f"| {record['method']} {path.parent.name} ({record['terrain']}) | " + " | ".join(label(filtered(rows, k)) for k in kinds)
                         + f" | {edits[0]}/4 | {edits[1]}/3 | {mean(r['passed']/r['skills'] for r in rows):.1%} |")
        lines.append("")
        lines.append("The higher-speed eval uses explicit 0.93–1.10 m/s setpoints. Those speeds lie within the PPO motor curriculum's range and above most of the compact student's demonstration speeds.")
        for name, run in courses:
            if name.parent.name == "ppo-instructor-17" and run["method"] == "E":
                edits = {r["group"]:r for r in run["results"]}
                a,b = edits["pair_1_a"],edits["pair_1_b"]
                lines.append(f"The all-PPO stack's speed edit from 0.4 to 0.8 m/s changed observed mean cruise speed from "
                             f"{a['cruise_speed']:.2f} to {b['cruise_speed']:.2f} m/s. "
                             "Its 180-degree turn and inserted-waypoint pair both included a fall. All three live edits passed.")
    lines.extend(["", "## Task policy diagnostics", "",
                  "| Pilot | Task policy | Parameters | Familiar successes | Qualified |",
                  "|---|---|---:|---:|---:|"])
    for path in sorted(root.glob("task-pilots*/task-pilots.json")):
        trial = json.loads(path.read_text())
        for method, metrics in trial["methods"].items():
            lines.append(f"| [{path.parent.name}]({path.relative_to(root)}) | {method} | {metrics['parameters']:,} | "
                         f"{metrics['success']}/{metrics['count']} | {'Yes' if metrics['gate'] else 'No'} |")
    if task_trials:
        match = next((r for path,r in courses if path.parent.name=="instructor-17" and path.name=="course-E.json"), None)
        if match is not None:
            expected = {r["seed"]:r["success"] for r in filtered(match["results"],"composition") if r["skills"]==20}
            compared = {r["seed"]:r["success"] for r in task_trials if r["length"]==20}
            if set(expected) != set(compared):
                raise ValueError("B and E long-course scenes do not match.")
            e_only = sum(expected[k] and not compared[k] for k in expected)
            b_only = sum(compared[k] and not expected[k] for k in expected)
            lines.extend(["", f"On matched 20-skill scenes, E solved {sum(expected.values())}/20 and B solved "
                          f"{sum(compared.values())}/20. The paired outcomes included {e_only} E-only successes and "
                          f"{b_only} B-only successes. Both used the same frozen instructor, gain and motor. "
                          "B learned when to advance along a typed flat program tape, with fixed instruction ordering and deterministic waypoint grounding. "
                          "This probes learned transition timing, with general learned task interpretation left open."])
    if transitions:
        lines.extend(["", "## Independent transition checks", "",
                      "Cells show completion of the second skill given independent completion of the first, using different "
                      "layouts from the main courses.", "",
                      "| Method | Move→Move | Move→Turn | Move→Stand | Turn→Move | Turn→Turn | Turn→Stand | Stand→Move | Stand→Turn | Stand→Stand | 20-skill transition-product reference |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        names=("Move","Turn","Stand")
        edges=[f"{a}>{b}" for a in names for b in names]
        for path,run in transitions:
            outcomes={key:[r for r in filtered(run["results"],key) if r["passed"]>=1] for key in edges}
            conditional={key:rate(rows) for key,rows in outcomes.items()}
            matched=next((x for _,x in courses if x["terrain"]=="flat_terrain" and x["hashes_after"]==run["hashes_after"]
                          and x.get("residual_gain",1.)==run.get("residual_gain",1.)),None)
            if matched is None:
                continue
            predictions=[]
            for piece in (r for r in filtered(matched["results"],"composition") if r["skills"]==20):
                seq=["Turn" if step[0]=="Face" else step[0] for step in piece["expectations"]]
                first=mean(sum(r["passed"]>=1 for r in filtered(run["results"],k))/len(filtered(run["results"],k))
                           for k in edges if k.startswith(seq[0]+">"))
                predictions.append(first * prod(conditional[f"{a}>{b}"] for a,b in zip(seq,seq[1:])))
            cells=" | ".join(label(outcomes[k]) for k in edges)
            lines.append(f"| [{run['method']} {path.parent.name}]({path.relative_to(root)}) | {cells} | {mean(predictions):.1%} |")
        lines.extend(["", "The transition-product estimate treats the measured pairwise success rates as independent and "
                      "maps Face to Turn. Longer courses can accumulate history, large rotations and layout error that "
                      "two-skill episodes miss."])
    lines.extend(["", "## Physical and compute diagnostics", "",
                  "| Run | Falls | Mean command tracking error (m/s) | Mean yaw-rate MAE (rad/s) | Mean work proxy (J) | Mean duration (s) | Inference per active tick | Interpreter per active tick |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for path, r in records:
        rows = r["results"]
        n = sum(t["control_ticks"] for t in r["timings"])
        usec = lambda key: 1e6*sum(t[key] for t in r["timings"])/max(n,1)
        lines.append(f"| {path.parent.name}/{path.stem} | {sum(row['status']=='fall' for row in rows)} | "
                     + " | ".join(f"{mean(row[key] for row in rows):.3f}" for key in
                                  ("speed_mae", "yaw_rate_mae", "energy_proxy", "duration"))
                     + f" | {usec('inference_seconds'):.1f} µs | {usec('runtime_seconds'):.1f} µs |")
    lines.extend(["", "| Training run | Actor parameters | Current-stage simulator interactions | Training seconds |",
                  "|---|---:|---:|---:|"])
    for name, r in training.items():
        lines.append(f"| {name} | {r['parameters']:,} | {r.get('actual_steps',r.get('simulator_interactions',0)):,} | "
                     f"{r.get('wall_seconds', r.get('optimizer_seconds', 0)):.1f} |")
    lines.extend(["", "| Frozen course run | Motor params | Instructor params | Direct params | Active mean-path params |",
                  "|---|---:|---:|---:|---:|"])
    for path, r in courses:
        counts = r.get("parameter_counts")
        if counts:
            values = [c["deterministic"] for c in counts]
            lines.append(f"| {path.parent.name}/{path.stem} | " + " | ".join(f"{v:,}" for v in (*values, sum(values)))+" |")
    for path in sorted(root.glob("*/gpu.csv")):
        with path.open() as stream:
            values = list(csv.reader(stream))
        if len(values) > 1:
            utilization = [float(r[2].strip().removesuffix("%")) for r in values[1:] if "%" in r[2]]
            memory = [float(r[3].strip().removesuffix("MiB")) for r in values[1:] if "MiB" in r[3]]
            if utilization and memory:
                lines.append(f"- {path.parent.name} recorded {len(utilization)} GPU samples, "
                             f"{mean(utilization):.1f}% mean utilization and {max(memory):,.0f} MiB sampled peak memory.")
    for path, run in gate:
        failures = Counter(r["status"] for r in run["results"] if not r["success"])
        if failures:
            lines.append(f"- {path.parent.name}/{path.stem} · " + ", ".join(f"{k.replace('_', ' ')} ({v})" for k,v in failures.most_common()))
    if (root/"slurm.tsv").is_file():
        lines.extend(["", "### H200 accounting", ""])
        for line in (root/"slurm.tsv").read_text().splitlines():
            job, state, duration, *_ = line.split("|")
            lines.append(f"- Slurm job {job} finished with `{state}` in {duration}.")
    jump = root/"dynamics/jump-pilot.json"
    if jump.is_file():
        x = json.loads(jump.read_text())
        rows = x["holdout"]
        lines.extend(["", "## Jump feasibility", "",
                      f"The actuator-only pilot obtained genuine takeoff on {sum(r['takeoff'] for r in rows)}/{len(rows)} "
                      f"held-out starts and a stable landing on {sum(r['stable_landing'] for r in rows)}/{len(rows)}. "
                      "The benchmark therefore retains the core skill set. The pilot uses an open-loop crouch and extension, "
                      "and provides no evidence about a trained jump policy.", "",
                      "- [Jump sweep and held-out outcomes](dynamics/jump-pilot.json)"])
    lines.extend(["", "## Scope", "",
                  "Move is a single locomotion skill with forward and reverse commands. Turn controls yaw and Stand requests "
                  "neutral stabilization for a specified duration. Separate walk and trot labeling needs gait-specific validation. "
                  "Fall recovery remains unevaluated here.", "",
                  "The public reference is a published third-party joystick actor. Its full training cost predates V24. Distilled "
                  "variants use additional teacher supervision. Any comparison between those variants and PPO-only controllers "
                  "must account for the warm start.", "",
                  "These runs use one primary training seed with multiple held-out scenes. The task comparisons cover a "
                  "learned transition pilot and a handwritten Python task-list baseline with matched physical checkpoints. "
                  "The A pilot failed its familiar gate. A competent model-based whole-body baseline is still missing. "
                  "The rough terrain results are a test of transfer from flat-terrain training.", "",
                  "- [Reproduction and source](../../v24/README.md)"])
    if courses:
        lines.append("- [Course length plot](course-length.png)")
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    report(cli.parse_args().root)
