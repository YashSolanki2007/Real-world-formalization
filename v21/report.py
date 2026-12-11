"""Produce tables, plots, compute accounting and a scientific report from saved runs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from v21.evaluate import NAMES, mean_ci
from v21.environment import SKILLS


PHYSICAL = {"physical_obstacle", "physical_disturbance"}


def read(path):
    return json.loads(path.read_text())


def outcomes(rows, keep):
    selected = [row for row in rows if keep(row)]
    return mean(row["success"] for row in selected) if selected else 0.


def percentage(n):
    return f"{100*n:.1f}%"


def observed_mean(values, unit="", *, digits=3):
    values = [value for value in values if value is not None]
    return f"{mean(values):.{digits}f}{unit}" if values else "—"


def primitive_counts(rows):
    entered, finished = Counter(), Counter()
    checked = 0
    for row in rows:
        for _, name, value in row.get("transitions", []):
            if name == "ground":
                entered["Navigate"] += 1
            if not name.startswith("transition:"):
                continue
            skill = name.removeprefix("transition:")
            finished[skill] += 1
            checked += ((skill, value) in {("Navigate", "Reach"), ("Reach", "Grasp"), ("Grasp", "Carry"),
                                           ("Grasp", "Done"), ("Carry", "Release"), ("Release", "Done")})
            if value in SKILLS:
                entered[value] += 1
    return entered, finished, checked


def accounting(root):
    results = {}
    for path in (root / "gpu.csv", root / "gpu-baselines.csv"):
        if not path.is_file():
            continue
        with path.open() as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
        utilization = []
        for row in rows:
            try:
                utilization.append(float(row["utilization.gpu [%]"].split()[0]))
            except (KeyError, ValueError):
                continue
        results[path.name] = {"samples": len(utilization), "mean_utilization_percent": mean(utilization) if utilization else None}
    return results


def run(out, models):
    evaluation = read(out / "evaluation.json")
    receipts = {f.stem: read(f) for f in sorted((models / "training").glob("*.json"))}
    runs = evaluation["runs"]
    widths = sorted({r["width"] for r in runs})
    primary = widths[0]
    groups = {method: [r for r in runs if r["method"] == method and r["width"] == primary]
              for method in NAMES if any(r["method"] == method and r["width"] == primary for r in runs)}
    splits = sorted({row["split"] for row in runs[0]["rows"]})
    per_method = {
        method: {split: mean_ci([outcomes(run["rows"], lambda row: row["split"] == split) for run in group]) for split in splits}
        for method, group in groups.items()
    }
    curves = out / "plots"
    curves.mkdir(exist_ok=True)
    figure, ax = plt.subplots(figsize=(10, 4))
    for key, item in receipts.items():
        if item["seed"] != 17:
            continue
        trace = item["curve"]
        ax.plot([r["step"] for r in trace], [r["loss"] for r in trace], label=key.removesuffix("-17"))
    ax.set(xlabel="Optimizer update", ylabel="Training objective (method-specific)", yscale="log")
    ax.legend(fontsize="small", ncol=2)
    figure.tight_layout()
    figure.savefig(curves / "training-curves.png", dpi=180)
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(11, 4.9))
    for method, style in (("A", "s"), ("B", "d"), ("D", "v"), ("E", "o"), ("F", "P"), ("G", "^")):
        if method in per_method:
            ax.plot(splits, [per_method[method][split][0] for split in splits], marker=style, label=method)
    ax.tick_params(axis="x", rotation=34)
    ax.set(ylabel="Independent success rate", ylim=(-.03, 1.05))
    ax.legend(ncol=6)
    figure.tight_layout()
    figure.savefig(curves / "generalization.png", dpi=180)
    plt.close(figure)
    gpu_stats = accounting(models)
    (out / "gpu-summary.json").write_text(json.dumps(gpu_stats, indent=2) + "\n")
    semantic = lambda row: row["split"] not in PHYSICAL
    lines = [
        "# Executable formal blueprints for compositional control", "",
        "## Design", "",
        "A typed DSL resolves selectors and schedules closed-loop skills. The instructor maps grounded geometric "
        "subgoals to physical commands, and the executor turns those commands into bounded actions. The physical-only "
        "models trained on sampled states and commands, separate from all evaluation programs. A separate simulator "
        "evaluator scores the final objects and contents of the gripper. Object colors are structured oracle attributes.", "",
        "```mermaid", "flowchart LR", "    Source[Typed task program] --> VM[DSL runtime]",
        "    Scene[Structured perception] --> VM", "    VM --> Instructor[Instructor]",
        "    Instructor --> Executor[Motor policy]", "    Executor --> Sim[Continuous simulator]",
        "    Sim --> Scene", "    Sim --> Check[Independent final-state checker]", "```", "",
        "## Primary results", "",
        "For each method the means and approximate 95% t intervals summarize the three seeds. Each seed has a disjoint "
        "scene bank. Physical obstacles and velocity disturbances are scored separately from semantic generalization. "
        "The task policies were evaluated frozen. The t interval collapses when all three seeds have identical success "
        "rates. These intervals describe the observed seeds and provide limited information about new scenes.", "",
        "| System | Deployed neural params | Semantic success (95% CI) | New nested selectors | New skill compositions | Structural tasks | Obstacle | Disturbance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, group in groups.items():
        center, low, high = mean_ci([outcomes(row["rows"], semantic) for row in group])
        selected = [per_method[method][split][0] for split in ("unseen_nested", "unseen_composition", "structural",
                                                               "physical_obstacle", "physical_disturbance")]
        tail = " | ".join(percentage(x) for x in selected)
        lines.append(f"| {method} · {NAMES[method]} | {group[0]['parameters']:,} | {percentage(center)} "
                     f"[{percentage(low)}, {percentage(high)}] | {tail} |")
    if all(method in groups for method in ("D", "E", "G")):
        e = [row for run in groups["E"] for row in run["rows"]]
        comparable = all([row["success"] for run in groups[method] for row in run["rows"]] ==
                         [row["success"] for row in e] for method in ("D", "G"))
        if comparable:
            lines.extend(["", "E, D, and G had identical task outcomes. In this benchmark a learned instructor gave no "
                          "success-rate improvement over the classical instructor. G achieved the same result with zero learned "
                          "parameters. The experiment demonstrates reuse of trained motor skills under new symbolic programs."])
    lines.extend(["", "## Diagnostics and efficiency", "",
                  "| System | Familiar | Unseen positions | Unseen colors | Relational | Longer sequences | Mean task time | Contacts with obstacles/bounds |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for method, group in groups.items():
        selected = [per_method[method][split][0] for split in ("familiar", "unseen_positions", "unseen_colors", "relational", "longer_sequence")]
        rows = [row for run in group for row in run["rows"]]
        tail = " | ".join(percentage(x) for x in selected)
        lines.append(f"| {method} | {tail} | {mean(row['seconds'] for row in rows):.1f} s | {sum(row['collisions'] for row in rows)} |")
    lines.extend(["", "Grasp metrics below use pickup episodes. Placement error includes failed placement tasks. Navigation "
                  "and reach errors use the last goal distance recorded for each skill in a task.", "",
                  "| System | Grounding | Any grasp on pickup | Correct grasp on pickup | Placement error | Navigation error | Reach error | Timeouts |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for method, group in groups.items():
        rows = [row for run in group for row in run["rows"]]
        pickups = [row for row in rows if row["correct_object_held"] is not None]
        grounded = [row["grounding_correct"] for row in rows if row["grounding_correct"] is not None]
        values = [percentage(mean(grounded)) if grounded else "—", percentage(mean(row["actual_held"] >= 0 for row in pickups)),
                  percentage(mean(row["correct_object_held"] for row in pickups)),
                  observed_mean((row["placement_error"] for row in rows), " m"),
                  *(observed_mean((row.get("last_skill_errors", {}).get(skill) for row in rows), " m") for skill in ("Navigate", "Reach")),
                  f"{sum(row['runtime_status'].lower() == 'timeout' or row['runtime_status'] == 'TimeoutError' for row in rows)}/{len(rows)}"]
        lines.append(f"| {method} | " + " | ".join(values) + " |")
    lines.extend(["", "Primitive completion and valid transitions are counted from the interpreter trace. Transition validity "
                  "checks whether each recorded transition belongs to the declared skill graph. The command columns measure "
                  "mean absolute deviation from proportional-control reference values during rollouts. Grounding accuracy "
                  "uses the full sequence of reported targets, except the unordered set in the repeat task.", "",
                  "| System | Navigate | Reach | Grasp | Carry | Release | Valid transitions | Instructor command MAE | Motor action MAE | Success given completed primitives¹ |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for method, group in groups.items():
        if method in ("A", "B"):
            continue
        rows = [row for run in group for row in run["rows"]]
        entered, finished, valid = primitive_counts(rows)
        completed = [row for row in rows if row["runtime_status"] == "complete"]
        rates = [f"{finished[skill]}/{entered[skill]}" for skill in SKILLS]
        rates += [f"{valid}/{sum(finished.values())}"]
        rates += [observed_mean(run["timing"].get(key) for run in group) for key in
                  ("instructor_teacher_agreement_mae", "executor_teacher_agreement_mae")]
        rates += [percentage(mean(row["success"] for row in completed)) if completed else "—"]
        lines.append(f"| {method} | " + " | ".join(rates) + " |")
    lines.extend(["", "¹ The interpreter reported completion. An independent final-state check can still fail after a wrong selection."])
    lines.extend(["", "| System | Interpreter per step | Perception per step | Instructor per prediction | Executor per step |",
                  "|---|---:|---:|---:|---:|"])
    for method, group in groups.items():
        fields = [("runtime_seconds", "control_ticks"), ("perception_seconds", "control_ticks"),
                  ("instructor_seconds", "predictions"), ("executor_seconds", "control_ticks")]
        costs = [1e6 * sum(run["timing"][key] for run in group) / max(1, sum(run["timing"][div] for run in group))
                 for key, div in fields]
        lines.append(f"| {method} | " + " | ".join(f"{value:.1f} µs" for value in costs) + " |")
    lines.extend(["", "Per-step costs divide batch wall time by active environments and measure throughput on the local CPU. "
                  "A's end-to-end prediction appears in the instructor column. F's interpreter time includes neural ranking. "
                  "Slurm training used a single H200 in each job. Archived W&B runs and GPU samples are retained with model artifacts.", ""])
    for name, stats in gpu_stats.items():
        if stats["mean_utilization_percent"] is not None:
            lines.append(f"- `{name}` sampled {stats['samples']} GPU observations with {stats['mean_utilization_percent']:.1f}% mean utilization including startup and validation.")
    for job_record in ("slurm-physical.tsv", "slurm-baselines.tsv"):
        path = models / job_record
        if path.is_file():
            for record in path.read_text().splitlines():
                job, status, elapsed, *_ = record.split("|")
                lines.append(f"- Slurm job {job} took {elapsed} and reported {status.lower()}.")
    lines.extend(["", "| System E capacity | Trainable/deployed params | Samples per model per seed | Semantic success | Estimated generalization gap |",
                  "|---|---:|---:|---:|---:|"])
    for width in widths:
        group = [r for r in runs if r["method"] == "E" and r["width"] == width]
        if not group:
            continue
        budget = receipts[f"executor-{width}-{group[0]['seed']}"]["samples"]
        familiar = mean(outcomes(r["rows"], lambda row: row["split"] == "familiar") for r in group)
        unseen = mean(outcomes(r["rows"], lambda row: semantic(row) and row["split"] != "familiar") for r in group)
        success = mean(outcomes(r["rows"], semantic) for r in group)
        lines.append(f"| Width {width} | {group[0]['parameters']:,} | {budget:,} | {percentage(success)} | {percentage(familiar-unseen)} |")
    lines.extend(["", "| Training | Seeds with receipts | Total task demonstrations | Total simulator transitions for training | Total optimizer wall time |",
                  "|---|---:|---:|---:|---:|"])
    for label, receipt_set in [("Physical skills (all capacities)", [r for r in receipts.values() if "stage" in r]),
                               *((method, [r for r in receipts.values() if r.get("method") == method]) for method in ("A", "B", "F"))]:
        if receipt_set:
            lines.append(f"| {label} | {len({r['seed'] for r in receipt_set})} | {sum(r.get('episodes',0) for r in receipt_set):,} | "
                  f"{sum(r.get('environment_interactions',0) for r in receipt_set):,} | {sum(r['wall_seconds'] for r in receipt_set):.1f} s |")
    lines.extend(["", "Physical skill targets come from hand-designed proportional experts evaluated against sampled "
                  "physical inputs. They incur synthetic supervision, listed above per model, and zero simulator transitions "
                  "during training. A, B, and F see task-level expert demonstrations. Their data and parameter budgets differ, "
                  "so neural-vs-symbolic scores describe this protocol rather than an equal-data capacity comparison.", ""])
    if (out / "diagnostics.json").is_file():
        diagnostic = read(out / "diagnostics.json")
        lines.extend(["## Sample budget and familiar program checks", "",
                      "| System E capacity | Samples per stage per seed | Semantic success (95% CI) |",
                      "|---|---:|---:|"])
        for width in widths:
            samples = [sample for sample in diagnostic["sample_checkpoints"] if sample["result"]["width"] == width]
            for budget in sorted({sample["samples_per_model"] for sample in samples}):
                center, low, high = mean_ci([outcomes(sample["result"]["rows"], semantic) for sample in samples
                                             if sample["samples_per_model"] == budget])
                lines.append(f"| Width {width} | {budget:,} | {percentage(center)} [{percentage(low)}, {percentage(high)}] |")
        lines.extend(["", "The primary program strings were disjoint from the neural training strings. To measure syntax "
                      "shift separately, A and B also received the exact training syntax for four familiar tasks on held-out "
                      "scenes. This is a diagnostic for the strength of the neural baselines under their own training protocol.", "",
                      "| System | Familiar exact-template successes | Same tasks with primary syntax |",
                      "|---|---:|---:|"])
        for method in ("A", "B"):
            matched = [r for run in diagnostic["matched_training_templates"] if run["method"] == method for r in run["rows"]]
            names = {r["case"] for r in matched}
            primary_rows = [r for run in groups[method] for r in run["rows"] if r["case"] in names]
            lines.append(f"| {method} | {sum(r['success'] for r in matched)}/{len(matched)} | "
                         f"{sum(r['success'] for r in primary_rows)}/{len(primary_rows)} |")
        if all(not row["success"] for run in diagnostic["matched_training_templates"] for row in run["rows"]):
            lines.extend(["", "Both neural task baselines failed on familiar templates. They cannot establish a general "
                          "advantage over a competent neural policy at comparable capacity. F tests target selection more "
                          "directly because it shares the physical stack with E."])
        lines.append("")
    lines.extend(["## Edits and failure analysis", ""])
    edits = [row for row in evaluation["edits"] if row["width"] == primary]
    live = evaluation["live_edit"]
    lines.append(f"Both versions met the independent goal for {sum(e['paired_success'] and e['same_initial_scene'] for e in edits)}/{len(edits)} paired edits from identical scenes.")
    if live is not None:
        if live["edit_applied"]:
            lines.append(f"The live edit was applied at the reach boundary on tick {live['edit_tick']}. "
                         f"Original goal met **{live['original_success']}**. Edited goal met **{live['edited_success']}**.")
    lines.append("")
    for method, group in groups.items():
        rows = [row for run in group for row in run["rows"]]
        failures = Counter(row["error"] or ("independent goal failed" if row["runtime_status"] == "complete"
                                            else row["runtime_status"]) for row in rows if not row["success"])
        grounding = [row for row in rows if row["grounding_correct"] is True]
        text = ", ".join(f"{reason} ({n})" for reason, n in failures.most_common(4)) or "none"
        accuracy = percentage(mean(row["success"] for row in grounding)) if grounding else "unavailable"
        lines.append(f"- **{method}** · Success given correct grounding {accuracy}. Failures {text}.")
    lines.extend(["", "The implementation demonstrates execution for these authored task families with oracle "
                  "perception. Physics includes a continuous rotary/prismatic arm and simple geometric grasp constraints. "
                  "The physical controller is local and can fail when a wall blocks a path. Training draws and test "
                  "programs do not establish generalization to arbitrary physical mechanisms or real robots.", "",
                  "## Artifacts", "", "- [Reproduction instructions](../../v21/README.md)",
                  "- [DSL reference](../../v21/DSL.md)", "- [Training curves](plots/training-curves.png)",
                  "- [Generalization plot](plots/generalization.png)", "- [Raw evaluation](evaluation.json)",
                  "- [Per-split uncertainty](scores.json)"])
    if (out / "videos").exists():
        lines.extend(f"- [{path.stem.replace('-', ' ')}](videos/{path.name})" for path in sorted((out / "videos").glob("*.gif")))
    (out / "scores.json").write_text(json.dumps(per_method, indent=2) + "\n")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    args = cli.parse_args()
    run(args.out, args.models)


if __name__ == "__main__":
    main()
