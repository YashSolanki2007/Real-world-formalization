"""Generate a self-contained Markdown report from the completed evaluation."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

from .strategy import EDIT_PAIRS

VARIANTS = "ABCDE"
NAMES = {"A": "Compact goal", "B": "Natural language", "C": "Formal", "D": "Formal + action KL",
         "E": "Formal + abstract KL"}
SPLITS = ("iid", "layout", "composition", "longer", "larger")


def load(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    results = defaultdict(list)
    with gzip.open(folder / "summary.jsonl.gz", "rt") as handle:
        for line in handle:
            item = json.loads(line)
            results[item["config"]["run"].split("-", 1)[0]].append(item)
    return manifest, results


def group_primary(runs):
    primary = defaultdict(list)
    for run in runs["primary"]:
        primary[run["config"]["variant"]].append(run)
    return dict(primary)


def pct(value):
    return f"{100 * value:.1f}%" if value is not None else "—"


def number(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def value(rows, func):
    entries = [v for row in rows if (v := func(row)) is not None]
    return mean(entries) if entries else None


def band(rows, func):
    entries = [v for row in rows if (v := func(row)) is not None]
    if not entries:
        return "—"
    return pct(mean(entries)) + (f" ± {100 * stdev(entries):.1f} pp" if len(entries) > 1 else "")


def pp(value):
    return f"{100 * value:+.1f} pp"


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |",
                      *["| " + " | ".join(map(str, fields)) + " |" for fields in rows]])


def report(folder):
    manifest, groups = load(folder)
    primary = group_primary(groups)
    if any(len(primary.get(kind, [])) != len(manifest["seeds"]) for kind in VARIANTS):
        raise ValueError("Primary runs are incomplete")
    complete = json.loads((folder / "complete.json").read_text())
    symbolic = json.loads((folder / "symbolic.json").read_text())
    selection = json.loads((folder / "pilot-selection.json").read_text())
    protocol = primary["A"][0]["config"]
    jobs = ", ".join(str(job) for job in complete["slurm_jobs"] if job)
    doc = ["# Formal strategy–conditioned neural world models",
           f"Slurm jobs {jobs} used one {complete['gpu']} at a time. "
           f"The complete protocol took {complete['protocol_wall_seconds']/60:.1f} minutes, "
           "including data preparation, profiling, training, and evaluation. "
           f"Model seeds were {', '.join(map(str, manifest['seeds']))}.",
           "## Main results",
           "Greedy evaluation executed the neural policy in the true environment with completion and constraints audited "
           "by the verifier. Percentages are means ± seed standard deviation in percentage points. Each seed used the "
           f"same {manifest['test_episodes_per_split']} initial layouts per split. Success requires goal completion and "
           "strategy compliance.",
           markdown_table(["Variant", "IID", "Layout OOD", "Composition", "Longer", "10×10"],
                          [[f"{kind} {NAMES[kind]}", *[band(primary[kind], lambda r: r["raw"][s]["success"]) for s in SPLITS]]
                           for kind in VARIANTS] +
                          [["Symbolic planner", *[pct(symbolic[s]["success"]) for s in SPLITS]]]),
           markdown_table(["Variant", "IID goal", "IID compliance", "Hard violations", "Ordered tasks respected",
                           "Mean steps", "Expert length ÷ policy length on successes"],
                          [[kind, *[pct(value(primary[kind], lambda r: r["raw"]["iid"][key])) for key in
                            ("goal", "compliance", "hard_violation", "order_ok")],
                            *[number(value(primary[kind], lambda r: r["raw"]["iid"][key]), 2) for key in
                              ("steps", "path_efficiency")]] for kind in VARIANTS]),
           "Expert efficiency uses the randomized demonstration length, so a shorter successful policy path can exceed 1.",
           "## Research questions",
           "Matched differences below use the same training seed, data, test layouts, and optimizer budget. "
           "Three seeds support a preliminary comparison and leave substantial uncertainty for small effects."]
    for lhs, rhs, question in (
            ("C", "A", "Formal conditioning versus compact goal prediction"),
            ("C", "B", "Formal versus equivalent natural language"),
            ("D", "C", "Action KL versus formal conditioning alone"),
            ("E", "D", "Abstract KL versus action KL")):
        l, r = primary[lhs], {row["config"]["seed"]: row for row in primary[rhs]}
        deltas = []
        for split in ("iid", "composition"):
            scores = [item["raw"][split]["success"] - r[item["config"]["seed"]]["raw"][split]["success"] for item in l]
            deltas.append(f"{split} {pp(mean(scores))} (per seed {', '.join(pp(x) for x in scores)})")
        doc.append(f"- **{question}.** {', '.join(deltas)}.")
    yield_d = value(primary["D"], lambda r: r["diversity"]["distinct_successes"])
    yield_e = value(primary["E"], lambda r: r["diversity"]["distinct_successes"])
    diversity_d = value(primary["D"], lambda r: r["diversity"]["unique_given_success"])
    diversity_e = value(primary["E"], lambda r: r["diversity"]["unique_given_success"])
    entropy_d = value(primary["D"], lambda r: r["dynamics"]["conditional_path_entropy"])
    entropy_e = value(primary["E"], lambda r: r["dynamics"]["conditional_path_entropy"])
    edited_d = mean(edit["paired"]["edited_success"] for row in primary["D"] for edit in row["editing"].values())
    changed_d = mean(edit["paired"]["appropriate_change"] for row in primary["D"] for edit in row["editing"].values())
    doc.extend([
        f"- **Abstract KL and diversity.** E yielded {yield_e:.2f} distinct successful paths per layout versus "
        f"{yield_d:.2f} for D. The uniqueness fraction among successful rollouts was {pct(diversity_e)} for E "
        f"and {pct(diversity_d)} for D. Conditional action entropy was {entropy_e:.3f} nats for E and "
        f"{entropy_d:.3f} for D. Assess path freedom using the conditional measures alongside success yield.",
        f"- **Frozen editing.** Model D succeeded after {pct(edited_d)} of edits. The appropriate-change rate "
        f"was {pct(changed_d)} across the seven edit types. "
        "The stricter appropriate-change metric requires successful "
        "execution after editing, a changed action sequence, and failure of the original execution under the revised strategy.",
        "- **Causal use of prompts.** Blank, shuffled, contradictory, and single-parameter interventions compare the "
        "same neural models under sequenced prompt changes. The equivalent-rendering control measures sensitivity to surface form.",
        "- **Planner distillation.** All variants learned from BFS demonstrations. KL variants additionally received "
        "the reference computed with exact traversability distances. Raw-policy differences on unseen layouts and "
        "combinations measure transfer with this common teacher. An independent source of demonstrations would help "
        "isolate dependence on the teacher.",
        "- **Inference guidance.** The primary results and editing experiments used only learned action logits. The "
        "separate score-guided evaluation below reports the additional performance of the symbolic scoring rule at inference.",
        "## Paired strategy edits with frozen weights",
        f"Each seed used {manifest['pairs_per_edit']} pairs per edit, with identical initial states, matched random numbers, "
        "and the same rollout cap. The natural-language and compact controls received equivalent edits. There were zero "
        "additional training samples, gradient updates, or test-time optimization. Compliance measures invariants and "
        "quantity overshoot. Edited success also requires exact target completion.",
        markdown_table(["Variant","Original success","Edited success","Edited compliance","Unchanged invariants",
                        "Appropriate change","Any action-sequence change"],
                       [[kind,*[pct(mean(value(primary[kind], lambda r: r["editing"][label]["paired"][metric])
                                         for label in EDIT_PAIRS)) for metric in
                                ("original_success", "edited_success", "counterfactual_compliance",
                                 "unchanged_invariant_retention", "appropriate_change", "behavior_changed")]]
                        for kind in VARIANTS]),
        "Each cell below gives edited success / appropriate change.",
        markdown_table(["Edit", *VARIANTS],
                       [[label, *[" / ".join(pct(value(primary[kind], lambda r: r["editing"][label]["paired"][metric]))
                                                 for metric in ("edited_success", "appropriate_change"))
                                  for kind in VARIANTS]] for label in EDIT_PAIRS]),
        "The following sensitivity matrix shows Model D after minus before. Deposits and steps are changes in their raw units.",
        markdown_table(["Edit", "Success", "Compliance", "Restricted entered", "Red deposits", "Green deposits",
                        "Blue deposits", "Steps"],
                       [[label, *[pp(value(primary["D"], lambda r: r["editing"][label]["delta"][m]))
                                  for m in ("success", "compliance", "restricted_entered")],
                         *[number(value(primary["D"], lambda r: r["editing"][label]["delta"][m]), 2)
                           for m in ("collected_red", "collected_green", "collected_blue", "steps")]]
                        for label in EDIT_PAIRS]),
        "Removing a distance preference can leave both trajectories valid. Its appropriate-change rate should be read "
        "alongside the step and path metrics. The JSONL contains paired intervention statistics, invariant and unchanged-goal "
        "retention, and model-specific metric changes for all edits.",
        "## Causal and guided evaluations",
        "The causal success deltas use the original strategy as the verifier target. The contradictory-prompt column "
        "next measures success against the substituted strategy.",
        markdown_table(["Variant","Blank Δ","Shuffle Δ","Contradict Δ","Contradict supplied","One field Δ",
                        "Remove invariant Δ","Equivalent wording Δ"],
                       [[kind, *[pp(value(primary[kind], lambda r: r["causal"][inter]["delta_success"]))
                                 for inter in ("blank", "shuffle", "contradict")],
                         pct(value(primary[kind], lambda r: r["causal"]["contradict"]["success_under_supplied_prompt"])),
                         *[pp(value(primary[kind], lambda r: r["causal"][inter]["delta_success"]))
                           for inter in ("one_parameter", "remove_invariant", "equivalent")]]
                        for kind in VARIANTS]),
        markdown_table(["Model D", "IID", "Composition"],
                       [["Learned policy", *[band(primary["D"], lambda r: r["raw"][s]["success"]) for s in ("iid","composition")]],
                        ["Score-guided", *[band(primary["D"], lambda r: r["guided"][s]["success"]) for s in ("iid","composition")]]]),
        "## Dynamics and rollout diversity",
        "Teacher-forced NLL is the summed per-step NLL over the stochastic heads. Exact state requires all 100 "
        "padded grid cells, agent position, held color, and three deposit counts to match. The impossible-transition "
        "rate checks whether any primitive action can yield the greedy decoded prediction from the same true state. "
        "Action consistency checks the actual action selected by the neural policy. Recursive decoding conditions "
        "on recorded expert actions and feeds its own predicted observations back into the model.",
        markdown_table(["Variant", "Action acc.", "Exact state", "Cell acc.", "State NLL", "Impossible", "Consistent",
                        "H1 exact", "H5 exact", "H10 exact", "H20 exact"],
                       [[kind, *[pct(value(primary[kind], lambda r: r["dynamics"][m])) for m in
                                 ("action_accuracy","state_accuracy_exact","state_accuracy_grid")],
                         number(value(primary[kind], lambda r: r["dynamics"]["joint_state_nll"]),2),
                         *[pct(value(primary[kind], lambda r: r["dynamics"][m])) for m in
                           ("physically_impossible","action_state_consistency")],
                         *[pct(value(primary[kind], lambda r: r["dynamics"]["multistep"][str(h)].get("exact")))
                           for h in (1,5,10,20)]] for kind in VARIANTS]),
        "Entropy and invalid mass are measured on the IID teacher-state sample. Distinct successes count unique action "
        "sequences across eight stochastic rollouts per layout. Success yield and uniqueness separate improved success "
        "from a change in diversity conditional on success.",
        markdown_table(["Variant", "Action H", "Abstract H", "Action H given abstract", "Reverse KL", "Invalid mass",
                        "Sampled success", "Distinct successes / layout", "Unique fraction among successes"],
                       [[kind, *[number(value(primary[kind], lambda r: r["dynamics"][m])) for m in
                                 ("action_entropy","abstract_entropy","conditional_path_entropy","reverse_kl")],
                         pct(value(primary[kind], lambda r: r["dynamics"]["invalid_mass"])),
                         pct(value(primary[kind], lambda r: r["diversity"]["sample_success"])),
                         number(value(primary[kind], lambda r: r["diversity"]["distinct_successes"]),2),
                         pct(value(primary[kind], lambda r: r["diversity"]["unique_given_success"]))] for kind in VARIANTS]),
        "## KL pilot and sample efficiency",
        "Pilot settings share an optimizer budget. Selection maximized validation rollout success, then compliance, "
        "then teacher action accuracy. The primary protocol kept β = 0.1 prespecified.",
        markdown_table(["β", "Direction", "Validation success", "Validation compliance", "Action accuracy", "Action reverse KL"],
                       [[f"{run['config']['beta']:g}", run["config"]["regularizer"],
                         pct(run["validation_task"]["success"]), pct(run["validation_task"]["compliance"]),
                         pct(run["final_validation"]["action_accuracy"]), number(run["final_validation"]["reverse_kl"])]
                        for run in groups["pilot"]]),
        f"Selected nonzero reverse-KL coefficient was **{selection['best_nonzero_reverse_beta']:g}**.",
    ])
    if groups["selected"]:
        run = groups["selected"][0]
        doc.append(f"Its matched full-budget seed had {pct(run['raw']['iid']['success'])} IID and "
                   f"{pct(run['raw']['composition']['success'])} compositional success.")
    if groups["samples"]:
        sample_cells = {}
        for run in groups["samples"] + groups["primary"]:
            config = run["config"]
            if config["seed"] == manifest["seeds"][0] and config["variant"] in "ABCD":
                sample_cells[(config["fraction"], config["variant"])] = " / ".join(
                    pct(run["raw"][s]["success"]) for s in ("iid", "composition"))
        doc.extend([
            "Dataset fraction varies the number of available episodes at a fixed number of optimizer steps, using the "
            "first primary seed. Each cell gives IID / composition success.",
            markdown_table(["Training data", "A", "B", "C", "D"],
                           [[f"{fraction:.0%}", *(sample_cells[(fraction, kind)] for kind in "ABCD")]
                            for fraction in (0.25, 0.5, 1.0)]),
        ])
    doc.extend([
        "## Method",
        f"**Architecture.** Each variant had exactly {protocol['parameters']:,} trainable parameters, "
        f"{protocol['layers']} pre-normalized transformer encoder blocks, width {protocol['width']}, "
        f"{protocol['heads']} heads, a 3×-width GELU feed-forward layer, 25 2×2 grid patch tokens, up to 56 "
        "strategy tokens, and one summary token. Inputs include categorical terrain, current and previous object grids, "
        "agent positions, carrying color, deposit counts, the initial agent location, and the previous action. Strategy "
        "embeddings use prefix conditioning. The shared policy head produces seven logits. Dynamics predicts categorical "
        "object colors per cell, agent location, carried color, and color counts after a supplied action. Static terrain "
        "is carried through unchanged by the state representation.",
        f"**Optimization.** BF16 autocast, AdamW, initial learning rate 3×10⁻⁴, weight decay 0.02, global ℓ₂ gradient clipping at 1.0, batch {protocol['batch']}, and {protocol['steps']:,} primary steps. "
        f"Warm-up and cosine decay were shared. Median primary training time was "
        f"{sorted(r['training_seconds'] for r in groups['primary'])[len(groups['primary'])//2]:.1f} seconds per run. "
        f"Benchmark transitions/s by batch were {', '.join(f'{b} → {v:,.0f}' for b,v in manifest['throughput_benchmark'].items())}.",
        f"**Data.** {manifest['train_trajectories']:,} training layouts and {manifest['train_transitions']:,} transitions "
        f"were generated in RAM, plus {manifest['validation_trajectories']} validation layouts. Independent streams and "
        "layout fingerprints prevent overlap. The expert chose feasible goals and varied shortest-path ties, eligible "
        "targets, and occasional detours. The IID split uses the training layout generator. Layout OOD uses extra walls "
        "on 8×8. Longer uses expert horizons of at least 56, and Larger uses 10×10. Composition holds back five whole "
        "strategy combinations. The task catalogs, data seeds, and split sizes are in the manifest.",
        "**DSL.** A strategy is a semicolon-delimited set of clauses. TARGET lists colors. QUANTITY binds each "
        "target to a positive integer or ALL initial objects. PRECONDITION SUFFICIENT_TARGETS requires enough "
        "reachable objects. ORDER chains colors with BEFORE and requires all earlier quantities delivered before "
        "the next color is picked up. INVARIANT NOT PICK color, NOT ENTER RESTRICTED, and NOT COLLIDE are sticky "
        "trace obligations. SELECT NEAREST restricts eligibility to a tie set determined by BFS from the initial "
        "agent. PREFERENCE MINIMIZE_DISTANCE weights cost. POSTCONDITION EXACT_COUNTS checks target deposits.",
        "**Losses.** Cross-entropy on the expert action plus equally weighted state loss, with the latter the mean "
        "of object-grid, agent, carry, and deposit-count losses. In the training state loss, rare object "
        "and changed grid/carry/count labels receive higher weights. D adds β KL(p∥q). E adds β KL(pᵤ∥qᵤ) after "
        "exact one-step marginalization by abstract successor equivalence. The forward pilot adds β KL(q∥p).",
        "**Reference.** For each state, evaluate all seven transitions. The score is 2.4 per active deposit, "
        "+1.5 for picking an active target or −1.6 for other pickups, plus 0.68 times clipped BFS progress (0.18 "
        "without a distance preference), minus 5 for an invariant violation or quantity overshoot, minus 5 for "
        "an ordering violation, minus 3 for loss of reachability/quantity feasibility, minus 2 for ineffective "
        "pick/drop, and a small stay cost. BFS progress uses the shortest feasible next delivery distance and is "
        "clipped to [−2, 2]. The reference is 0.99 softmax(score / 1.0) + 0.01 / 7. The abstraction tracks "
        "deposits, prohibited deposits, violation events, active goals, target carrying and completion. Exact paths "
        "are excluded from the abstract grouping. Both distributions are summed over actions in each equivalence class. "
        "The experiment implemented one-step abstract KL only.",
        "## Representative rollouts and artifacts",
    ])
    trace_path = folder / "traces.jsonl.gz"
    if trace_path.exists():
        with gzip.open(trace_path, "rt") as stream:
            trace_rows = [json.loads(line) for line in stream]
        rows = []
        for result in trace_rows:
            for trace in result["traces"]:
                if trace["variant"] in ("C", "D", "E") and "edit" not in trace:
                    rows.append([trace["variant"], trace["task"], trace["seed"], trace["result"],
                                 len(trace["expert_actions"]), len(trace["chosen_actions"])])
        doc.append(markdown_table(["Variant","Task","Layout seed","Outcome","Expert steps","Executed steps"], rows))
    backends = ", ".join(sorted({r["logging_backend"] for rows in groups.values() for r in rows}))
    checkpoints = ", ".join(r["checkpoint"] for r in groups["primary"] if r.get("checkpoint")) or "none retained"
    doc.extend([
        f"Logging backend was {backends}. The configured W&B project is {manifest['wandb_project']} and the "
        f"experiment group is {manifest['wandb_group']}. Local records are metrics-*.jsonl.gz, summary.jsonl.gz, "
        "manifest.json, traces.jsonl.gz, and symbolic.json. JSONL preserves the per-step loss components, gradient "
        "norms, performance telemetry, and per-run evaluation metrics from the original runs.",
        f"Retained checkpoints are {checkpoints}.",
        *(["The shared disk quota interrupted the training allocations. Restarts reused the same dataset and footprints "
           "and skipped every saved run. Training telemetry was compressed and sharded before the final restart."]
          if len(complete["slurm_jobs"]) > 1 else []),
        *(["Native offline W&B runs were replayed from the original telemetry after training. Refer to "
           "wandb-offline.verified.json for the archive parts and checksum. The W&B archive stayed offline."]
          if (folder / "wandb-offline.verified.json").exists() else []),
        "## Limitations and next experiments",
        "These are small synthetic tasks, three model seeds, one fixed dataset draw, and templated natural language. "
        "Layout rejection creates some task-dependent layout selection. The compact baseline receives factorized goal "
        "fields and is deliberately strong. Byte-identical paths include all primitive actions, including stays and "
        "detours. Distinct-success metrics are sensitive to success count. Joint decoding uses independent categorical "
        "argmax heads. Recursive rollout results provide the expert actions at each step.",
        "A follow-up should sample additional data and model seeds, compare the same shortest-path shaping with a "
        "pure invariant-only PMF, track exact success uncertainty over paired environments, test diverse paraphrases "
        "and longer distinctive edit horizons, and evaluate a 3–5 step abstract objective before making claims about "
        "path flexibility in more complex environments.",
    ])
    return "\n\n".join(doc) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    (args.results / "REPORT.md").write_text(report(args.results))
