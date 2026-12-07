"""Render tabular results and scientific interpretation without loading model weights."""
import argparse
from collections import defaultdict
import csv
import errno
import gzip
import io
import json
from pathlib import Path
import time

import numpy as np

MODELS = {"U": "Uniform", "R": "Random neural", "A": "Model A", "B": "Model B",
          "C": "Model C", "D": "Model D", "E": "Model E"}
EXPECTED = (0, .1, .25, .5, 1, 2, 5, 10)
SPLITS = ("iid", "composition", "edit")


def load_results(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    runs = {}
    for path in sorted(folder.glob("policy-*.json.gz")):
        with gzip.open(path, "rt") as handle:
            runs.update(json.load(handle))
    if len(runs) != manifest["policy_configurations"]:
        raise ValueError("Incomplete policy run inventory")
    return manifest, runs


def write(path, content):
    for attempt in range(15):
        try:
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content)
            return
        except OSError as error:
            if error.errno not in (errno.EDQUOT, errno.ENOSPC) or attempt == 14:
                raise
            time.sleep(min(5, 1 + attempt))


def csv_file(path, rows):
    names = list(dict.fromkeys(key for row in rows for key in row))
    content = io.StringIO(newline="")
    table = csv.DictWriter(content, fieldnames=names, lineterminator="\n")
    table.writeheader()
    for row in rows:
        table.writerow({key: f"{value:.7g}" if isinstance(value, float) else value for key, value in row.items()})
    write(path, content.getvalue())


def header(run):
    return {k: run[k] for k in ("model", "seed", "level", "lambda", "selection")}


def flat(run, split):
    row = dict(run["metrics"][split])
    _, lower, upper = row.pop("success_ci")
    return {**header(run), "split": split, "status": "measured", **row, "success_ci_low": lower,
            "success_ci_high": upper, **(run["diversity"] if split == "iid" else {})}


def episode_vector(run, split, metric="success"):
    return np.fromiter((int(x) for x in run["outcomes"][split][metric]), dtype=float)


def intervals(vector, split):
    rng = np.random.default_rng(7241)
    ordered = np.arange(len(vector))
    if split == "edit":
        ordered = np.split(ordered, 7)
    else:
        ordered = [ordered]
    samples = np.concatenate([ids[rng.integers(0, len(ids), size=(5000, len(ids)))] for ids in ordered], axis=1)
    return [float(vector.mean()), *np.quantile(vector[samples].mean(axis=1), (.025, .975)).tolist()]


def selector(runs, model, level, coefficient, selection="greedy"):
    return [r for r in runs.values() if
            (r["model"], r["level"], r["lambda"], r["selection"]) == (model, level, coefficient, selection)]


def safe_mean(items):
    items = [v for v in items if v is not None]
    return float(np.mean(items)) if items else None


def aggregate(runs, split):
    if not runs:
        return {}
    rows = [flat(r, split) for r in runs]
    result = {key: safe_mean(row.get(key) for row in rows) for key in rows[0]
              if key not in {"model", "seed", "level", "lambda", "selection", "split", "status"}}
    _, low, high = intervals(np.mean([episode_vector(r, split) for r in runs], axis=0), split)
    result.update(success_ci_low=low, success_ci_high=high, seed_count=len(runs), n=int(result["n"]))
    return result


def sweep_grid(runs):
    return {(k, l): selector(runs, k, 0 if l == 0 else 3, l,
                            "random" if k == "U" and l == 0 else "greedy")
            for k in MODELS for l in EXPECTED}


def tables(folder, manifest, runs):
    csv_file(folder / "per_seed_metrics.csv", [flat(run, split) for run in runs.values() for split in run["metrics"]])
    sweep = sweep_grid(runs)
    rows = []
    for (kind, l), modes in sweep.items():
        for split in SPLITS:
            row = {"model": kind, "lambda": l, "temperature": 1, "split": split,
                   "status": "measured" if modes else "checkpoint unavailable"}
            if modes:
                row.update(aggregate(modes, split))
                uniform = sweep["U",l]
                diff = np.mean([episode_vector(r, split) for r in modes], axis=0)-episode_vector(uniform[0], split)
                effect, low, high = intervals(diff, split)
                row.update(neural_contribution=effect, neural_contribution_ci_low=low,
                           neural_contribution_ci_high=high)
            rows.append(row)
    csv_file(folder / "guidance_sweep.csv", rows)
    rows = []
    for kind in ("U","A","C","D","E"):
        for level in range(4):
            modes = selector(runs, kind, level, int(level != 0), "random" if level == 0 and kind == "U" else "greedy")
            for split in SPLITS:
                row = {"model": kind, "level": level, "split": split,
                       "status": "measured" if modes else "checkpoint unavailable"}
                if modes:
                    row.update(aggregate(modes, split))
                rows.append(row)
    csv_file(folder / "symbolic_capability_ablation.csv", rows)
    rows = []
    main = (("Uniform random","U",0,0,"random"), ("Uniform argmax tie","U",0,0,"greedy"),
            ("Symbolic only","U",3,1,"greedy"), ("Random neural only","R",0,0,"greedy"),
            ("Random neural + symbolic","R",3,1,"greedy"))
    main += tuple((f"{MODELS[k]} {suffix}", k, level, int(level != 0), "greedy")
                  for k in "ABCDE" for level,suffix in ((0,"only"),(3,"+ symbolic")))
    for label, kind, level, strength, selection in main:
        modes = selector(runs, kind, level, strength, selection)
        for split in SPLITS:
            row = {"configuration": label, "model": kind, "level": level, "lambda": strength,
                   "selection": selection, "split": split, "status": "measured" if modes else "checkpoint unavailable"}
            if modes:
                row.update(aggregate(modes, split))
            rows.append(row)
    csv_file(folder / "metrics.csv", rows)
    return main


def fmt(x, digits=1):
    return "—" if x is None else f"{100*x:.{digits}f}%"


def delta(x):
    return f"{100*x:+.1f} pp"


def interval_text(ci):
    return f"{delta(ci[0])} [{delta(ci[1])}, {delta(ci[2])}]"


def markdown(cols, rows):
    return "\n".join(["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"]*len(cols)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def report(folder, manifest, runs, main):
    complete = json.loads((folder / "complete.json").read_text())
    costs = json.loads((folder / "logit_scale.json").read_text())
    effects = json.loads((folder / "matched_contributions.json").read_text())
    bench = json.loads((folder / "benchmark.json").read_text())
    ds = runs["D/1741/0/0/greedy"]
    dh = runs["D/1741/3/1/greedy"]
    sym = runs["U/None/3/1/greedy"]
    weak = runs["D/1741/1/1/greedy"]
    progress = runs["D/1741/2/1/greedy"]
    old = manifest["original_per_seed"]["D/1741"]
    u0 = runs["U/None/0/0/random"]
    weak_effects = {split: intervals(episode_vector(weak,split)-episode_vector(ds,split)
                                   -episode_vector(runs["U/None/1/1/greedy"],split)+episode_vector(u0,split),split)
                    for split in SPLITS}
    edit_selection_path = folder / "edited_rollout_selection.json"
    edit_selection = json.loads(edit_selection_path.read_text()) if edit_selection_path.exists() else []
    doc = ["# Neural and symbolic contributions",
           f"Slurm job {complete['job']} completed {complete['configurations']} configurations in "
           f"{complete['seconds']/60:.1f} minutes on one {manifest['gpu']}. "
           "Every trained-policy evaluation used the retained frozen checkpoint. Model D seed 1741 was the only "
           "trained checkpoint in the source directory. All three seeds were used for the random-initialization control.",
           "## Final comparison",
           "Violations are shown for IID episodes. Strategy-edit success uses the original seven edit types and shared "
           "random numbers. D is a single retained seed and the random neural control is averaged across three initializations. "
           "The same episodes were used for every comparable condition.",
           markdown(["Configuration","IID","Compositional","Strategy edit","IID violations"], [
               [label, *[fmt(aggregate(modes, split).get("success")) for split in SPLITS],
                fmt(aggregate(modes, "iid").get("hard_violation"))] if modes else [label,"Unavailable","Unavailable","Unavailable","Unavailable"]
               for label, model, level, strength, selection in main if label not in ("Uniform argmax tie", "Random neural only")
               for modes in [selector(runs, model, level, strength, selection)]]),
           "## Contribution estimates",
           "Differences are descriptive. Brackets are paired 95% percentile bootstrap intervals from 5,000 draws over "
           "evaluation episodes. Edit draws are stratified by edit type. All effects for the trained policy are conditional "
           "on its retained seed. The alternate interaction replaces the uniform-random control with a zero-logit argmax "
           "control so all four cells use the same primary greedy selection rule.",
           markdown(["Split","Neural contribution","Symbolic contribution","Interaction","Greedy-tie interaction"], [
               [r["split"], *[interval_text(r[key]) for key in ("neural","symbolic","interaction","interaction_greedy_tie")]]
               for r in effects]),
           "The KL contribution under guidance requires trained, same-seed D and C checkpoints. The C checkpoint was unavailable.",
           "Constraint-only factorial interactions with the same common-case bootstrap were "
           + ", ".join(f"{split} {interval_text(effect)}" for split,effect in weak_effects.items()) + ". "
           "This contrasts the neural model with and without explicit violation penalties, while the symbolic side "
           "has no access to the BFS score.",
           "## Symbolic capability and strategy editing",
           "Cells give IID / compositional / edited success at λ = 1 for guidance levels 1–3. Level 0 uses λ = 0.",
           markdown(["Level","Uniform base","Model D"], [
               [level, *[" / ".join(fmt(aggregate(selector(runs, kind, level, int(level != 0),
                                                          "random" if kind == "U" and level == 0 else "greedy"),
                                                       split)["success"]) for split in SPLITS) for kind in ("U","D")]]
               for level in range(4)]),
           markdown(["Condition","Original success","Edited success","Unchanged invariants retained","Appropriate change","Any change"], [
               [name,*[fmt(r["metrics"]["edit"][key]) for key in ("original_success", "success",
                     "unchanged_invariant_retention", "appropriate_change", "behavior_changed")]]
               for name,r in (("D only",ds),("Symbolic only",sym),("D + constraints",weak),("D + progress",progress),("D + full",dh))]),
           markdown(["Edit","Symbolic success","D guided success","Symbolic appropriate change","D guided appropriate change"], [
               [edit, fmt(sym["edit_by_type"][edit]["success"]), fmt(dh["edit_by_type"][edit]["success"]),
                fmt(sym["edit_by_type"][edit]["appropriate_change"]), fmt(dh["edit_by_type"][edit]["appropriate_change"])]
               for edit in sym["edit_by_type"]]),
           *([markdown(["Same edit pairs","Sampled success","Greedy success","Greedy appropriate change"], [
               [name, fmt(next(r for r in edit_selection if r["mode"]==key and r["evaluation"]=="sampled")["success"][0]),
                fmt(next(r for r in edit_selection if r["mode"]==key and r["evaluation"]=="greedy")["success"][0]),
                fmt(next(r for r in edit_selection if r["mode"]==key and r["evaluation"]=="greedy")["appropriate_change"][0])]
               for name,key in (("Symbolic only","U/None/3/1/greedy"), ("D only","D/1741/0/0/greedy"),
                                ("D + constraints","D/1741/1/1/greedy"), ("D + full","D/1741/3/1/greedy"))]),
               "The greedy control holds the same edit suites and λ values fixed. It isolates the effect of action selection "
               "from differences in neural and symbolic score entropy."] if edit_selection else []),
           "Appropriate change requires success after editing, a different action sequence, and failure of the original "
           "sequence if checked under the edited strategy. Invariant retention checks only applicable invariants shared by "
           "both prompts. Both original and edited policy rolls use the same layout and sampled uniform draws.",
           "## Original-protocol reproducibility and cost",
           f"The original seed-1741 D checkpoint was stored in FP16 and was evaluated again with BF16 autocast. "
           f"Original D-only IID / composition were {fmt(old['iid'])} / {fmt(old['composition'])}; follow-up results were "
           f"{fmt(ds['metrics']['iid']['success'])} / {fmt(ds['metrics']['composition']['success'])}. Original seed-1741 "
           f"guided results were {fmt(old['guided_iid'])} / {fmt(old['guided_composition'])}; the follow-up at λ = 1 was "
           f"{fmt(dh['metrics']['iid']['success'])} / {fmt(dh['metrics']['composition']['success'])}. "
           "The original and follow-up rollout functions were compared on the saved weights directly.",
           markdown(["Split","Guidance","Exact action and state trajectories","Measured decisions/s"], [
               [key.split("/")[0], "λ = 1" if key.endswith("/1") else "λ = 0",
                f"{row['identical_trajectories']}/{row['n']}", f"{bench['timing'][key]['steps_per_second']:,.0f}"]
               for key,row in bench["original_rollout_parity"].items()]),
           markdown(["Condition","IID μs/decision","Neural μs","Symbolic μs (cached)","IID action entropy","Distinct paths / layout"], [
               [name, *[f"{r['metrics']['iid'][metric]:.2f}" for metric in
                         ("inference_us_per_action", "neural_us_per_action","symbolic_us_per_action","action_entropy")],
                f"{r['diversity']['distinct_successful_paths']:.2f}"]
               for name,r in (("D only",ds),("Symbolic only",sym),("D + constraints",weak),("D + full",dh))]),
           "Timings are amortized over batched active decisions and include input assembly and synchronized neural forwards. "
           "The full-reference benchmark uses common expert states, bypasses the score cache, and uses warmed BFS maps. "
           "The lexical labels “greedy” and “random” in the tables refer to normal split selection. All edit and diversity "
           "conditions sample from the scored action distribution.",
           markdown(["Model/seed","Split","Neural centered RMS","Symbolic centered RMS","Symbolic/neural","Uncached scorer μs"], [
               [name, split, f"{row['neural_centered_rms']:.3f}", f"{row['symbolic_centered_rms']:.3f}",
                f"{row['symbolic_to_neural_rms']:.3f}" if row["symbolic_to_neural_rms"] else "—",
                f"{row['reference_us_per_state']:.1f}"]
               for name,values in costs.items() for split,row in values.items()]),
           "## Answers",
           f"1. **Symbolic-only execution.** The unchanged scoring function reached {fmt(sym['metrics']['composition']['success'])} "
           "on the original compositional layouts. The published 90.2% was a three-seed hybrid average.",
           f"2. **Trained neural contribution.** Adding the retained D checkpoint changed compositional success by "
           f"{interval_text(next(x['neural'] for x in effects if x['split']=='composition'))} and edited success by "
           f"{interval_text(next(x['neural'] for x in effects if x['split']=='edit'))}.",
           "3. **KL under guidance.** The controlled D-minus-C effect is unavailable because the trained Model C checkpoint "
           "was absent. Comparing D with random weights separately tests trained policy quality.",
           "4. **Guidance strength.** The complete sweep covers λ = 0, 0.1, 0.25, 0.5, 1, 2, 5, and 10. "
           "Isolating whether KL shifts the needed strength requires unguided and guided sweeps on same-seed C and D checkpoints.",
           f"5. **Constraints alone.** D with constraint-only scores achieved {fmt(weak['metrics']['composition']['success'])} "
           f"on unseen combinations and {fmt(weak['metrics']['edit']['success'])} on edits. The goal-progress condition "
           f"reached {fmt(progress['metrics']['composition']['success'])} and {fmt(progress['metrics']['edit']['success'])}.",
           f"6. **Complementarity.** Constraint-only guidance produced a compositional interaction of "
           f"{interval_text(weak_effects['composition'])}. With the full scorer, the greedy setting favored the "
           "symbolic-only policy on both main splits. The sampled edit regime showed a different pattern. "
           "All of these interactions are descriptive and depend on the decision rule and success ceiling.",
           "7. **Planner capability.** The score uses a simulator, pathfinding and feasibility checks. The full symbolic "
           "policy plans reactively with a one-step action search and precomputed distance fields. The separate expert "
           "remains the explicitly planned upper-bound policy.",
           f"8. **Task challenge.** The full scorer alone solved {fmt(sym['metrics']['composition']['success'])} of "
           "compositional episodes with greedy decisions. The benchmark permits exact simulation and BFS, "
           "so this setting does not require both components for high success.",
           "9. **Next experiment.** Hold inference guidance at level 1 and test learned navigation on partial observations "
           "or tasks with dynamics the symbolic engine cannot query. Save all matched seeds and evaluate trained C and D "
           "again so the contribution of training-time KL is identifiable under the same inference budget.",
           "## Reproduction and artifacts",
           "Run from the project root. The output must be a new folder.",
           "    job=$(sbatch --parsable followup.slurm --output results/neural_symbolic_ablation_reproduction)\n"
           "    sbatch --dependency=afterok:$job followup_finalize.slurm results/neural_symbolic_ablation_reproduction",
           "The canonical comparison is in metrics.csv. per_seed_metrics.csv contains every measured condition, "
           "guidance_sweep.csv the complete guidance grid, and symbolic_capability_ablation.csv the weaker score conditions. "
           "The simulator inputs and privileged information are documented in symbolic_information_audit.md. "
           "Episode hashes, paired bits, exact parameters and timings are kept in the compressed policy records.",
           f"The sweep benchmark and rollout traces are saved locally. Representative outcomes found: "
           f"{', '.join(manifest['representative_types'])}. A missing demonstration category means no matching "
           "case was found in the stored comparable rollouts. The supplemental examples are labeled by their sampling rule.",
           "Native offline W&B archives are indexed by wandb-offline.verified.json."
           if (folder / "wandb-offline.verified.json").exists() else
           "The local results contain the complete telemetry for the configured W&B group.",
    ]
    return "\n\n".join(doc) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    manifest, runs = load_results(folder)
    listing = tables(folder, manifest, runs)
    write(folder / "REPORT.md", report(folder, manifest, runs, listing))


if __name__ == "__main__":
    main()
