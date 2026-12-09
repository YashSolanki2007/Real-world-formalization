"""Generate numerical tables and scientific plots from the V16 job artifacts."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from v15.data import FRICTION_SPLITS
from v15.physics import HORIZONS
from .model import MODELS
from .scenes import MULTI_SPLITS, SINGLE_COMPOSITION

PHASE0 = {
    "B": "Numeric", "G": "Numeric + counterfactual loss", "D": "Graph concatenation",
    "E": "Graph attention", "F": "Graph attention + counterfactual loss",
    "X": "Graph concatenation + counterfactual loss", "Y": "Flat formal tokens + counterfactual loss",
}
COLORS = dict(zip(MODELS, ("#6d747a", "#356c9f", "#826733", "#197961", "#865b99", "#b14936",
                           "#977715", "#1b5869", "#5d4aa4", "#a02b65", "#5c782d")))


def read_runs(root, phase):
    return [json.loads(path.read_text()) for path in sorted((root / phase).glob("?-[0-9]*.json"))]


def select(runs, model, cf=True, invariant=False, fraction=100, width=128):
    return [r for r in runs if r["model"] == model and r["cf_weight"] == (1 if cf and model != "A" else 0)
            and r["invariance"] == invariant and r["fraction"] == fraction and r["width"] == width]


def cell(values, ci=False, decimals=3):
    if not values:
        return "—"
    values = list(map(float, values))
    mu = mean(values)
    if len(values) == 1:
        return f"{mu:.{decimals}f}"
    sd = stdev(values)
    base = f"{mu:.{decimals}f} ± {sd:.{decimals}f}"
    if ci and len(values) == 3:
        distance = 4.30265 * sd / np.sqrt(3)
        base += f" [{mu-distance:.{decimals}f}, {mu+distance:.{decimals}f}]"
    return base


def series(group, split, key="velocity_rmse_mps", horizon=-1):
    return [r["benchmark"][split][key][horizon] for r in group]


def select_phase0(runs, model, budget, split, key="velocity_rmse_mps"):
    return [r["milestones"][str(budget)]["test"][split][key][-1] for r in runs
            if r["policy"] == model and str(budget) in r["milestones"]]


def table(header, rows):
    yield "| " + " | ".join(header) + " |"
    yield "| --- | " + " | ".join("---:" for _ in header[1:]) + " |"
    for values in rows:
        yield "| " + " | ".join(str(value) for value in values) + " |"


def section(document, title, header, rows):
    document += ["", title, "", *table(header, rows)]


def tables(root):
    phases = {name: read_runs(root, name) for name in ("phase0", "phase0-composition", "pilot-friction",
              "friction", "composition", "multi", "sample", "passes", "capacity", "convergence", "compute")}
    out = [
        "# V16 numerical results", "",
        "Position is measured in meters, velocity in m/s and horizons in 50 ms timesteps. Entries "
        "are mean ± sample standard deviation across training seeds 17, 29 and 43, except the "
        "one-seed pilots. Key paired differences show 95% Student-t intervals across shared seeds. "
        "The graph and numerical routing training runs share data, seeds and model class.", "",
        "## V15 optimization diagnosis",
    ]
    budgets = (600, 2000, 5000, 10000)
    for phase in ("phase0", "phase0-composition"):
        data = phases[phase]
        outcomes = (("id", "velocity_rmse_mps"), ("mu_outside", "velocity_rmse_mps"),
                    ("id", "cf_velocity_rmse_mps")) if phase == "phase0" else (
                    ("composition", "velocity_rmse_mps"), ("relation", "cf_velocity_rmse_mps"))
        for split, metric in outcomes:
            section(out, f"### {phase} {split} {metric}",
                    ["Model", *[str(v) for v in budgets]],
                    ([label, *[cell(select_phase0(data, model, budget, split, metric)) for budget in budgets]]
                     for model, label in PHASE0.items()))
        section(out, f"### {phase} selected checkpoint and wall time",
                ["Model", "Final budget", "Selected step", "Training seconds including validation",
                 "Peak allocated GiB"],
                ([label, max((r["steps"] for r in data if r["policy"] == model), default=0),
                   cell([r["milestones"][str(r["steps"])]["best_step"] for r in data if r["policy"] == model], decimals=0),
                   cell([r["elapsed_seconds"] for r in data if r["policy"] == model], decimals=1),
                   cell([r["peak_allocated_bytes"] / 2**30 for r in data if r["policy"] == model])]
                 for model, label in PHASE0.items()))

    section(out, "## Pilot interaction width", ["Model", "Interaction width", "Parameters", "One-second velocity RMSE",
            "Counterfactual velocity RMSE"],
            ([r["model"], r["message"], f'{r["parameters"]:,}', cell(series([r], "id")),
               cell(series([r], "id", "cf_velocity_rmse_mps"))] for r in phases["pilot-friction"]))

    groups = {phase: {model: select(phases[phase], model) for model in MODELS}
              for phase in ("friction", "composition", "multi")}
    section(out, "## Model sizes and multi-object compute",
            ["Model", "Trainable parameters", "Active parameters per scene", "GPU training seconds",
             "Peak allocated GiB", "ID latency ms per trajectory", "8-object latency ms per trajectory"],
            ([f"{model} {description}",
              f'{group[0]["parameters"]:,}' if group else "—",
              cell([r["active_parameters_mean"] for r in group], decimals=0),
              cell([r["training_seconds"] for r in group], decimals=1),
              cell([r["peak_allocated_bytes"] / 2**30 for r in group]),
              cell([r["benchmark"]["id"]["inference_ms_per_trajectory"] for r in group]),
              cell([r["benchmark"]["chain8"]["inference_ms_per_trajectory"] for r in group])]
             for model, description in MODELS.items() for group in (groups["multi"][model],)))

    for phase, splits in (("friction", FRICTION_SPLITS), ("composition", SINGLE_COMPOSITION),
                          ("multi", MULTI_SPLITS)):
        out += ["", f"## {phase.capitalize()} prediction and counterfactual results"]
        for split in splits:
            section(out, f"### {split}",
                    ["Model", *[f"Position {h}" for h in HORIZONS],
                     *[f"Velocity {h}" for h in HORIZONS], "Counterfactual velocity 20", "Direction accuracy 20 (%)"],
                    ([model, *[cell(series(gr, split, "position_rmse_m", h)) for h in range(4)],
                      *[cell(series(gr, split, "velocity_rmse_mps", h)) for h in range(4)],
                      cell(series(gr, split, "cf_velocity_rmse_mps")),
                      cell([v * 100 for v in series(gr, split, "cf_direction")], decimals=1)]
                     for model, gr in groups[phase].items()))

    for split in ("composition", "four_interactions"):
        active = phases["composition"]
        keys = list(active[0]["benchmark"][split]["combinations"]) if active else []
        section(out, f"### Separate one-second outcomes for {split}",
                ["Model", *keys],
                ([model, *[cell([x["benchmark"][split]["combinations"][key]["velocity_rmse_mps"][-1] for x in gr])
                           for key in keys]] for model, gr in groups["composition"].items()))
    section(out, "### Nonadditive breakaway response",
            ["Model", "Velocity synergy RMSE at 20", "True velocity synergy RMS at 20"],
            ([model, cell(series(gr, "stiction", "nonadditive_velocity_error_mps")),
              cell(series(gr, "stiction", "true_nonadditive_velocity_rms"))]
             for model, gr in groups["composition"].items()))

    for split in ("rewire", "redirect_force", "redirect_friction"):
        section(out, f"### Object-specific one-second counterfactual velocity error for {split}",
                ["Model", "Body 0", "Body 1", "Body 2", "Directly affected objects"],
                ([model, *[cell([r["benchmark"][split]["per_object"][i]["cf_velocity_rmse_mps"][-1] for r in gr])
                          for i in range(3)], cell(series(gr, split, "affected_cf_velocity_rmse_mps"))]
                 for model, gr in groups["multi"].items()))

    paired = []
    for phase, split in (("friction", "mu_outside"), ("composition", "composition"),
                         ("multi", "rewire"), ("multi", "chain8"), ("multi", "ring3"), ("multi", "ring6")):
        for first, second in (("F", "B"), ("G", "B"), ("G", "I"), ("H", "I"), ("H", "J"), ("K", "I")):
            a = {r["seed"]: v for r, v in zip(groups[phase][first], series(groups[phase][first], split))}
            b = {r["seed"]: v for r, v in zip(groups[phase][second], series(groups[phase][second], split))}
            paired.append([f"{phase}/{split}", f"{first} − {second}",
                           cell([a[key] - b[key] for key in sorted(a.keys() & b.keys())], ci=True)])
    section(out, "## Paired one-second velocity differences", ["Split", "Difference", "95% interval"], paired)

    for phase in ("sample", "passes"):
        source = phases[phase] + (phases["friction"] if phase == "sample" else [])
        fractions = (1, 5, 10, 25, 50, 100)
        section(out, f"## Sample efficiency under {phase}",
                ["Model and metric", *[f"{value}%" for value in fractions]],
                ([f"{model} {split}", *[cell(series(select(source, model, fraction=frac), split))
                   for frac in fractions]] for model in ("B", "H") for split in ("id", "mu_outside")))

    section(out, "## Longer training on the friction benchmark",
            ["Model", "Updates", "ID velocity", "Friction extrapolation", "GPU training seconds"],
            ([model, steps, cell(series(gr, "id")), cell(series(gr, "mu_outside")),
              cell([r["training_seconds"] for r in gr], decimals=1)]
             for model in ("B", "H") for steps, name in ((1400, "friction"), (5000, "convergence"))
             for gr in (select(phases[name], model),)))

    section(out, "## Approximately matched H200 wall-clock comparison",
            ["Model", "Steps", "Training seconds", "ID velocity", "Friction extrapolation"],
            ([model, gr[0]["steps"] if gr else "—", cell([r["training_seconds"] for r in gr], decimals=1),
              cell(series(gr, "id")), cell(series(gr, "mu_outside"))]
             for name, model in (("friction", "B"), ("compute", "H"), ("compute", "B"), ("friction", "H"))
             for gr in (select(phases[name], model),)))

    capacity = phases["capacity"] + phases["composition"]
    section(out, "## Parameter efficiency on held-out combinations",
            ["Model", "Visual width", "Exact parameters", "20-step velocity", "GPU training seconds"],
            ([model, width, f'{gr[0]["parameters"]:,}' if gr else "—",
              cell(series(gr, "composition")), cell([r["training_seconds"] for r in gr], decimals=1)]
             for model in ("B", "H") for width in (64, 96, 128, 224, 320)
             for gr in (select(capacity, model, width=width),)))

    section(out, "## Counterfactual and invariance loss ablations",
            ["H variant", "In-distribution", "8 objects", "Rewire velocity change RMSE", "Rewire direction accuracy (%)"],
            ([label, cell(series(gr, "id")), cell(series(gr, "chain8")),
              cell(series(gr, "rewire", "cf_velocity_rmse_mps")),
              cell([v*100 for v in series(gr, "rewire", "cf_direction")], decimals=1)]
             for label, cf, inv in (("CF", True, False), ("No CF", False, False), ("CF + invariance", True, True))
             for gr in (select(phases["multi"], "H", cf=cf, invariant=inv),)))

    mechanistic = ("friction_removal_truth_delta_rms", "program_removal_delta_error", "latent_ablation_delta_error",
                  "program_latent_removal_difference", "friction_to_drag_substitution_delta_error",
                  "friction_to_drag_truth_delta_rms", "edge_permutation_velocity_difference")
    section(out, "## Rewiring-cohort mechanistic interventions",
            ["Model", *mechanistic],
            ([model, *[cell([r["benchmark"]["rewire"]["mechanistic"][k] for r in gr])
                       for k in mechanistic]] for model, gr in groups["multi"].items()
             if gr and "mechanistic" in gr[0]["benchmark"]["rewire"]))

    label_file = root / "operator_cost_and_latent_probes.json"
    if label_file.exists():
        extra = json.loads(label_file.read_text())
        counts = ("rewire", "chain4", "chain6", "chain8")
        section(out, "### Counted forward operator GFLOPs per trajectory",
                ["Model", *counts],
                ([r["model"], *[f'{r["approx_flops_train_per_trajectory"][split]["forward_operations"]/1e9:.3f}'
                                 for split in counts]] for r in extra if r["seed"] == 17))
        section(out, "### Held-family linear probe for force diagnostics",
                ["Model", "Interaction", "Force RMSE (N)", "Mean-only force RMSE (N)", "Force direction (%)",
                 "Strength RMSE", "Mass RMSE (kg)", "Whole object Δv RMSE (m/s)"],
                ([model, kind, cell([r["rmse"][0] for r in p]), cell([r["mean_only_rmse"][0] for r in p]),
                  cell([100*r["force_direction_accuracy"] for r in p], decimals=1),
                  *[cell([r["rmse"][k] for r in p]) for k in (1, 2, 3)]]
                 for model in ("F", "H", "I", "K") for kind in ("friction", "drag", "spring", "external", "incline")
                 for p in ([r["linear_probes"][kind] for r in extra if r["model"] == model],)))

    translated = root / "translation" / "artifacts" / "translation_metrics.json"
    if translated.exists():
        data = json.loads(translated.read_text())
        out.extend(["", "## Frozen translator",
                    "", f"Each format and wording used {data['examples']} examples. "
                    f"The all-format paired executable subset contained {data['shared_executable_examples']} examples."])
        section(out, "### Translation and end-to-end velocity accuracy",
                ["Condition", "Syntax", "Executable", "Exact circuit", "Edge precision", "Edge recall",
                 "Mass MAE", "Strength MAE", "Matched translated velocity", "Matched oracle velocity"],
                ([name, *[f"{r[k]:.1%}" for k in ("syntax","executable","exact","edge_precision","edge_recall")],
                  f"{r.get('mass_mae', float('nan')):.4f}", f"{r.get('strength_mae', float('nan')):.4f}",
                  *[cell([v["shared"][k] for v in r["end_to_end"] if "shared" in v])
                    for k in ("translation_velocity_rmse", "oracle_velocity_rmse")]]
                 for name, r in data.items() if isinstance(r, dict)))
    paired_translation = root / "translation" / "paired_wording_replay.json"
    if paired_translation.exists():
        data = json.loads(paired_translation.read_text())
        section(out, "### Within-wording pairs using identical H checkpoints",
                ["Wording", "Executable in both formats", "Oracle velocity", "DSL velocity", "Numeric JSON velocity"],
                ([wording, r["paired_scenes"], *[cell([fit[fmt]["velocity_rmse_mps"] for fit in r["fits"]])
                                                for fmt in ("oracle", "dsl", "numeric")]]
                 for wording, r in data.items()))
    return "\n".join((*out, ""))


def plots(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(root / name, dpi=160, facecolor="white")
        plt.close(fig)

    phase0 = read_runs(root, "phase0")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for idx, (policy, name) in enumerate(PHASE0.items()):
        group = [r for r in phase0 if r["policy"] == policy]
        if not group:
            continue
        for ax, key, transform in ((axes[0], "validation_loss", lambda v: v),
                                   (axes[1], "validation_cf_velocity_rmse", lambda v: v[-1])):
            x = [entry["step"] for entry in group[0]["curves"]]
            y = np.asarray([[transform(entry[key]) for entry in r["curves"]] for r in group])
            ax.plot(x, y.mean(0), label=f"{policy} {name}", color=f"C{idx}")
            ax.fill_between(x, np.maximum(1e-5, y.mean(0)-y.std(0)), y.mean(0)+y.std(0),
                            color=f"C{idx}", alpha=.08)
            ax.set(xlabel="Optimizer updates", yscale="log")
    axes[0].set_title("Validation prediction loss")
    axes[1].set_title("Validation counterfactual velocity error")
    axes[0].legend(fontsize=8, ncol=1, frameon=False)
    save(fig, "v15_extended_optimization.png")

    multi = read_runs(root, "multi")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    names = ("id", "chain4", "chain5", "chain6", "chain8")
    for key in "BDFGHIJK":
        group = select(multi, key)
        if group:
            for axis, metric in ((axes[0], "velocity_rmse_mps"), (axes[1], "inference_ms_per_trajectory")):
                if axis == axes[0]:
                    y = [mean(series(group, split, metric)) for split in names]
                else:
                    y = [mean(r["benchmark"][split][metric] for r in group) for split in names]
                axis.plot([3,4,5,6,8], y, color=COLORS[key], marker="o", label=key)
    axes[0].set(xlabel="Objects (training mixture at 1–3)", ylabel="20-step velocity RMSE (m/s)")
    axes[1].set(xlabel="Objects (training mixture at 1–3)", ylabel="20-step latency (ms per trajectory)")
    axes[0].set_xticks([3,4,5,6,8], ["1–3","4","5","6","8"])
    axes[1].set_xticks([3,4,5,6,8], ["1–3","4","5","6","8"])
    axes[0].legend(ncol=4, frameon=False)
    save(fig, "object_count_scaling.png")

    comp = read_runs(root, "composition")
    fig, ax = plt.subplots(figsize=(10.7, 4.6), layout="constrained")
    if comp:
        cases = list(comp[0]["benchmark"]["composition"]["combinations"])
        for i, key in enumerate("BDFGHIK"):
            group = select(comp, key)
            if group:
                y = [mean(r["benchmark"]["composition"]["combinations"][case]["velocity_rmse_mps"][-1]
                          for r in group) for case in cases]
                ax.bar(np.arange(len(cases)) + (i-3)*.105, y, .1, label=key, color=COLORS[key])
        ax.set(xticks=np.arange(len(cases)), xticklabels=[case.replace("+", " + ") for case in cases])
    ax.set(title="Held-out combinations of known interactions", ylabel="20-step velocity RMSE (m/s)")
    ax.legend(ncol=7, frameon=False)
    save(fig, "compositional_generalization.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
    fractions = (1, 5, 10, 25, 50, 100)
    for axis, key in zip(axes, ("sample", "passes")):
        group = read_runs(root, key)
        if key == "sample":
            group += read_runs(root, "friction")
        for model in "BH":
            for split, linestyle in (("id", "-"), ("mu_outside", "--")):
                values = [series(select(group, model, fraction=n), split) for n in fractions]
                points = [(n, mean(v), np.std(v)) for n, v in zip(fractions, values) if v]
                if points:
                    x, y, sd = zip(*points)
                    axis.errorbar(x, y, yerr=sd, color=COLORS[model], linestyle=linestyle,
                                  label=f"{model} {split}", marker="o", capsize=2)
        axis.set(xscale="log", xticks=fractions, xticklabels=fractions, xlabel="Unique training families (%)",
                 ylabel="20-step velocity RMSE (m/s)",
                 title="Matched 1,400 updates" if key == "sample" else "Matched eight data passes")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "sample_efficiency.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
    for model in "BDFHIK":
        group = select(multi, model)
        if group:
            for axis, mode in zip(axes, ("train_loss", "validation_loss")):
                values = np.asarray([[c[mode][1] if mode == "train_loss" else c[mode] for c in r["curves"]]
                                     for r in group])
                x = [c["step"] for c in group[0]["curves"]]
                axis.plot(x, values.mean(0), color=COLORS[model], label=model)
    for axis, title in zip(axes, ("Training prediction loss", "Validation prediction loss")):
        axis.set(title=title, xlabel="Optimizer updates", ylabel="Normalized MSE", yscale="log")
    axes[1].legend(frameon=False)
    save(fig, "training_validation.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for axis, model in zip(axes, ("H", "I")):
        file = root / "multi" / f"{model}-100-17-w128-m16-s1400-relational.npz"
        if not file.exists():
            continue
        with np.load(file) as data:
            predicted = data["predicted"][:, 1, :, -1, 1] - data["predicted"][:, 0, :, -1, 1]
            reference = data["truth"][:, 1, :, -1, 1] - data["truth"][:, 0, :, -1, 1]
        limits = max(abs(predicted).max(), abs(reference).max())
        axis.plot([-limits,limits],[-limits,limits], linestyle="--", color="#808a95", lw=1)
        axis.scatter(reference.flatten(), predicted.flatten(), color=COLORS[model], s=9, alpha=.34)
        axis.set(title=f"{model} · {MODELS[model]}", xlabel="Simulator velocity change (m/s)",
                 ylabel="Predicted velocity change (m/s)")
    save(fig, "relational_counterfactuals.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--no-plots", action="store_true")
    args = cli.parse_args()
    (args.root / "RESULTS.md").write_text(tables(args.root))
    if not args.no_plots:
        plots(args.root)
