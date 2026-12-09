"""Create the scientific tables and figures for the completed fits."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .data import DATA_SEED, FRICTION_SPLITS, SYMBOLS
from .physics import HORIZONS

LABELS = {
    "A": "Images and actions",
    "B": "Numeric values",
    "C": "Flat formal tokens",
    "D": "Graph + concatenation",
    "E": "Graph + attention",
    "F": "Graph + attention + CF loss",
    "G": "Numeric values + CF loss",
    "H": "Flat formal tokens + attention",
}
NAMES = {
    "id": "In-distribution",
    "mu_inside": "Friction interpolation",
    "mu_outside": "Friction extrapolation",
    "mass_inside": "Mass interpolation",
    "mass_outside": "Mass extrapolation",
    "force_inside": "Force interpolation",
    "force_outside": "Force extrapolation",
    "composition": "Held-out combinations",
    "relation": "Same numbers, opposite directions",
}
COLORS = dict(zip(LABELS, ("#5d6873", "#17699b", "#90602a", "#30836e",
                          "#8363a1", "#ad4838", "#424da6", "#788128")))


def read_runs(root, phase):
    runs = [json.loads(path.read_text()) for path in sorted((root / phase).glob("?-*-*.json"))]
    keys = [(d["policy"], d["training_fraction"], d["seed"]) for d in runs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicated runs in {phase}")
    return runs


def select(runs, policy, fraction=100):
    return [fit for fit in runs if fit["policy"] == policy and fit["training_fraction"] == fraction]


def stat(values, ci=False):
    if not values:
        return "—"
    avg = mean(values)
    if len(values) == 1:
        return f"{avg:.3f}"
    sd = stdev(values)
    body = f"{avg:.3f} ± {sd:.3f}"
    if ci and len(values) == 3:
        margin = 4.30265 * sd / np.sqrt(3)
        body = f"{body} [{max(0.0, avg - margin):.3f}, {avg + margin:.3f}]"
    return body


def by_horizon(runs, split, metric, horizon=-1):
    return [fit["metrics"][split][metric][horizon] for fit in runs]


def line(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def horizon_table(runs, split, name):
    lines = [f"### {NAMES[split]} {name}", "",
             line(["Model", *(f"{n} steps" for n in HORIZONS)]), line(["---", *("---:" for _ in HORIZONS)])]
    metric = "position_rmse_m" if name == "position RMSE (m)" else "velocity_rmse_mps"
    for policy in LABELS:
        group = select(runs, policy)
        lines.append(line([policy, *(stat(by_horizon(group, split, metric, n)) for n in range(4))]))
    return [*lines, ""]


def tables(phases):
    pilot, runs, comp = (phases[phase] for phase in ("pilot", "friction", "composition"))
    lines = [
        "# Formal knowledge transfer in a visual world model", "",
        "A NumPy simulator generated four antialiased 64 × 64 grayscale frames and 20 future states per "
        "trajectory at 0.05 s per step. A model received the frames, future actions and, where applicable, "
        "a numerical context or a declarative formal program. The model predicted position and velocity "
        "through a learned action-conditioned recurrence. The simulator's equations generated supervision "
        "and reference trajectories.", "",
        "Each counterfactual family shared images, initial state and actions. The images depict coasting "
        "before the intervention. Friction-only training used four distinct friction settings and a fifth "
        "scenario with the first coefficient and a different mass. Structural training paired programs "
        "with different interactions. All model types saw the same data and visual auxiliary supervision.", "",
        "The simulator uses kinetic friction, a static threshold 1.15 times the kinetic limit and an "
        "exact dry-friction step. It subdivides other interacting forces into eight substeps. A fixed "
        "bounded camera map keeps the block observable. Color, dimensions and background are sampled "
        "independently. Initial position is uniform from −2.4 to 2.4 m. Initial velocity ranges from −3 to "
        "3 m/s, with 20% of starts exactly at rest.", "",
        "Training friction values were 0.10, 0.20, 0.30 and 0.40. The mass grid was 1.25, 2.00, "
        "2.75, 3.50 and 4.25 kg. Training action magnitudes were 0, 3, 6, 14, 18 and 22 N, "
        "with either sign and four consecutive five-step segments. The force interpolation set uses "
        "magnitudes 8–12 N and the extrapolation set uses 24–30 N. Each data split has disjoint family IDs "
        f"generated from a fixed seed schedule starting at {DATA_SEED}. Each fit uses only its own "
        "training subset for normalization. A fixed validation set selects the checkpoint by prediction "
        "MSE. The independent test sets are used for reporting.", "",
        "The shared visual encoder uses four stride-2 convolutions with 24, 40, 64 and 128 channels "
        "and produces 16 spatial tokens of width 128. The graph encoder has 48-dimensional type, symbol "
        "and continuous-value features and three directed, relation-conditioned message-passing layers, "
        "including explicit reverse edge types. Cross-attention uses four heads and all knowledge tokens. "
        "A 128-wide GRU rolls forward given the action sequence. It predicts both state variables on every "
        "step without teacher forcing. A separate visual head recovers the current state during training.", "",
        "All full comparisons use 600 AdamW updates, 16 families per batch, and the same learning rate, "
        "validation schedule and shared visual architecture. Model F and model G add the explicit pairwise "
        "counterfactual loss at weight 1. All models use visual loss at weight 0.1. Models differ in "
        "parameter count because of their conditioning modules. Training fractions use nested complete families "
        "per seed and a fixed update budget. The three-seed standard deviation follows ±. Selected tables "
        "give 95% Student-t intervals across seeds in brackets, with nonnegative lower bounds for RMSE.", "",
        "| Model | Conditioning | Trainable parameters | Pilot 20-step ID velocity RMSE (m/s) |",
        "|---|---|---:|---:|",
    ]
    for policy, label in LABELS.items():
        group = select(runs or pilot, policy)
        preliminary = select(pilot, policy)
        params = f"{group[0]['parameters']:,}" if group else "—"
        lines.append(line([policy, label, params, stat(by_horizon(preliminary, "id", "velocity_rmse_mps"))]))
    lines.extend(["", "## Prediction and parameter transfer", ""])
    for split in FRICTION_SPLITS:
        for metric_name in ("position RMSE (m)", "velocity RMSE (m/s)"):
            lines.extend(horizon_table(runs, split, metric_name))
    lines.extend(["### Long-horizon velocity with 95% intervals", "",
                  "| Model | In-distribution | Friction interpolation | Friction extrapolation |",
                  "|---|---:|---:|---:|"])
    for policy in LABELS:
        group = select(runs, policy)
        lines.append(line([policy, *(stat(by_horizon(group, split, "velocity_rmse_mps"), ci=True)
                                     for split in ("id", "mu_inside", "mu_outside"))]))

    lines.extend(["", "## Sample efficiency", "",
                  "Cells are 20-step in-distribution velocity RMSE in m/s.", "",
                  "| Model | 1% | 5% | 10% | 25% | 50% | 100% |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for policy in LABELS:
        lines.append(line([policy, *(stat(by_horizon(select(runs, policy, fraction), "id", "velocity_rmse_mps"))
                                     for fraction in (1, 5, 10, 25, 50, 100))]))
    lines.extend(["", "## Counterfactual consistency", "",
                  "The target is the difference between two outcomes in the same family. Correct-direction "
                  "rates ignore velocity deltas with magnitude at or below 0.05 m/s.", "",
                  "| Model | ID velocity change RMSE (m/s) | ID direction accuracy | Friction extrapolation velocity change RMSE (m/s) |",
                  "|---|---:|---:|---:|"])
    for policy in LABELS:
        group = select(runs, policy)
        values = by_horizon(group, "id", "cf_velocity_correct_direction")
        direction = f"{mean(values):.1%}" if values else "—"
        lines.append(line([policy, stat(by_horizon(group, "id", "cf_velocity_rmse_mps")), direction,
                           stat(by_horizon(group, "mu_outside", "cf_velocity_rmse_mps"))]))

    lines.extend(["", "## Structural transfer", "",
                  "Training used individual interactions and selected combinations of dry friction, linear drag, "
                  "a spring to the origin, a constant force and an incline. Friction + spring, drag + spring "
                  "and friction + drag + spring were held out in full. The direction intervention switches the "
                  "direction of a constant external force in the graph while preserving its magnitude and "
                  "all other numerical properties. Numerical baselines receive the equivalent signed force "
                  "and interaction-presence indicators. This tests combinations of known interactions.", "",
                  "| Model | Composition velocity RMSE (m/s), 95% interval | Direction-edit velocity delta RMSE (m/s) |",
                  "|---|---:|---:|"])
    for policy in LABELS:
        group = select(comp, policy)
        lines.append(line([policy, stat(by_horizon(group, "composition", "velocity_rmse_mps"), ci=True),
                           stat(by_horizon(group, "relation", "cf_velocity_rmse_mps"))]))
    if comp:
        first = select(comp, "A")[0] if select(comp, "A") else select(comp, comp[0]["policy"])[0]
        combos = list(first["metrics"]["composition"]["by_combination"])
        lines.extend(["", "### Individual held-out combinations", "",
                      line(["Model", *[combo.replace("+", " + ") for combo in combos]]),
                      line(["---", *("---:" for _ in combos)])])
        for policy in LABELS:
            group = select(comp, policy)
            lines.append(line([policy, *(stat([
                d["metrics"]["composition"]["by_combination"][combo]["velocity_rmse_mps"][-1] for d in group
            ]) for combo in combos)]))

    lines.extend(["", "## Graph interventions and linear probes", "",
                  "These are frozen-checkpoint interventions. Removing the interface bypasses it, "
                  "while masking the program still exercises the interface with empty input. Removing "
                  "property nodes removes both their continuous values and incident edges. The linear "
                  "readouts fit on validation families and score coefficients on independent ID test "
                  "families. Attention maps describe weights and accompany the causal interventions.", "",
                  "| Intervention | Friction F velocity change from clean (m/s) | Composition F velocity change from clean (m/s) |",
                  "|---|---:|---:|"])
    names = ("missing", "shuffle", "no_properties", "no_edges", "no_direction_edges", "interface",
             "permuted", "irrelevant_property")
    for name in names:
        changes = [
            stat([d["interventions"][name]["change_from_clean_velocity_rms_mps"][-1]
                  for d in select(phase, "F")]) for phase in (runs, comp)
        ]
        lines.append(line([name.replace("_", " "), *changes]))
    lines.extend(["", "| Model | Friction readout RMSE before attention | Friction readout RMSE after attention |",
                  "|---|---:|---:|"])
    for policy in ("E", "F"):
        records = [d["interventions"]["linear_probe"] for d in select(runs, policy)]
        lines.append(line([policy, stat([p["before_attention_rmse"][1] for p in records]),
                           stat([p["after_attention_rmse"][1] for p in records])]))
    return "\n".join((*lines, ""))


def figures(root, phases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, comp = phases["friction"], phases["composition"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(root / name, dpi=160, facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    for policy in LABELS:
        group = select(runs, policy)
        if not group:
            continue
        steps = [point["step"] for point in group[0]["curves"]]
        for ax, key in zip(axes, ("prediction_loss", "validation_prediction_loss")):
            y = np.array([[point[key] for point in run["curves"]] for run in group])
            ax.plot(steps, y.mean(axis=0), color=COLORS[policy], label=policy)
            ax.fill_between(steps, np.maximum(0, y.mean(axis=0) - y.std(axis=0)), y.mean(axis=0) + y.std(axis=0),
                            color=COLORS[policy], alpha=.10)
    for ax, title in zip(axes, ("Training prediction loss", "Validation prediction loss")):
        ax.set(title=title, xlabel="Optimizer updates", ylabel="Normalized MSE", yscale="log")
        ax.grid(axis="y", alpha=.2)
    axes[1].legend(ncol=2, frameon=False)
    save(fig, "training_validation.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
    for ax, split in zip(axes.flat, FRICTION_SPLITS[1:]):
        for policy in LABELS:
            group = select(runs, policy)
            if group:
                y = np.array([d["metrics"][split]["velocity_rmse_mps"] for d in group])
                ax.plot(HORIZONS, y.mean(0), marker=".", color=COLORS[policy], label=policy)
        ax.set(title=NAMES[split], xlabel="Prediction horizon (steps)", ylabel="Velocity RMSE (m/s)")
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(ncol=2, frameon=False, fontsize=8)
    save(fig, "parameter_transfer.png")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    fractions = (1, 5, 10, 25, 50, 100)
    for policy in LABELS:
        groups = [select(runs, policy, fraction) for fraction in fractions]
        pairs = [(frac, by_horizon(group, "id", "velocity_rmse_mps"))
                 for frac, group in zip(fractions, groups) if group]
        if pairs:
            x, y = zip(*pairs)
            ax.errorbar(x, [mean(vals) for vals in y], yerr=[np.std(vals) for vals in y],
                        marker="o", markersize=4, capsize=2, color=COLORS[policy], label=f"{policy}  {LABELS[policy]}")
    ax.set(xscale="log", xlabel="Training families used (%)", ylabel="20-step velocity RMSE (m/s)",
           title="Sample efficiency at a fixed optimization budget", xticks=fractions, xticklabels=fractions)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, "sample_efficiency.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    plot_file = root / "friction" / "F-100-17-predictions.npz"
    if plot_file.exists():
        with np.load(plot_file) as data:
            i, j = np.triu_indices(data["truth"].shape[1], 1)
            actual = data["truth"][:, i, -1, 1] - data["truth"][:, j, -1, 1]
            pred = data["predicted"][:, i, -1, 1] - data["predicted"][:, j, -1, 1]
        ax = axes[0]
        extent = max(abs(actual).max(), abs(pred).max())
        ax.plot([-extent, extent], [-extent, extent], color="#78848f", linestyle="--", linewidth=1)
        ax.scatter(actual, pred, s=7, alpha=.25, color=COLORS["F"])
        ax.set(xlabel="Simulator velocity change (m/s)", ylabel="Predicted velocity change (m/s)",
               title="Matched-family edits, model F")
    ax = axes[1]
    modes = ("missing", "shuffle", "no_properties", "no_edges", "no_direction_edges",
             "interface", "permuted", "irrelevant_property")
    for index, (phase, label) in enumerate(((runs, "Friction"), (comp, "Composition"))):
        group = select(phase, "F")
        if group:
            values = np.array([[fit["interventions"][mode]["change_from_clean_velocity_rms_mps"][-1]
                                for mode in modes] for fit in group])
            ax.barh(np.arange(len(modes)) + (index - .5) * .34, values.mean(0), .33, label=label)
    ax.set(yticks=range(len(modes)), yticklabels=[mode.replace("_", " ") for mode in modes],
           xlabel="Velocity effect of intervention (m/s)", title="Frozen-checkpoint interventions")
    ax.legend(frameon=False)
    save(fig, "counterfactual_interventions.png")

    if plot_file.exists():
        with np.load(plot_file) as data:
            symbols = data["node_ids"][0, :, 1]
            present = symbols != 0
            weights = data["attention"][0].mean(axis=0)[:, present]
        fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
        image = ax.imshow(weights, aspect="auto", cmap="viridis")
        ax.set(title="Cross-attention for one friction example, model F", xlabel="Formal node",
               ylabel="Spatial query token", xticks=np.arange(present.sum()),
               xticklabels=[SYMBOLS[index - 1] for index in symbols[present]])
        ax.tick_params(axis="x", rotation=45)
        fig.colorbar(image, ax=ax, label="Mean attention across four heads")
        save(fig, "attention_example.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    phases = {phase: read_runs(args.root, phase) for phase in ("pilot", "friction", "composition")}
    (args.root / "RESULTS.md").write_text(tables(phases))
    if not args.tables_only:
        figures(args.root, phases)


if __name__ == "__main__":
    main()
