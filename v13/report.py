"""Summarize paired live friction changes from frozen policy rollouts."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .block import GRAVITY, MASS, REFERENCE_MU, TARGETS, TRAIN_MU
from .experiment import POLICIES

POLICY_LABELS = {
    "observations": "Observations only",
    "numeric": "Numeric coefficient",
    "executed": "Executed law + small policy",
    "qwen_coefficient": "Qwen + coefficient text",
    "qwen_law": "Qwen + coefficient and law",
}


def metrics(rows, training_coefficients):
    unseen = [row for row in rows if row["mu"] not in training_coefficients]
    old = next(row for row in rows if row["mu"] == REFERENCE_MU)
    example = next(row for row in rows if row["mu"] == 0.72)
    first_force_error = [
        abs(force - row["mu"] * MASS * GRAVITY)
        for row in unseen for force in row["steps"][0]["force_n"]
    ]
    first_half_second = [
        abs(error) for row in unseen for step in row["steps"][:10] for error in step["error_mps"]
    ]
    last_speed_error = [
        abs(error) for row in unseen for error in row["steps"][-1]["error_mps"]
    ]
    force_gain = [
        (force - before) / ((row["mu"] - REFERENCE_MU) * MASS * GRAVITY)
        for row in unseen
        for force, before in zip(row["steps"][0]["force_n"], old["steps"][0]["force_n"])
    ]
    return {
        "first_force_mae_n": mean(first_force_error),
        "first_half_speed_mae_mps": mean(first_half_second),
        "speed_mae_at_2s_mps": mean(last_speed_error),
        "first_force_gain": mean(force_gain),
        "example_force_reference_n": old["steps"][0]["force_n"],
        "example_force_new_n": example["steps"][0]["force_n"],
        "first_force_mae_by_mu_n": {
            f"{row['mu']:.2f}": mean(
                abs(force - row["mu"] * MASS * GRAVITY) for force in row["steps"][0]["force_n"]
            )
            for row in unseen
        },
    }


def summary(root):
    results = {}
    for regime in TRAIN_MU:
        results[regime] = {}
        for policy in POLICIES:
            runs = []
            for path in sorted((root / regime).glob(f"{policy}-*.json")):
                data = json.loads(path.read_text())
                fit = data["fit"]
                if fit["regime"] != regime or fit["policy"] != policy:
                    raise ValueError(f"Unexpected run metadata in {path}")
                runs.append({
                    "fit": fit,
                    "metrics": {
                        mode: metrics(rows, fit["train_mu"])
                        for mode, rows in data["rollouts"].items()
                    },
                })
            if runs:
                results[regime][policy] = runs
    return results


def format_metric(runs, mode, metric):
    values = [run["metrics"][mode][metric] for run in runs]
    return f"{mean(values):.3f}" if len(values) == 1 else f"{mean(values):.3f} ± {stdev(values):.3f}"


def markdown(results):
    lines = [
        "# Sliding block friction transfer",
        "",
        f"Target speeds were {TARGETS[0]:g} and {TARGETS[1]:g} m/s. The block started on target "
        f"with identical history at μ = {REFERENCE_MU:.2f}, then friction changed between control "
        "ticks. Policies were frozen. Metrics average all unseen coefficients and both speeds. "
        "Values after ± show sample standard deviation across training seeds.",
        "",
        "The block had a mass of 1 kg, a 50 ms control tick, and a ±25 N force limit. "
        "Single-coefficient training used μ = 0.30. Varied training used μ in "
        "{0.12, 0.22, 0.30, 0.40, 0.52, 0.62}. Held-out coefficients were "
        "{0.07, 0.17, 0.35, 0.56, 0.72, 0.86}. All policies learned from the same "
        "16,384 synthetic force labels per matching training seed. The current-context rows "
        "use the simulator's true coefficient as input wherever the policy receives one.",
        "",
        "## Current coefficient",
        "",
        "| Training μ | Policy | Seeds | Trainable parameters | First force MAE (N) | First 0.5 s speed MAE (m/s) | 2 s speed MAE (m/s) | First force gain |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    main_metrics = (
        "first_force_mae_n", "first_half_speed_mae_mps", "speed_mae_at_2s_mps", "first_force_gain"
    )
    for regime, policies in results.items():
        for policy, runs in policies.items():
            values = [format_metric(runs, "current", key) for key in main_metrics]
            param_count = runs[0]["fit"]["trainable_parameters"]
            cells = [regime, POLICY_LABELS[policy], str(len(runs)), f"{param_count:,}", *values]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "## First force MAE when the coefficient is stale or withheld",
        "",
        "| Training μ | Policy | Current (N) | Stale (N) | Missing (N) |",
        "|---|---|---:|---:|---:|",
    ])
    for regime, policies in results.items():
        for policy, runs in policies.items():
            if "stale" not in runs[0]["metrics"]:
                continue
            values = [
                format_metric(runs, mode, "first_force_mae_n")
                for mode in ("current", "stale", "missing")
            ]
            lines.append("| " + " | ".join((regime, POLICY_LABELS[policy], *values)) + " |")
    lines.extend([
        "",
        "A force gain of 1 is the physically correct first-tick change in force per change in "
        "μ, normalized by the block weight. A gain of 0 means the first force stayed constant "
        "across friction switches.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    results = summary(root)
    (root / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (root / "REPORT.md").write_text(markdown(results))


if __name__ == "__main__":
    main()
