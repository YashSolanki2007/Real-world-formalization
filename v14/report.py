"""Build the paired force and rollout report from all completed fits."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .experiment import POLICIES
from .task import LAWS, SPLITS, TRAIN_MU, TRAIN_SPEED, WITHHELD_PAIRS

LABELS = {
    "observations": "Observations only",
    "numeric": "Numeric coefficient + rule ID",
    "qwen_pooled": "Qwen, last token",
    "qwen_cross": "Qwen, cross-attention",
}
SPLIT_LABELS = {
    "held_combinations": "Held-out pairs of familiar coefficients and target speeds",
    "new_values": "New coefficients and target speeds inside the training range",
    "extrapolation": "Coefficients outside the training range",
}


def metrics(result):
    laws = result["laws"]
    expected_del = np.asarray(laws["linear"]["ideal_first_force_n"]) - laws["coulomb"]["ideal_first_force_n"]
    predicted_del = np.asarray(laws["linear"]["first_force_n"]) - laws["coulomb"]["first_force_n"]
    significant = np.abs(expected_del) > 0.1
    force_mae = [
        np.abs(np.asarray(laws[law]["first_force_n"]) - laws[law]["ideal_first_force_n"]).mean()
        for law in LAWS
    ]
    speeds = [np.abs(np.asarray(laws[law]["speed_errors_mps"])[:10]).mean() for law in LAWS]
    rewrite_mae = [
        np.abs(np.asarray(laws[law]["rewritten_first_force_n"]) - laws[law]["ideal_first_force_n"]).mean()
        for law in LAWS
    ]
    edit_errors = [
        np.abs(np.asarray(data["predicted_delta_n"]) - data["ideal_delta_n"]).mean()
        for data in result["coefficient_edit"].values()
    ]
    return {
        "first_force_mae_n": mean(force_mae),
        "speed_mae_first_half_s_mps": mean(speeds),
        "law_edit_delta_mae_n": np.abs(predicted_del - expected_del).mean(),
        "law_edit_direction_fraction": (np.sign(predicted_del[significant]) == np.sign(expected_del[significant])).mean(),
        "coefficient_edit_delta_mae_n": mean(edit_errors),
        "rewritten_force_mae_n": mean(rewrite_mae),
        "unseen_mixed_force_mae_n": np.abs(
            np.asarray(laws["mixed"]["first_force_n"]) - laws["mixed"]["ideal_first_force_n"]
        ).mean(),
    }


def summary(root):
    results = {}
    for policy in POLICIES:
        runs = []
        for path in sorted(root.glob(f"{policy}-*.json")):
            report = json.loads(path.read_text())
            fit = report["fit"]
            if fit["policy"] != policy or fit["training_log"][-1]["step"] != fit["steps"]:
                raise ValueError(f"Mismatched or incomplete run in {path}")
            runs.append({"fit": fit, "metrics": {
                split: metrics(evaluation) for split, evaluation in report["evaluation"].items()
            }})
        if runs:
            results[policy] = runs
    return results


def score(runs, split, key, percent=False):
    values = [run["metrics"][split][key] for run in runs]
    if percent:
        return f"{mean(values):.1%}"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{mean(values):.3f} ± {stdev(values):.3f}"


def build_report(results):
    lines = [
        "# Cross-attention for sliding-block physics blueprints",
        "",
        "Each training observation was paired with two blueprints. Coulomb friction has constant magnitude "
        "while sliding, and linear drag scales with signed velocity. The laws match at +5 m/s. Both "
        "Qwen policies received formulas and coefficients as text. The pooled model used the final token. "
        "The cross-attention model let five observation tokens attend to all text tokens. Both policies "
        "predicted the full signed force end to end.",
        "",
        f"Training coefficients were {', '.join(f'{mu:.2f}' for mu in TRAIN_MU)}. Training target speeds "
        f"were {', '.join(f'{v:g}' for v in TRAIN_SPEED)} m/s. The withheld coefficient–target pairs were "
        f"{', '.join(f'({mu:.2f}, {v:g})' for mu, v in WITHHELD_PAIRS)}. Observed velocity "
        "also varied around each target. Simulator history was matched on all first-action comparisons.",
        "",
        "Reported values average both laws and all cases. The ± value is sample standard deviation across seeds. "
        "The direction metric excludes cases where the ideal rule edit moves the force by 0.1 N or less. "
        "The coefficient edit changes 0.15 to 0.82 while holding the rule and observation fixed.",
        "",
        "| Policy | Trainable parameters | Seeds | Optimizer steps |",
        "|---|---:|---:|---:|",
    ]
    for policy, runs in results.items():
        fit = runs[0]["fit"]
        lines.append(f"| {LABELS[policy]} | {fit['parameters']:,} | {len(runs)} | {fit['steps']:,} |")

    for split in SPLITS:
        lines.extend([
            "",
            f"## {SPLIT_LABELS[split]}",
            "",
            "| Policy | First force MAE (N) | First 0.5 s speed MAE (m/s) | Rule-edit force delta MAE (N) | Correct rule-edit direction | Coefficient-edit force delta MAE (N) | Rewritten equation force MAE (N) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for policy, runs in results.items():
            cells = [LABELS[policy]]
            for key in ("first_force_mae_n", "speed_mae_first_half_s_mps", "law_edit_delta_mae_n",
                        "law_edit_direction_fraction", "coefficient_edit_delta_mae_n", "rewritten_force_mae_n"):
                cells.append(score(runs, split, key, percent=key == "law_edit_direction_fraction"))
            lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## Exploratory unseen law",
        "",
        "The mixed law is the mean of Coulomb friction and linear drag. Qwen saw its formula only "
        "at evaluation. The numeric controller received a midpoint rule ID as a convenient "
        "interpolation baseline. The table reports first force MAE in newtons.",
        "",
        "| Policy | Held-out pairs | New coefficients and speeds | Extrapolation |",
        "|---|---:|---:|---:|",
    ])
    for policy, runs in results.items():
        cells = [LABELS[policy]] + [score(runs, split, "unseen_mixed_force_mae_n") for split in SPLITS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join((*lines, ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    results = summary(root)
    (root / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (root / "REPORT.md").write_text(build_report(results))


if __name__ == "__main__":
    main()
