"""Report the frozen-coach handoff pilot."""

import argparse
import json
from pathlib import Path
from statistics import mean

LABEL = {
    "observations": "Observations + fixed training-mean command",
    "numeric_coefficient": "Numeric coefficient + fitted gain",
    "coach_answer": "Qwen JSON answer",
    "before": "Qwen hidden state before calculation",
    "computed": "Qwen hidden state after calculation",
    "computed_numbers_masked": "Post-calculation hidden state, generated numbers masked",
    "neutral": "Prompt with neutral extra text",
    "computed_stale": "Post-calculation hidden state, stale blueprint",
    "oracle": "Exact equilibrium command",
}


def table(groups, labels):
    lines = [
        "| Interface | First action: interpolation | First action: extrapolation | First action: new mass and coefficient | First half-second speed error |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, label in labels.items():
        group = groups[method]
        first = [mean(r["metrics"][s]["first_action_mae_mps2"] for r in group)
                 for s in ("interpolation", "extrapolation", "new_mass")]
        speed = mean(r["metrics"]["held_coefficient"]["first_half_second_speed_mae_mps"] for r in group)
        lines.append("| " + " | ".join((label, *(f"{number:.4f}" for number in (*first, speed)))) + " |")
    return lines


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    coach = json.loads((root / "coach.json").read_text())
    ctl = json.loads((root / "controller.json").read_text())
    body = [
        "# V18 pilot · Qwen reasoning handoff", "",
        "A frozen Qwen2.5-1.5B-Instruct coach receives a separate world blueprint and speed objective. "
        "The coach runs once per configuration. The pilot caches either its structured answer, its "
        "last-token activation before generation, or its last-token activation after its written "
        "calculation with the final JSON removed. The text of the calculation itself can contain "
        "the numerical answer. A matched affine readout maps hidden features to an equilibrium "
        "motor command. All arms share the same learned feedback correction evaluated every 50 ms.", "",
        "Motor command is applied force divided by mass, in m/s². The net acceleration at steady "
        "speed is zero. The simulation uses equal static and kinetic coefficients, 9.81 m/s² gravity "
        "and a 25 m/s² motor acceleration limit. The numeric-only gain is fitted on the same "
        "training coefficients as the latent adapters. The analytic relation is a scoring oracle and "
        "defines the demonstration labels. The test coach receives the current coefficient. "
        "The separate stale-control arm uses its cached activation from coefficient 0.30.", "",
        "Training used six coefficients and 24 unique prompts. Evaluation used 12 prompts each "
        "for interpolation, extrapolation, and unseen masses. The motion and history are identical "
        "across coefficient edits. The three controller seeds reuse a single greedy teacher cache. "
        "These are simulated, low-dimensional supervised-control results.", "",
        "## Qwen answer checks", "",
        "| Split | Valid JSON | Force MAE among valid answers (N) | Motor acceleration MAE among valid answers (m/s²) |",
        "|---|---:|---:|---:|",
    ]
    for split, stats in ctl["teacher_readout"].items():
        values = [stats[k] for k in ("force_mae_n_given_parsed", "acceleration_mae_mps2_given_parsed")]
        fields = [f"{v:.4f}" if v is not None else "—" for v in values]
        body.append(f'| {split} | {stats["parsed"]}/{stats["total"]} | {" | ".join(fields)} |')
    body += [
        "",
        "## Closed loop with shared feedback", "",
        "Values average three feedback fits. First-action errors are in m/s². "
        "The rightmost metric is mean absolute speed error in m/s over the first half second "
        "across held-out coefficients at familiar masses. The answer parser validates the "
        "two numeric fields in a tagged object or in an untagged object at the end of the reply. "
        "An invalid coach answer uses the training mean command.", "",
    ]
    body.extend(table(ctl["results"], LABEL))
    body.extend([
        "", "## Learned policy predicts the full motor command", "",
        f"Each interface uses the same {ctl['direct_policy_parameters']:,}-parameter MLP and training draws. "
        "The policy learns from motor-command demonstrations. The previous observations are sampled "
        "independently from the current friction so they cannot identify the new coefficient on the first step. "
        "The latent inputs are eight principal components fitted on training contexts. The policy combines "
        "guidance and live observations in its learned layers. Metrics use the same units as above.", "",
    ])
    body.extend(table(ctl["direct_policy_results"], {
        "observations": "Observations only",
        "numeric_coefficient": "Numeric coefficient",
        "coach_answer": "Qwen JSON answer",
        "before": "Qwen hidden state before calculation",
        "computed": "Qwen hidden state after calculation",
    }))
    body.extend([
        "",
        f"The feedback network has {ctl['feedback_parameters']:,} parameters. Each latent readout has "
        f"{ctl['coach_readout_parameters_per_feature_variant']:,} fitted parameters. The coach has "
        f"{coach['parameters']:,} frozen parameters and ran on {coach['device']}. "
        f"Coach capture took {coach['wall_seconds']:.1f} seconds end to end, including setup "
        "and recomputing the activations for the controls. This timing is for batched capture. "
        "A robot would pay for Qwen whenever it refreshes its guidance.", "",
        "The number-masked and neutral conditions are diagnostic perturbations. The neutral text "
        "is approximately matched for length. The readout comparison does not establish that "
        "every useful hidden feature can be captured by a scalar or by a last-token affine map.", "",
    ])
    (root / "REPORT.md").write_text("\n".join(body))


if __name__ == "__main__":
    main()
