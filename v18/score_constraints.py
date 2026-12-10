"""Replay several guidance values through the same saved V18 neural policies."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np
import torch

from v5.artifacts import Artifacts
from v13.block import GRAVITY
from v18.constrained import parse_answer
from v18.control import SEEDS, make_direct_policy, scalar_context, simulate, split_metrics

MODES = {
    "v18_cached": "Original V18 Qwen (earlier prompt and parser)",
    "free": "Free decoding (raw JSON required)",
    "free_unwrapped": "Free decoding (Markdown fence removed)",
    "constrained": "JSON-constrained decoding",
    "repair": "Original V18 calculation, constrain missing handoffs only",
    "exact": "Exact answer substituted",
}


def case_key(row):
    return tuple(row[k] for k in ("mu", "mass", "target", "split"))


def exact_answer(row):
    actuator = row["mu"] * GRAVITY
    force = row["mass"] * actuator
    return json.dumps({"force_n": round(force, 6), "actuator_acceleration_mps2": round(actuator, 6)})


def unwrap(reply):
    fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", reply, flags=re.S | re.I)
    return fence[1] if fence else reply


def evaluate_answers(rows, prior, repairs):
    evaluated = []
    for row in rows:
        cached = prior[case_key(row)]
        exact = exact_answer(row)
        answers = {mode: parse_answer(row[mode]) for mode in ("free", "constrained")}
        answers["free_unwrapped"] = parse_answer(unwrap(row["free"]))
        previous = {key: cached[key] for key in ("force_n", "actuator_acceleration_mps2")}
        answers["v18_cached"] = ("invalid", None) if None in previous.values() else ("numeric", previous)
        answers["exact"] = parse_answer(exact)
        if repairs:
            answers["repair"] = parse_answer(repairs[case_key(row)]["json"])
        evaluated.append({**row, "exact_json": exact, "answers": answers})
    return evaluated


def answer_metrics(rows, mode):
    answers = [row["answers"][mode] for row in rows]
    commands = [answer for kind, answer in answers if kind == "numeric"]
    errors = [abs(row["mu"] * GRAVITY - answer["actuator_acceleration_mps2"])
              for row, (kind, answer) in zip(rows, answers) if kind == "numeric"]
    return {
        "numeric": len(commands), "unknown": sum(kind == "unknown" for kind, _ in answers),
        "invalid": sum(kind == "invalid" for kind, _ in answers),
        "close": sum(error <= .02 for error in errors),
        "actuator_mae_when_numeric": mean(errors) if errors else None,
    }


def run(args):
    run_data = json.loads((args.out / "replies.json").read_text())
    baseline = json.loads((args.baseline / "coach.json").read_text())
    prior = {case_key(row): row for row in baseline["cases"]}
    repair_path = args.out / "repaired.json"
    repairs = {}
    if repair_path.exists():
        repaired = json.loads(repair_path.read_text())
        repairs = {case_key(row): row for row in repaired["cases"]}
    modes = {mode: label for mode, label in MODES.items() if mode != "repair" or repairs}
    rows = evaluate_answers([row for row in run_data["cases"] if not row["coefficient_missing"]], prior, repairs)
    missing = [row for row in run_data["cases"] if row["coefficient_missing"]]
    held = [row for row in rows if row["split"] in ("interpolation", "extrapolation")]
    split = np.array([row["split"] for row in rows])
    true_hold = np.array([row["mu"] for row in rows]) * GRAVITY
    fallback = float(true_hold[split == "train"].mean())
    rollouts, metrics = {mode: [] for mode in modes}, {mode: [] for mode in modes}
    for seed in SEEDS:
        model = make_direct_policy()
        checkpoint = args.baseline / f"direct-coach_answer-{seed}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        for mode in modes:
            hints = np.array([answer["actuator_acceleration_mps2"] if kind == "numeric" else fallback
                              for kind, answer in (row["answers"][mode] for row in rows)])
            context = torch.from_numpy(scalar_context(hints / GRAVITY))
            outcome = simulate(lambda obs: 25 * model(torch.cat((obs, context), dim=1)).squeeze(-1), rows)
            rollouts[mode].append({"seed": seed, "rollouts": outcome})
            metrics[mode].append({"seed": seed, "metrics": split_metrics(outcome, true_hold, split)})

    summary = {mode: {"all": answer_metrics(rows, mode), "held": answer_metrics(held, mode)} for mode in modes}
    abstained = {mode: sum(parse_answer(row[mode])[0] == "unknown" for row in missing)
                 for mode in ("free", "constrained")}
    store = Artifacts(args.out)
    store.json("evaluation.json", {"baseline": str(args.baseline), "cases": rows,
                                   "abstentions_when_coefficient_missing": abstained,
                                   "answer_metrics": summary, "controller_metrics": metrics, "rollouts": rollouts})
    lines = [
        "# V18 follow-up · constrained Qwen output", "",
        "The frozen Qwen checkpoint received the same blueprint and JSON-only prompt in both new decoding conditions. "
        "The grammar allows two nonnegative decimals below 100, with up to six fractional digits, or an explicit "
        "unknown response. It masks disallowed tokens before greedy selection. Both conditions use the same cases.", "",
        f"Qwen generated {len(rows)} complete-input prompts and {len(missing)} probes with the coefficient withheld "
        f"in {run_data['wall_seconds']:.1f} seconds on {run_data['device']}. "
        "The saved V18 motor controller checkpoints were loaded as-is. Any reply with no usable command uses the "
        "original training-mean command. The exact-answer arm substitutes the simulator's correct JSON at the "
        "same handoff, with the same validation, normalization, and downstream weights.", "",
        "| Guidance | Valid numbers | Explicit unknown | Invalid response | Command within 0.02 m/s² | First action MAE¹ (m/s²) | First 0.5 s speed MAE¹ (m/s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, label in modes.items():
        counts = summary[mode]["all"]
        held_metrics = [run["metrics"]["held_coefficient"] for run in metrics[mode]]
        first = mean(r["first_action_mae_mps2"] for r in held_metrics)
        speed = mean(r["first_half_second_speed_mae_mps"] for r in held_metrics)
        lines.append(f"| {label} | {counts['numeric']}/{len(rows)} | {counts['unknown']} | {counts['invalid']} "
                     f"| {counts['close']}/{len(rows)} | {first:.4f} | {speed:.4f} |")
    lines.extend([
        "", "¹ Control metrics average the same three checkpoints over held-out coefficients at familiar masses, "
        "starting at target speed. Answer counts in the table cover the complete-input prompts, including training contexts.", "",
        f"When the coefficient was withheld, free decoding explicitly abstained on {abstained['free']}/{len(missing)} "
        f"probes and constrained decoding abstained on {abstained['constrained']}/{len(missing)}. "
        "Valid JSON only establishes the shape of the reply. The exact-answer conditions isolate the effect of guidance "
        "quality on a fixed, learned downstream controller. This environment uses a simulated physics transition and "
        "does not include a separate learned dynamics model.", "",
    ])
    if repairs:
        generated = sum(row["source"] == "constrained_completion" for row in repairs.values())
        lines.extend([f"The repair condition preserved the numbers from {len(repairs) - generated} original replies. "
                      f"For the other {generated}, it supplied Qwen's cached arithmetic text and constrained only "
                      "the final JSON continuation. The repair step had no access to the exact answer.", ""])
    report = "\n".join(lines)
    store.data("REPORT.md", report.encode())
    print(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, default=Path("results/qwen_blueprint_handoff_final"))
    run(cli.parse_args())


if __name__ == "__main__":
    main()
