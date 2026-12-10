"""Measure a changed resistance law with frozen V18 controller checkpoints."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from v5.artifacts import Artifacts
from v13.block import FORCE_LIMIT, GRAVITY, MASS, STEP, advance
from v18.control import SEEDS, make_direct_policy, metric, scalar_context, simulate
from v18.law_swap import REFERENCE_SPEED, scenarios

METHODS = {
    "dry_only": "Old dry-friction guidance, exact before the swap",
    "stale_qwen": "Qwen with the old dry blueprint",
    "current_qwen": "Qwen with the current blueprint",
    "numeric_equation": "Numeric law and coefficient, evaluated directly",
    "oracle": "Exact steady-speed command from the simulator",
}
REASONING_TARGET = {"correct_edit_directions": 8, "accurate_drag_commands": 10,
                    "max_post_swap_speed_mae_mps": .05}


def transition(velocity, motor, coefficient, drag):
    """Integrate each block under dry resistance or linear viscous drag."""
    dry_next = advance(velocity, motor * MASS, coefficient)
    rate = coefficient * GRAVITY / REFERENCE_SPEED
    response = np.divide(-np.expm1(-rate * STEP), rate, out=np.full_like(rate, STEP), where=rate != 0)
    drag_next = velocity + (np.clip(motor, -FORCE_LIMIT, FORCE_LIMIT) - rate * velocity) * response
    return np.where(drag, drag_next, dry_next)


def matched_oracle(targets, dynamics):
    """Find the command that leaves target speed unchanged in the actual simulator."""
    lower = np.full_like(targets, -FORCE_LIMIT)
    upper = np.full_like(targets, FORCE_LIMIT)
    for _ in range(52):
        mid = (lower + upper) / 2
        too_low = dynamics(targets, mid) < targets
        lower = np.where(too_low, mid, lower)
        upper = np.where(too_low, upper, mid)
    return (lower + upper) / 2


def frames(rows, expected):
    mu = np.array([row["mu"] for row in rows])
    targets = np.array([row["target"] for row in rows])
    drag = np.array([row["law"] == "drag" for row in rows])
    # The numeric comparison receives k, v_ref and the law exponent, then evaluates at the objective speed.
    numeric = GRAVITY * mu * (targets / REFERENCE_SPEED)**drag.astype(int)
    dry = GRAVITY * mu
    answered = np.array([row["actuator_acceleration_mps2"] is not None for row in rows])
    qwen = np.array([row["actuator_acceleration_mps2"] if ok else prev
                     for row, ok, prev in zip(rows, answered, dry)])
    cached = {(row["mu"], row["target"]): u for row, u in zip(rows, qwen) if row["law"] == "dry"}
    stale = np.array([cached[row["mu"], row["target"]] for row in rows])
    return {"dry_only": dry, "stale_qwen": stale, "current_qwen": qwen,
            "numeric_equation": numeric, "oracle": expected}


def guidance_metrics(rows, suggestions, expected):
    dry_pairs = {(row["mu"], row["target"]): i for i, row in enumerate(rows) if row["law"] == "dry"}
    delta, correct_delta = [], []
    for i, row in enumerate(rows):
        if row["law"] == "drag" and row["target"] != REFERENCE_SPEED:
            paired = dry_pairs[row["mu"], row["target"]]
            delta.append(suggestions[i] - suggestions[paired])
            correct_delta.append(expected[i] - expected[paired])
    delta = np.array(delta)
    correct_delta = np.array(correct_delta)
    return {"edit_sign_correct": int((np.sign(delta) == np.sign(correct_delta)).sum()),
            "edit_sign_total": len(delta),
            "edit_delta_mae_mps2": float(np.abs(delta - correct_delta).mean())}


def score(args):
    coach = json.loads((args.out / "coach.json").read_text())
    rows = coach["cases"]
    expected_cases = {(case["law"], case["mu"], case["target"]) for case in scenarios()}
    received_cases = {(case["law"], case["mu"], case["target"]) for case in rows}
    if received_cases != expected_cases or len(rows) != len(expected_cases):
        raise ValueError("Scoring requires all 24 distinct law-swap replies.")
    mu = np.array([row["mu"] for row in rows])
    targets = np.array([row["target"] for row in rows])
    drag = np.array([row["law"] == "drag" for row in rows])
    changed = drag & (targets != REFERENCE_SPEED)

    def dynamics(velocity, motor):
        return transition(velocity, motor, mu, drag)

    expected = matched_oracle(targets, dynamics)
    guidance = frames(rows, expected)
    assert np.allclose(guidance["numeric_equation"], expected, rtol=0, atol=1e-10)
    prior_motor = guidance["dry_only"]
    selections = {"dry": ~drag, "drag": drag, "drag_changed": changed, "drag_anchor": drag & ~changed,
                  "drag_familiar_target": drag & np.isin(targets, [5., 10.]),
                  "drag_new_target": drag & np.isin(targets, [4., 8.])}
    results = {method: [] for method in METHODS}
    for seed in SEEDS:
        policy = make_direct_policy()
        weights = args.baseline / f"direct-coach_answer-{seed}.pt"
        policy.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        policy.eval()
        for method, hint in guidance.items():
            context = torch.from_numpy(scalar_context(hint / GRAVITY))
            rollout = simulate(lambda obs: 25 * policy(torch.cat((obs, context), dim=1)).squeeze(-1), rows,
                               dynamics=dynamics, prior_motor=prior_motor)
            metrics = {split: metric(rollout, expected, mask) for split, mask in selections.items()}
            results[method].append({"seed": seed, "metrics": metrics, "rollouts": rollout})
    changes = {method: guidance_metrics(rows, hint, expected) for method, hint in guidance.items()}
    observed = {
        "correct_edit_directions": changes["current_qwen"]["edit_sign_correct"],
        "accurate_drag_commands": int((np.abs(guidance["current_qwen"][drag] - expected[drag]) <= .02).sum()),
        "post_swap_speed_mae_mps": mean(r["metrics"]["drag_changed"]["first_half_second_speed_mae_mps"]
                                       for r in results["current_qwen"]),
    }
    meets_target = (observed["correct_edit_directions"] >= REASONING_TARGET["correct_edit_directions"]
                    and observed["accurate_drag_commands"] >= REASONING_TARGET["accurate_drag_commands"]
                    and observed["post_swap_speed_mae_mps"] <= REASONING_TARGET["max_post_swap_speed_mae_mps"])
    store = Artifacts(args.out)
    store.json("evaluation.json", {"baseline": str(args.baseline), "controller_weights_frozen": True,
                                   "cases": rows, "expected": expected.tolist(),
                                   "guidance": {key: hint.tolist() for key, hint in guidance.items()},
                                   "paired_edit_metrics": changes, "results": results,
                                   "reasoning_target": {"criteria": REASONING_TARGET, "observed": observed,
                                                        "met": meets_target}})

    lines = [
        "# V18 follow-up · editing the resistance law", "",
        "The mass, gravity, target, coefficient and observations are matched within each dry/drag pair. "
        "Both laws have the same resistance at 5 m/s. The dry law holds it constant, and the drag law scales "
        "it by speed divided by 5 m/s. The controller is the original V18 Qwen-conditioned policy trained on dry friction. "
        "All three saved checkpoints are frozen. Each method uses the same scalar input channel and weights.", "",
        "In every episode the last command and observed acceleration are those of the dry equilibrium. "
        "For drag episodes the law switches at the first simulated control tick, when the new cached guidance is already "
        "available. The pilot evaluates the response after a known edit apart from the time to recognize an edit or query Qwen.", "",
        "The numeric baseline receives the same law as k, a reference speed and an exponent, and evaluates it explicitly. "
        "The exact-answer control instead finds equilibrium by stepping the simulator. They agree for these known simple laws. "
        "The current-Qwen condition uses Qwen's output, with the preceding dry command as a fallback for missing answers.", "",
        "| Guidance | Dry speed MAE | Drag speed MAE | Drag speed MAE where holding force changes | Direction of guidance change correct |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, label in METHODS.items():
        errors = [mean(r["metrics"][split]["first_half_second_speed_mae_mps"] for r in results[method])
                  for split in ("dry", "drag", "drag_changed")]
        edits = changes[method]
        fields = " | ".join(f"{error:.4f}" for error in errors)
        lines.append(f"| {label} | {fields} | {edits['edit_sign_correct']}/{edits['edit_sign_total']} |")
    lines.extend(["", "Speed MAE is in m/s over the first half-second, starting at the requested speed. "
                  "The last column examines only paired cases whose exact commands change. "
                  "The direction is evaluated before the learned controller acts.", ""])
    for law in ("dry", "drag"):
        indices = [i for i, row in enumerate(rows) if row["law"] == law]
        answered = sum(rows[i]["actuator_acceleration_mps2"] is not None for i in indices)
        error = np.abs(guidance["current_qwen"][indices] - expected[indices])
        lines.append(f"For {law}, Qwen supplied a number in {answered}/{len(indices)} cases, and its handoff was within "
                     f"0.02 m/s² in {int((error <= .02).sum())}/{len(indices)} cases including fallbacks. "
                     f"Handoff MAE was {error.mean():.4f} m/s².")
    if "thinking_requested" in coach:
        variant = coach.get("details", {}).get("quantization_level")
        mode = f" ({variant})" if variant else ""
        thinking = "enabled" if coach["thinking_requested"] else "disabled"
        repaired = sum(row["source"] == "repaired" for row in rows)
        lines.extend(["", f"Coach: `{coach['model']}`{mode}, Ollama {coach['ollama_version']}, with thinking {thinking}. "
                      f"Structured completion was needed in {repaired}/{len(rows)} cases. "
                      "The size-escalation criteria require the right change direction in at least 8/9 cases, "
                      "a command within 0.02 m/s² in at least 10/12 drag cases, and speed MAE at or below 0.050 m/s "
                      f"in the edited cases. This run {'met' if meets_target else 'fell short of'} those criteria."])
    report = "\n".join([*lines, ""])
    store.data("REPORT.md", report.encode())
    print(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, default=Path("results/qwen_blueprint_handoff_final"))
    score(cli.parse_args())


if __name__ == "__main__":
    main()
