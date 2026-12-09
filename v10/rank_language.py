"""Compare handwritten and Qwen-generated live edits with one frozen ranker."""
import argparse
from pathlib import Path
import time

import torch

from v5.artifacts import Artifacts
from v52.physics import Simulator

from .language import MODEL, api, invocation
from .rank_experiment import OUT, contact_cases, play_case
from .ranking import Ranker, RankNet


REQUESTS = {
    "literal_in_range": "At the end require A and B to be at least 53 centimetres apart.",
    "literal_extrapolation": "At the end require A and B to be at least 65 centimetres apart.",
    "weighted_definition": "Bring the position 80% A plus 20% B within 4.5 cm of the center of region 1.",
    "unseen_composition": "At the end A must be inside region 1 and B must be inside region 2.",
    "temporal_order": "A must eventually visit region 1. Until that visit, B must remain outside region 2. B must eventually visit region 2.",
}


def compare(out, checkpoint, size):
    torch.set_num_threads(2)
    started = time.perf_counter()
    frozen = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network = RankNet(frozen["width"])
    network.load_state_dict(frozen["model"])
    ranker = Ranker(network.eval().requires_grad_(False), frozen["conditioning"])
    sim = Simulator()
    cases = contact_cases(sim, size)
    tasks = []
    for index, (family, request) in enumerate(REQUESTS.items()):
        example = next(case for case in cases if case.name==family)
        expected = "\n".join(line for line in example.phases[-1][1].splitlines()
                             if not line.startswith(("OBSERVE", "DELEGATE")))
        tasks.append({"id": f"edit_{index}", "request": request+" The pusher must never touch the obstacle.",
                      "intent": family, "variant": 0, "goal": expected})
    catalogue = next(model for model in api("/api/tags")["models"] if model["model"]==MODEL)
    generation = invocation("grammar", tasks)
    rows = []
    for translated in generation["rows"]:
        cohort = [case for case in cases if case.name==translated["intent"]]
        handwritten = [row for case in cohort for row in play_case(sim, case, "handwritten", ranker, frozen["seed"])]
        generated = translated["compiled"]
        executed = []
        guard_present = generated is not None and "ALWAYS REQUIRE NOT CONTACT(pusher, obstacle_1)" in generated
        if guard_present:
            executed = [row for case in cohort for row in play_case(sim, case, "qwen", ranker, frozen["seed"], generated)]
        rows.append({"intent": translated["intent"], "requested": len(handwritten), "executed": len(executed),
                     "syntactically_valid": translated["syntax_valid"], "retained_guard": guard_present,
                     "semantic_probe_pass": translated["semantic_correct"],
                     "handwritten_task_success": sum(row["post_edit_success"] for row in handwritten),
                     "qwen_task_success": sum(row["post_edit_success"] for row in executed),
                     "qwen_safety_failures": sum(row["persistent_safety_failure"] for row in executed)})
    artifacts = Artifacts(out)
    artifacts.json("language/qwen_live_edits.json", {"model": MODEL, "digest": catalogue["digest"], "seconds": time.perf_counter()-started,
                                                   "checkpoint": str(checkpoint), "generation": generation, "cases": rows})
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT/"full")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--size", type=int, default=8)
    args = parser.parse_args()
    compare(args.out, args.checkpoint, args.size)
