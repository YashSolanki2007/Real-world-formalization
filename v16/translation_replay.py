"""Score both interfaces on the same executable examples within each wording condition."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from .compiler import compile_program, numeric_route
from .model import Dynamics
from .scenes import MULTI_SEED, MULTI_SPLITS, decode_source, multi
from .translate import VARIANTS, clean, inference, numeric_parse


@torch.inference_mode()
def run(root):
    outputs = json.loads((root / "translation" / "artifacts" / "translation_examples.json").read_text())
    original = multi("rewire", 144, MULTI_SEED + MULTI_SPLITS.index("rewire") + 2)
    bindings = {f"body{i}": i for i in range(3)}
    checkpoints = sorted((root / "multi" / "weights").glob("H-100-*-s1400.pt"))
    assert len(checkpoints) == 3
    reports = {}
    for variant in VARIANTS:
        programs = {fmt: {tuple(row["pair"]): clean(row["output"]) for row in outputs
                          if row["format"] == fmt and row["variant"] == variant and row["executable"]}
                    for fmt in ("dsl", "numeric")}
        pairs = sorted(programs["dsl"].keys() & programs["numeric"].keys())
        oracle = [numeric_route(tuple(map(float, original.mass[i, j])),
                                decode_source(original.original_edge[i, j], original.original_values[i, j]))
                  for i, j in pairs]
        circuits = {"oracle": oracle,
                    "dsl": [compile_program(programs["dsl"][pair], bindings) for pair in pairs],
                    "numeric": [numeric_parse(programs["numeric"][pair], bindings) for pair in pairs]}
        report = {"paired_scenes": len(pairs), "fits": []}
        if pairs:
            goal = np.stack([original.future[i, j] for i, j in pairs])
            for checkpoint in checkpoints:
                state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                model = Dynamics("H", width=state["width"], latent=state["latent"], message=state["message"]).eval()
                model.load_state_dict(state["state"])
                scores = {"seed": state["seed"]}
                for fmt, routes in circuits.items():
                    pred = inference(model, state["stats"], original, pairs, routes)
                    err = pred[..., -1, :] - goal[..., -1, :]
                    scores[fmt] = {"velocity_rmse_mps": float(np.sqrt(np.mean(err[..., 1]**2))),
                                   "position_rmse_m": float(np.sqrt(np.mean(err[..., 0]**2)))}
                report["fits"].append(scores)
        reports[variant] = report
    Artifacts(root / "translation").json("paired_wording_replay.json", reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
