"""Replay saved checkpoints to remove one named property node at a time."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import DATA_SEED, generate
from .model import WorldModel
from .train import DeviceData, collect, metrics, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", choices=("friction", "composition"), required=True)
    args = parser.parse_args()

    device = torch.device("cpu")
    phase_offset = 500 if args.phase == "composition" else 0
    evaluation = generate(args.phase, "id", 192, DATA_SEED + phase_offset + 2)
    results = []
    for checkpoint in sorted((args.root / args.phase / "weights").glob("[EF]-100-*.pt")):
        state = torch.load(checkpoint, weights_only=True, map_location=device)
        scale = SimpleNamespace(**{key: torch.tensor(value) for key, value in state["scale"].items()})
        model = WorldModel(state["model_id"])
        model.load_state_dict(state["model"])
        model.eval()
        data = DeviceData(evaluation, scale, device)
        prediction, _ = collect(model, data, 24, scale)
        reference = truth(data, scale)
        changes = {"clean": metrics(prediction, reference)}
        for mode in ("no_mass_node", "no_friction_node"):
            altered, _ = collect(model, data, 24, scale, intervention=mode)
            changes[mode] = metrics(altered, reference)
            changes[mode]["velocity_change_from_clean_mps"] = np.sqrt(
                np.mean((altered[..., -1, 1] - prediction[..., -1, 1]) ** 2)
            ).item()
        results.append({"policy": state["model_id"], "seed": state["seed"], "metrics": changes})
    if len(results) != 6:
        raise RuntimeError(f"Expected six checkpoints for {args.phase}, found {len(results)}")
    (args.root / args.phase / "individual_node_ablations.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
