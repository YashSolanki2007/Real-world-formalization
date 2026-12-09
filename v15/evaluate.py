"""Recompute held-out metrics from a frozen world model checkpoint."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .data import COMPOSITION_SPLITS, FRICTION_SPLITS, read
from .model import MODELS, WorldModel
from .train import DeviceData, collect, metrics, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--phase", choices=("friction", "composition"), required=True)
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    saved = torch.load(args.checkpoint, weights_only=True, map_location=device)
    policy = saved["model_id"]
    model = WorldModel(policy).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    scale = SimpleNamespace(**{
        key: torch.as_tensor(value, dtype=torch.float32, device=device)
        for key, value in saved["scale"].items()
    })
    use_graph = MODELS[policy][0] in {"flat", "graph"}
    defaults = FRICTION_SPLITS if args.phase == "friction" else COMPOSITION_SPLITS
    results = {}
    for split in args.split or defaults:
        data = DeviceData(read(args.data, split), scale, device, use_graph=use_graph)
        predicted, _ = collect(model, data, 16, scale)
        results[split] = metrics(predicted, truth(data, scale))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
