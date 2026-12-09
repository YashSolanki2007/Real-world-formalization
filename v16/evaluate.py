"""Evaluate a saved V16 checkpoint with no optimizer or parameter updates."""

import argparse
import json
from pathlib import Path

import torch

from v5.artifacts import Artifacts
from v15.data import FRICTION_SPLITS
from .model import Dynamics
from .scenes import MULTI_SPLITS, SINGLE_COMPOSITION, load
from .train import evaluate_checkpoint


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--phase", choices=("friction", "composition", "multi"), required=True)
    cli.add_argument("--split", nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--diagnostics", action="store_true")
    args = cli.parse_args()
    args.fraction = 100
    state = torch.load(args.checkpoint, weights_only=True, map_location=args.device)
    args.seed = state["seed"]
    model = Dynamics(state["variant"], width=state["width"], latent=state["latent"],
                     message=state["message"]).to(args.device).eval()
    model.load_state_dict(state["state"])
    stats = tuple(torch.tensor(s, device=args.device) for s in state["stats"])
    names = {"friction": FRICTION_SPLITS, "composition": SINGLE_COMPOSITION, "multi": MULTI_SPLITS}
    datasets = {split: load(args.data / f"{split}.npz") for split in args.split or names[args.phase]}
    scores = evaluate_checkpoint(args, model, datasets, stats, Artifacts(args.out), args.checkpoint.stem)
    print(json.dumps(scores, indent=2, allow_nan=False))
