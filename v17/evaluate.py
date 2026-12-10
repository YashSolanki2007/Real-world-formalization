"""Run frozen V17 student checkpoints from observations, actions and raw text."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from v16.model import Dynamics
from v16.train import measures
from .data import VARIANTS, tokens
from .model import Student
from .train import Data, calibration, load, predict


def restore(path, root, device, teacher_path=None):
    payload = torch.load(path, weights_only=True, map_location=device)
    args = SimpleNamespace(**payload["settings"])
    stats = tuple(torch.as_tensor(value, dtype=torch.float32, device=device) for value in payload["stats"])
    model = (Dynamics("G", width=128) if args.model == "C" else
             Student(args.model, width=args.width, pooling=args.pooling, injection=args.injection,
                     probabilistic=args.probabilistic, strategy=args.strategy)).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    vocabulary = json.loads((root / "language.json").read_text())["texts"]
    table = torch.as_tensor(np.stack([tokens(word) for word in vocabulary]), device=device).long()
    teacher = None
    if args.model == "K":
        if teacher_path is None:
            raise ValueError("K is the external Qwen adapter and requires an inference cache")
        with np.load(teacher_path / "teacher.npz") as cache:
            teacher = torch.as_tensor(cache["final"], device=device)
    return args, stats, model, SimpleNamespace(tokens=table, data=teacher)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--teacher", type=Path)
    cli.add_argument("--split", default="id")
    cli.add_argument("--wording", choices=VARIANTS, default="standard")
    cli.add_argument("--device", default="cpu")
    u = cli.parse_args()
    args, stats, model, cache = restore(u.checkpoint, u.data, u.device, u.teacher)
    raw = load(u.data / (u.split + ".npz"))
    data = Data(raw, stats, torch.device(u.device))
    predicted, uncertainty, *_ = predict(args, model, data, cache, stats, style=VARIANTS.index(u.wording))
    result = measures(predicted, raw["future"], raw["mask"])
    if uncertainty is not None:
        result["calibration"] = calibration(predicted, uncertainty, raw["future"])
    print(json.dumps(result, indent=2, allow_nan=False))
