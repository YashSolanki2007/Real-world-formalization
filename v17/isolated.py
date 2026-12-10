"""Score held-out laws with mass held identical across every compared trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from v16.train import measures
from .data import NOVEL
from .evaluate import restore
from .train import Data, load, predict


def isolated(raw):
    count = raw["mass"].shape[1]
    result = {key: (value[:, :4] if key in {"future", "mass", "edge", "values", "coupling", "numeric",
                                             "text_id", "env", "video"} and value.ndim >= 2 and
                    value.shape[1] == count else value)
              for key, value in raw.items()}
    np.testing.assert_allclose(result["mass"], np.repeat(result["mass"][:, :1], 4, axis=1))
    return result


def main(args):
    roots = ("main", "transfer", "transfer-align")
    groups = []
    prepared = {law: isolated(load(args.data / f"{law}.npz")) for law in NOVEL}
    for stage in roots:
        for path in sorted((args.study / stage / "weights").glob("?-*-w96-f100-s1800*.pt")):
            if path.name[0] not in "ABEFGHIJLM":
                continue
            parameters, stats, model, cache = restore(path, args.data, args.device)
            record = {"stage":stage, "checkpoint":path.name, "model":parameters.model,"seed":parameters.seed,
                      "strategy":parameters.strategy,"tag":parameters.tag,"tests":{}}
            for law, raw in prepared.items():
                data = Data(raw, stats, torch.device(args.device))
                forecast, *_ = predict(parameters, model, data, cache, stats)
                record["tests"][law] = measures(forecast, raw["future"], raw["mask"])
            groups.append(record)
            print(stage, path.name, [record["tests"][law]["cf_velocity_rmse_mps"][-1] for law in NOVEL], flush=True)
    Artifacts(args.study).json("novel_fixed_mass_replay.json", groups)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    main(cli.parse_args())
