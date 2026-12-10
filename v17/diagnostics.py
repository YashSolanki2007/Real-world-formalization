"""Frozen blueprint arithmetic, interpolation and signed-force counterfactuals."""

import argparse
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from v15.physics import rollout
from .data import describe, tokens
from .evaluate import restore
from .model import Blueprint
from .train import Data, load


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b)**2)))


def edit_reference(raw):
    size = len(raw["images"])
    m = raw["mass"][:, 0, 0].astype(float)
    velocity = raw["current"][:, 0, 1]
    position = raw["current"][:, 0, 0]
    params = np.zeros((size, 2, 5))
    params[..., 0] = .3
    params[..., 3] = (-4., 4.)
    actual = rollout(position[:, None], velocity[:, None], raw["actions"], m[:, None], params)
    edge = [[1,0,-1], [4,0,-1]]
    words = [[describe(mass, edge, [[.3,1,0], [4,direction,0]], "standard")
              for direction in (-1,1)] for mass in m]
    return np.stack([np.stack([tokens(t) for t in row]) for row in words]), actual


@torch.inference_mode()
def probe(path, source, device):
    args, stats, model, cache = restore(path, source, device)
    test = load(source / "mu_inside.npz")
    x = Data(test, stats, torch.device(device))
    order = np.argsort(test["numeric"][..., 1], axis=1)
    low, high = order[:, 0], order[:, -1]
    mid = np.abs(test["numeric"][..., 1] - .25).argmin(1)
    lookup = np.stack((low, mid, high), axis=-1)
    validity = test["numeric"][np.arange(len(low))[:,None], lookup, 1]
    np.testing.assert_allclose(validity, np.tile([.15,.25,.35], (len(mid),1)), atol=1e-6)
    preds, true_mid, latent_sweeps, swapped, equivalent, force_preds = [], [], [], [], [], []
    words, ground = edit_reference(test)
    text_force = torch.as_tensor(words, dtype=torch.long, device=device)
    donor = None
    for indices in torch.arange(len(x.images), device=device).split(16):
        ii = indices.cpu().numpy()
        sentence_ids = test["text_id"][ii[:, None], lookup[ii], 0]
        sentence_ids = torch.as_tensor(sentence_ids, device=device)
        history = x.images[indices, 0].float() / 255
        act = x.actions[indices]
        encoded = [model.text(cache.tokens[sentence_ids[:, k]]) for k in range(3)]
        lo, actual, hi = encoded
        mix_mask = lo.valid | hi.valid
        numeric = torch.zeros((len(ii), 1, 14), device=device)

        def run(b):
            dummy_words = cache.tokens[sentence_ids[:, 1:2]]
            p = model(history, act, dummy_words, numeric, blueprint=b)[0]
            return (p[:, 0, 0, -1, 1].float() * stats[1][1] + stats[0][1]).cpu().numpy()

        def mix(scale):
            return Blueprint((1-scale)*lo.words + scale*hi.words, (1-scale)*lo.pooled + scale*hi.pooled, mix_mask)

        sweep = np.stack([run(mix(alpha)) for alpha in np.linspace(0,1,5)], axis=-1)
        latent_sweeps.append(sweep)
        preds.append(run(actual))
        true_mid.append(test["future"][ii, mid[ii], 0, -1, 1])
        if donor is None:
            donor_m = test["mass"][0, 0, 0]
            donor_words = cache.tokens[sentence_ids[0, [0, 2]]]
            q = model.text(donor_words)
            donor = (q.words[1:2]-q.words[0:1], q.pooled[1:2]-q.pooled[0:1], q.valid.any(dim=0))
        transferred = Blueprint(lo.words + donor[0], lo.pooled + donor[1], lo.valid | donor[2])
        match = test["mass"][ii, 0, 0] != donor_m
        swapped.extend((run(transferred)[match] - run(lo)[match]).tolist())
        equivalent.extend((run(hi)[match] - run(lo)[match]).tolist())
        moved = model(history, act, text_force[indices], torch.zeros((len(ii), 2, 14), device=device))[0]
        force_preds.append((moved[:, :, 0, -1, 1].float() * stats[1][1] + stats[0][1]).cpu().numpy())
    p, reference = np.concatenate(preds), np.concatenate(true_mid)
    sweep = np.concatenate(latent_sweeps)
    forces = np.concatenate(force_preds)
    delta_truth = ground[:, 1, -1, 1] - ground[:, 0, -1, 1]
    delta = forces[:, 1] - forces[:, 0]
    active = np.abs(delta_truth) > .05
    direction = np.sign(sweep[:, -1] - sweep[:, 0])
    monotonic = (np.diff(sweep, axis=1) * direction[:, None] >= -.0001).all(axis=-1)
    return {
        "model": args.model, "strategy": args.strategy, "seed": args.seed,
        "families": len(test["images"]),
        "latent_midpoint_velocity_rmse": rmse(sweep[:, 2], reference),
        "literal_midpoint_velocity_rmse": rmse(p, reference),
        "fraction_monotonic_along_latent_path": float(monotonic.mean()),
        "latent_delta_transfer_vs_literal_delta_rmse": rmse(np.asarray(swapped), equivalent),
        "latent_delta_direction_match_literal_fraction": float((np.sign(swapped) == np.sign(equivalent)).mean()),
        "force_reversal_velocity_delta_rmse": rmse(delta, delta_truth),
        "force_reversal_velocity_delta_truth_rms": rmse(delta_truth, 0.),
        "force_reversal_correct_direction": float((np.sign(delta[active]) == np.sign(delta_truth[active])).mean()),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    records = []
    for path in sorted((args.study / "main" / "weights").glob("[EFHJ]-*-w96-f100-s1800.pt")):
        result = probe(path, args.data, args.device)
        records.append(result)
        print(result, flush=True)
    if not records:
        raise RuntimeError("Expected main E/F/H/J checkpoints")
    Artifacts(args.study).json("latent_and_force_edits.json", records)
