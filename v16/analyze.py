"""Probe interaction latents and estimate operator FLOPs on frozen checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from v5.artifacts import Artifacts
from v15.physics import G
from .compiler import KINDS
from .model import Dynamics
from .scenes import MULTI_SEED, MULTI_SPLITS, multi
from .train import DeviceScenes, predict


def analytical_labels(data):
    kind, dst, src = np.moveaxis(data.edge, -1, 0)
    strength, direction, anchor = np.moveaxis(data.values, -1, 0)
    local_x = np.take_along_axis(data.current[:, None, :, 0], dst, axis=-1)
    local_v = np.take_along_axis(data.current[:, None, :, 1], dst, axis=-1)
    peer_x = np.take_along_axis(data.current[:, None, :, 0], np.maximum(src, 0), axis=-1)
    peer_v = np.take_along_axis(data.current[:, None, :, 1], np.maximum(src, 0), axis=-1)
    local_mass = np.take_along_axis(data.mass, dst, axis=-1)
    peer_x = np.where(src >= 0, peer_x, anchor)
    peer_v = np.where(src >= 0, peer_v, 0)
    force = np.select(
        [kind == i for i in range(1, 6)],
        [-strength * local_mass * G * np.sign(local_v), strength * (peer_v - local_v),
         strength * (peer_x - local_x), strength * direction, local_mass * G * strength * direction],
    )
    one_step_dv = np.take_along_axis(data.future[..., 0, 1], dst, axis=-1) - local_v
    return force, strength, local_mass, one_step_dv


def probe(x, y, families):
    # Split complete visual families, never edges from a family across train/test.
    fit = families % 5 != 0
    x = x.astype(np.float64)
    spread = x[fit].std(axis=0).clip(1e-5)
    z = (x - x[fit].mean(axis=0)) / spread
    reference = y[fit].mean(axis=0)
    solution = np.linalg.solve(z[fit].T @ z[fit] + 4 * np.eye(z.shape[-1]),
                               z[fit].T @ (y[fit] - reference))
    prediction = z[~fit] @ solution + reference
    baseline = np.sqrt(((y[~fit] - reference)**2).mean(axis=0))
    rmse = np.sqrt(((prediction - y[~fit])**2).mean(axis=0))
    valid_force_dir = abs(y[~fit, 0]) > .1
    return {
        "fit_edges": int(fit.sum()), "held_out_edges": int((~fit).sum()),
        "columns": ["force_n", "strength", "mass_kg", "whole_object_one_step_delta_velocity_mps"],
        "rmse": rmse.tolist(), "mean_only_rmse": baseline.tolist(),
        "force_direction_accuracy": float((np.sign(prediction[valid_force_dir, 0]) ==
                                           np.sign(y[~fit][valid_force_dir, 0])).mean()),
    }


def flops(model, data, device, stats):
    stored = DeviceScenes(data, device, stats)
    images, actions, wiring, _, _ = stored.take(torch.arange(1, device=device))
    with torch.inference_mode(), FlopCounterMode(display=False) as meter:
        model(images, actions, wiring)
    return int(meter.get_total_flops() / wiring.masses.shape[1])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    dev = torch.device(args.device)
    offset = MULTI_SPLITS.index("rewire") + 2
    data = multi("rewire", 144, MULTI_SEED + offset)
    targets = np.stack(analytical_labels(data), axis=-1)
    family = np.broadcast_to(np.arange(len(data.mask))[:, None, None], data.edge.shape[:3])
    rows = []
    for checkpoint in sorted((args.root / "multi" / "weights").glob("?-100-*-s1400.pt")):
        state = torch.load(checkpoint, weights_only=True, map_location=dev)
        policy = state["variant"]
        if state["seed"] != 17 and policy not in {"F", "H", "I", "K"}:
            continue
        model = Dynamics(policy, width=state["width"], latent=state["latent"], message=state["message"]).to(dev)
        model.load_state_dict(state["state"])
        model.eval()
        stats = tuple(torch.tensor(value, device=dev) for value in state["stats"])
        rec = {"model": policy, "seed": state["seed"], "approx_flops_train_per_trajectory": {}}
        if state["seed"] == 17:
            for split in ("rewire", "chain4", "chain6", "chain8"):
                scenes = data if split == "rewire" else multi(split, 4, MULTI_SEED)
                estimate = flops(model, scenes, dev, stats)
                rec["approx_flops_train_per_trajectory"][split] = {
                    "forward_operations": estimate, "training_estimate_3x": 3 * estimate,
                }
        if policy in {"F", "H", "I", "K"}:
            actual = DeviceScenes(data, dev, stats)
            _, latents = predict(model, actual, stats, 18, trace=True)
            probes = {}
            for i, kind in enumerate(KINDS, 1):
                idx = data.edge[..., 0] == i
                probes[kind] = probe(latents[idx], targets[idx], family[idx])
            rec["linear_probes"] = probes
        rows.append(rec)
        print(policy, state["seed"], rec.get("approx_flops_train_per_trajectory", {}).get("rewire"), flush=True)
    Artifacts(args.root).json("operator_cost_and_latent_probes.json", rows)


if __name__ == "__main__":
    main()
