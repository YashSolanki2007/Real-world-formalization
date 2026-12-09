"""Train modular and generic world models, with family-level paired objectives."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from v5.artifacts import Artifacts
from v15.data import FRICTION_SPLITS
from v15.physics import HORIZONS
from .compiler import KINDS
from .model import MODELS, Dynamics, Wiring
from .scenes import MULTI_SPLITS, SINGLE_COMPOSITION, load, physical_rollout

FRACTIONS = (1, 5, 10, 25, 50, 100)


class DeviceScenes:
    def __init__(self, data, device, stats):
        for key in ("images", "actions", "current", "future", "mask", "mass", "edge", "values", "coupling"):
            use_int = key == "edge"
            value = torch.as_tensor(getattr(data, key), device=device)
            setattr(self, key, value.long() if use_int else value)
        self.actions = self.actions / stats[2]
        self.current = (self.current - stats[0]) / stats[1]
        self.future = (self.future - stats[0]) / stats[1]

    def take(self, rows):
        circuit = Wiring(self.mass[rows], self.edge[rows], self.values[rows], self.coupling[rows], self.mask[rows])
        return self.images[rows].float() / 255, self.actions[rows], circuit, self.current[rows], self.future[rows]


def normalizers(data, device):
    n = np.broadcast_to(data.mask[:, None, :], data.future.shape[:3])
    states = data.future[n].reshape(-1, 2)
    return tuple(torch.tensor(array, dtype=torch.float32, device=device) for array in
                 (states.mean(0), np.maximum(states.std(0), .01), max(data.actions[data.mask].std(), 1.0)))


def prediction_loss(predicted, visual, current, future, valid, cf_weight):
    residual = predicted.float() - future
    active = valid[:, None, :, None, None]
    count = valid.sum().clamp_min(1)
    dimension = np.prod(residual.shape[1:2] + residual.shape[3:])
    state_mse = (residual.square() * active).sum() / (dimension * count)
    visual_mse = ((visual.float() - current).square() * valid.unsqueeze(-1)).sum() / (2 * count)
    centered = residual - residual.mean(1, keepdim=True)
    cf_loss = (centered.square() * active).sum() / (dimension * count)
    cf_loss = cf_loss * (2 * residual.shape[1] / (residual.shape[1] - 1))
    return state_mse + .1 * visual_mse + cf_weight * cf_loss, torch.stack((state_mse, cf_loss, visual_mse))


def measures(pred, future, mask, changed=None):
    steps = np.array(HORIZONS) - 1
    error = (pred - future)[..., steps, :]
    active = np.broadcast_to(mask[:, None, :], error.shape[:3])
    position, velocity = np.sqrt(np.mean(error[active] ** 2, axis=0)).T
    i, j = np.triu_indices(pred.shape[1], 1)
    estimated = (pred[:, i] - pred[:, j])[..., steps, :]
    real = (future[:, i] - future[:, j])[..., steps, :]
    paired = np.broadcast_to(mask[:, None, :], real.shape[:3])
    diff = (estimated - real)[paired]
    expectation = real[..., 1][paired]
    guess = estimated[..., 1][paired]
    enough = abs(expectation) > .05
    good = (np.sign(guess) == np.sign(expectation)) & enough
    cf_rate = good.sum(0) / np.maximum(enough.sum(0), 1)
    per_object = []
    for slot in range(mask.shape[1]):
        rows = mask[:, slot]
        if not np.any(rows):
            continue
        e = error[rows, :, slot, :, :]
        delta_truth = real[rows, :, slot, :, 1]
        delta_pred = estimated[rows, :, slot, :, 1]
        valid_edits = abs(delta_truth) > .05
        per_object.append({
            "slot": slot, "families": int(rows.sum()),
            "position_rmse_m": np.sqrt(np.mean(e[..., 0]**2, (0, 1))).tolist(),
            "velocity_rmse_mps": np.sqrt(np.mean(e[..., 1]**2, (0, 1))).tolist(),
            "cf_velocity_rmse_mps": np.sqrt(np.mean((delta_pred-delta_truth)**2, (0, 1))).tolist(),
            "cf_direction": (((np.sign(delta_pred) == np.sign(delta_truth)) & valid_edits).sum((0, 1))
                             / np.maximum(valid_edits.sum((0, 1)), 1)).tolist(),
        })
    result = {
        "position_rmse_m": position.tolist(), "velocity_rmse_mps": velocity.tolist(),
        "cf_velocity_rmse_mps": np.sqrt(np.mean(diff[..., 1]**2, axis=0)).tolist(),
        "cf_direction": cf_rate.tolist(),
        "cf_velocity_predicted_rms": np.sqrt(np.mean(guess**2, axis=0)).tolist(),
        "cf_velocity_target_rms": np.sqrt(np.mean(expectation**2, axis=0)).tolist(),
        "families": len(mask), "per_object": per_object,
    }
    if changed is not None:
        affected = np.broadcast_to(changed[:, None, :], paired.shape) & paired
        if affected.any():
            result["affected_cf_velocity_rmse_mps"] = np.sqrt(
                np.mean((estimated[..., 1] - real[..., 1])[affected] ** 2, axis=0)
            ).tolist()
    return result


def actual_affected(data):
    result = np.zeros_like(data.mask)
    for row, (circuits, parameters) in enumerate(zip(data.edge, data.values)):
        records = [
            {(int(kind), int(dst), int(src), *map(float, props))
             for (kind, dst, src), props in zip(edges, vals) if kind}
            for edges, vals in zip(circuits, parameters)
        ]
        for record in records[0] ^ records[1]:
            _, dst, src, *_ = record
            result[row, dst] = True
            if src >= 0:
                result[row, src] = True
    return result


@torch.inference_mode()
def predict(model, scenes, stats, batch, intervention=None, trace=False, variant=None):
    frames, latent = [], []
    for rows in torch.arange(len(scenes.images), device=scenes.images.device).split(batch):
        images, actions, circuit, _, _ = scenes.take(rows)
        if variant is not None:
            circuit = variant(circuit)
        alter = None if intervention is None else intervention(circuit)
        prediction, _, edge_states = model(images, actions, circuit, intervention=alter, trace=trace)
        frames.append((prediction.float() * stats[1] + stats[0]).cpu().numpy())
        if edge_states is not None:
            latent.append(edge_states.cpu().numpy())
    return np.concatenate(frames), np.concatenate(latent) if latent else None


def per_combination(data, pred):
    source = data.original_edge[..., 0]
    structure = np.stack([(source == index).any(-1) for index in range(1, len(KINDS) + 1)], axis=-1)
    result = {}
    for flags in np.unique(structure.reshape(-1, len(KINDS)), axis=0):
        selected = (structure == flags).all(-1)
        actual = data.future[selected]
        error = (pred[selected] - actual)[..., np.array(HORIZONS) - 1, :]
        key = "+".join(kind for kind, present in zip(KINDS, flags) if present)
        result[key] = {"count": int(selected.sum()),
                       "position_rmse_m": np.sqrt(np.mean(error[..., 0]**2, (0, 1))).tolist(),
                       "velocity_rmse_mps": np.sqrt(np.mean(error[..., 1]**2, (0, 1))).tolist()}
    return result


def no_friction(circuit):
    kept = circuit.edges[..., 0] != 1
    return Wiring(circuit.masses, circuit.edges * kept.unsqueeze(-1),
                  circuit.values * kept.unsqueeze(-1),
                  circuit.coupling & kept.unsqueeze(-1) & kept.unsqueeze(-2), circuit.mask)


def permute_edges(circuit):
    order = torch.arange(circuit.edges.shape[2] - 1, -1, -1, device=circuit.edges.device)
    return Wiring(circuit.masses, circuit.edges[:, :, order], circuit.values[:, :, order],
                  circuit.coupling[:, :, order][:, :, :, order], circuit.mask)


def performance(model, data, batch):
    scenes = torch.arange(min(batch, len(data.images)), device=data.images.device)
    images, actions, circuit, _, _ = data.take(scenes)
    gpu = images.device.type == "cuda"
    with torch.inference_mode():
        for _ in range(2):
            model(images, actions, circuit)
        if gpu:
            torch.cuda.synchronize()
        started = monotonic()
        for _ in range(10):
            model(images, actions, circuit)
        if gpu:
            torch.cuda.synchronize()
    return (monotonic() - started) * 1000 / (10 * len(images) * circuit.masses.shape[1])


def diagnostics(model, data, original, stats, predictions, latents, batch):
    if latents is None:
        return {}
    altered, _ = predict(model, data, stats, batch, variant=no_friction)
    ablated, _ = predict(model, data, stats, batch,
                         intervention=lambda wiring: (wiring.edges[..., 0] != 1).flatten(0, 1))
    removed = original.edge[..., 0] != 1
    counterfactual = physical_rollout(original.current, original.actions, original.mass,
                                      original.edge * removed[..., None], original.values * removed[..., None])
    swapped_kind = original.edge.copy()
    swapped_kind[swapped_kind[..., 0] == 1, 0] = 2
    swapped_truth = physical_rollout(original.current, original.actions, original.mass,
                                     swapped_kind, original.values)

    def swap(circuit):
        edited = circuit.edges.clone()
        edited[..., 0] = torch.where(edited[..., 0] == 1, 2, edited[..., 0])
        return Wiring(circuit.masses, edited, circuit.values, circuit.coupling, circuit.mask)

    swapped, _ = predict(model, data, stats, batch, variant=swap)
    permuted, _ = predict(model, data, stats, batch, variant=permute_edges)
    valid = np.broadcast_to(original.mask[:, None, :], predictions.shape[:3])

    def rmse(candidate, target):
        return float(np.sqrt(np.mean((candidate[..., -1, 1][valid] - target[..., -1, 1][valid]) ** 2)))

    return {
        "friction_removal_truth_delta_rms": rmse(counterfactual, original.future),
        "program_removal_delta_error": rmse(altered - predictions, counterfactual - original.future),
        "latent_ablation_delta_error": rmse(ablated - predictions, counterfactual - original.future),
        "program_latent_removal_difference": rmse(ablated, altered),
        "friction_to_drag_substitution_delta_error": rmse(swapped - predictions, swapped_truth - original.future),
        "friction_to_drag_truth_delta_rms": rmse(swapped_truth, original.future),
        "edge_permutation_velocity_difference": rmse(permuted, predictions),
    }


def training_batch(rng, device, n, size, passes):
    if passes:
        while True:
            yield from torch.randperm(n, generator=rng, device=device).split(size)
    else:
        while True:
            yield torch.randint(n, (size,), generator=rng, device=device)


def evaluate_checkpoint(args, model, datasets, stats, artifacts, label):
    partitions = {}
    measured = {"id", "composition", "relation", "rewire", "chain4", "chain5", "chain6", "chain8"}
    for split, original in datasets.items():
        if split == "validation":
            continue
        data = DeviceScenes(original, next(model.parameters()).device, stats)
        trace = args.diagnostics and args.phase == "multi" and split == "rewire"
        predictions, latents = predict(model, data, stats, args.batch, trace=trace)
        partitions[split] = measures(predictions, original.future, original.mask,
                                    actual_affected(original) if split.startswith("redirect") or split == "rewire" else None)
        if split == "stiction":
            def synergy(values):
                return values[:, 3] - values[:, 2] - values[:, 1] + values[:, 0]

            real = synergy(original.future)[..., np.array(HORIZONS) - 1, 1]
            estimated = synergy(predictions)[..., np.array(HORIZONS) - 1, 1]
            partitions[split]["nonadditive_velocity_error_mps"] = np.sqrt(((estimated - real) ** 2).mean((0, 1))).tolist()
            partitions[split]["true_nonadditive_velocity_rms"] = np.sqrt((real ** 2).mean((0, 1))).tolist()
        if split in {"composition", "four_interactions"}:
            partitions[split]["combinations"] = per_combination(original, predictions)
        if args.fraction == 100 and split in measured:
            partitions[split]["inference_ms_per_trajectory"] = performance(model, data, args.batch)
        if trace and latents is not None:
            partitions[split]["mechanistic"] = diagnostics(model, data, original, stats, predictions,
                                                          latents, args.batch)
            if args.seed == 17:
                artifacts.arrays(f"{label}-relational.npz", predicted=predictions, truth=original.future,
                                 mask=original.mask, latent=latents, edge=original.edge,
                                 values=original.values, initial=original.current)
    return partitions


def train_run(args, train, datasets, artifacts, label):
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    torch.manual_seed(args.seed)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    sample = np.random.default_rng(args.seed).permutation(len(train.images))
    n = max(2, math.ceil(len(sample) * args.fraction / 100))
    chosen = sample[:n]
    train = type(train)(**{key: value[chosen] for key, value in vars(train).items()})
    stats = normalizers(train, device)
    data = DeviceScenes(train, device, stats)
    validation = DeviceScenes(datasets["validation"], device, stats)
    validation_set = datasets["validation"]
    model = Dynamics(args.model, latent=args.latent, message=args.message, width=args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=gpu)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    batches = training_batch(rng, device, n, args.batch, args.passes)
    weight = 0.0 if args.no_cf or args.model == "A" else 1.0
    best_loss = float("inf")
    steps = args.steps if not args.passes else args.passes * math.ceil(n / args.batch)
    report_every = min(args.validate_every, max(1, steps // 5))
    path = args.out / "weights" / f"{label}.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    curve = []
    started = monotonic()
    exposures = torch.zeros(len(KINDS) + 1, device=device, dtype=torch.long)
    unique_n = torch.as_tensor(train.edge[..., 0], device=device)
    cum_loss = torch.zeros(4, device=device)
    count = 0
    parameter_count = sum(p.numel() for p in model.parameters())
    gradients = {}
    for step in range(1, steps + 1):
        model.train()
        subset = next(batches)
        inputs, actions, circuit, current, future = data.take(subset)
        kinds = unique_n[subset].flatten().long()
        exposures.scatter_add_(0, kinds, torch.ones_like(kinds))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if gpu else nullcontext():
            visual = model.vision(inputs)
            predicted, auxiliary, _ = model(inputs, actions, circuit, cached=visual)
            loss, pieces = prediction_loss(predicted, auxiliary, current, future, circuit.mask, weight)
            if args.invariance:
                indices = torch.arange(circuit.edges.shape[2] - 1, -1, -1, device=device)
                alt = Wiring(circuit.masses, circuit.edges[:, :, indices], circuit.values[:, :, indices],
                             circuit.coupling[:, :, indices][:, :, :, indices], circuit.mask)
                equiv, _, _ = model(inputs, actions, alt, cached=visual)
                difference = (predicted.float() - equiv.float()) * circuit.mask[:, None, :, None, None]
                inv = difference.square().mean()
                loss = loss + .2 * inv
        loss.backward()
        if step == 1:
            for prefix in ("vision", "registry", "attention", "shared_edge", "transition", "interact"):
                norms = [p.grad.norm() for key, p in model.named_parameters()
                         if key.startswith(prefix + ".") and p.grad is not None]
                if norms:
                    gradients[prefix] = float(torch.linalg.vector_norm(torch.stack(norms)))
            if not all(np.isfinite(x) and x > 0 for x in gradients.values()):
                raise RuntimeError(f"Nonfinite or inactive first-step gradients: {gradients}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        cum_loss += torch.cat((loss.detach().reshape(1), pieces.detach()))
        count += 1
        if step == 1 or step % report_every == 0 or step == steps:
            model.eval()
            val_pred, _ = predict(model, validation, stats, args.batch)
            err = (val_pred - validation_set.future) / stats[1].cpu().numpy()
            score = float((err[np.broadcast_to(validation_set.mask[:, None, :], err.shape[:3])]**2).mean())
            snapshot = measures(val_pred, validation_set.future, validation_set.mask)
            point = {
                "step": step, "train_loss": (cum_loss / count).tolist(), "validation_loss": score,
                "velocity_rmse_mps": snapshot["velocity_rmse_mps"],
                "cf_velocity_rmse_mps": snapshot["cf_velocity_rmse_mps"],
                "elapsed_seconds": monotonic() - started,
            }
            curve.append(point)
            count = 0
            cum_loss.zero_()
            if score < best_loss:
                best_loss = score
                torch.save({"state": model.state_dict(), "stats": [x.tolist() for x in stats],
                            "variant": args.model, "step": step, "seed": args.seed,
                            "width": args.width, "latent": args.latent, "message": args.message}, path)
            print(label, point, flush=True)
    restored = torch.load(path, weights_only=True, map_location=device)
    model.load_state_dict(restored["state"])
    model.eval()
    elapsed = monotonic() - started
    results = evaluate_checkpoint(args, model, datasets, stats, artifacts, label)
    module_params = None
    active_count = parameter_count
    if hasattr(model, "registry"):
        module_params = sum(p.numel() // (len(KINDS) + 1) for p in model.registry.parameters())
        presence = np.stack([(train.edge[..., 0] == i).any(2) for i in range(1, 6)], axis=-1)
        active_count = parameter_count - 6 * module_params + float(presence.sum(-1).mean()) * module_params
    return {"model": args.model, "phase": args.phase, "seed": args.seed, "fraction": args.fraction,
            "train_families": n, "train_family_ids": train.families.tolist(), "steps": steps, "passes": args.passes,
            "parameters": parameter_count, "active_parameters_mean": active_count,
            "parameters_per_interaction_module": module_params, "best_step": restored["step"],
            "first_gradient_norms": gradients, "active_edge_updates": exposures[1:].tolist(),
            "width": args.width, "latent": args.latent, "message": args.message, "cf_weight": weight,
            "invariance": args.invariance, "stats": [x.tolist() for x in stats], "curves": curve,
            "benchmark": results, "training_seconds": elapsed, "end_to_end_seconds": monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if gpu else None,
            "checkpoint": str(path), "device": torch.cuda.get_device_name() if gpu else str(device)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--phase", choices=("friction", "composition", "multi"), required=True)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--fraction", type=int, choices=FRACTIONS, default=100)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--latent", type=int, default=48)
    cli.add_argument("--message", type=int, default=16)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--steps", type=int, default=1400)
    cli.add_argument("--passes", type=int, default=0)
    cli.add_argument("--validate-every", type=int, default=200)
    cli.add_argument("--lr", type=float, default=.002)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--diagnostics", action="store_true")
    cli.add_argument("--no-cf", action="store_true")
    cli.add_argument("--invariance", action="store_true")
    args = cli.parse_args()
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    label = f"{args.model}-{args.fraction}-{args.seed}-w{args.width}-m{args.message}"
    label += f"-p{args.passes}" if args.passes else f"-s{args.steps}"
    if args.no_cf:
        label += "-nocf"
    if args.invariance:
        label += "-inv"
    artifacts = Artifacts(args.out)
    path = args.out / (label + ".json")
    if not path.exists():
        names = {"friction": FRICTION_SPLITS, "composition": SINGLE_COMPOSITION, "multi": MULTI_SPLITS}[args.phase]
        train = load(args.data / "train.npz")
        datasets = {name: load(args.data / f"{name}.npz") for name in ("validation", *names)}
        artifacts.json(path.name, train_run(args, train, datasets, artifacts, label))


if __name__ == "__main__":
    main()
