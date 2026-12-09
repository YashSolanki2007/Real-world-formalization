"""Train and evaluate all knowledge interfaces with group-level counterfactual batches."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from .data import COMPOSITION_SPLITS, FRICTION_SPLITS, SYMBOL_INDEX, TYPE_INDEX, encode_programs, read
from .model import MODELS, WorldModel
from .physics import HORIZONS, INTERACTIONS

FRACTIONS = (1, 5, 10, 25, 50, 100)
TRAINING_SEEDS = (17, 29, 43)


class Scale:
    def __init__(self, training, device):
        def stats(values, axes):
            offset = values.mean(axis=axes, dtype=np.float64)
            scale = values.std(axis=axes, dtype=np.float64)
            return [torch.as_tensor(value, dtype=torch.float32, device=device)
                    for value in (offset, np.where(scale < 0.0001, 1.0, scale))]

        self.state_mean, self.state_std = stats(training.future, (0, 1, 2))
        _, self.force_std = stats(training.actions, (0, 1))
        self.numeric_mean, self.numeric_std = stats(training.numerical, (0, 1))
        node_ids, values, _, _ = encode_programs(training.programs)
        measured = np.zeros((len(SYMBOL_INDEX) + 1, 2), dtype=np.float32)
        measured[:, 1] = 1
        for symbol in np.unique(node_ids[..., 1]):
            mask = (node_ids[..., 1] == symbol) & (values[..., 1] == 1)
            numbers = values[..., 0][mask]
            if len(numbers):
                mean, std = numbers.mean(), numbers.std()
                measured[symbol] = mean, std if std > .0001 else 1
        self.graph_stats = torch.as_tensor(measured, device=device)

    def record(self):
        return {name: value.tolist() for name, value in self.__dict__.items()}


class DeviceData:
    def __init__(self, data, scale, device, phases=False, use_graph=True):
        self.images = torch.as_tensor(data.images, device=device)
        self.actions = torch.as_tensor(data.actions, device=device) / scale.force_std
        self.params = (torch.as_tensor(data.numerical, device=device) - scale.numeric_mean) / scale.numeric_std
        self.original_parameters = torch.as_tensor(data.numerical, device=device)
        self.current = (torch.as_tensor(data.current, device=device) - scale.state_mean) / scale.state_std
        self.future = (torch.as_tensor(data.future, device=device) - scale.state_mean) / scale.state_std
        self.families = data.family
        self.indices = None
        if use_graph:
            codes, vals, edges, indices = encode_programs(data.programs)
            self.indices = torch.as_tensor(indices, dtype=torch.long, device=device)
            self.codes = torch.as_tensor(codes, dtype=torch.long, device=device)
            self.edges = torch.as_tensor(edges, dtype=torch.long, device=device)
            raw = torch.as_tensor(vals, device=device)
            mean, std = scale.graph_stats[self.codes[..., 1]].unbind(-1)
            num, present = raw.unbind(-1)
            self.values = torch.stack(((num - mean) / std * present, present), dim=-1)
        if phases:
            self.programs = data.programs

    def take(self, rows):
        graph = None
        if self.indices is not None:
            idx = self.indices[rows].flatten()
            graph = self.codes[idx], self.values[idx], self.edges[idx]
        return (self.images[rows].float() / 255, self.actions[rows], self.params[rows], graph,
                self.current[rows], self.future[rows])


def cf_loss(residual):
    centered = residual - residual.mean(1, keepdim=True)
    return centered.square().mean() * (2 * residual.shape[1] / (residual.shape[1] - 1))


def forward_loss(model, batch):
    images, actions, parameters, graph, state, future = batch
    prediction, visual = model(images, actions, parameters, graph)
    residual = prediction.float() - future
    prediction_loss = residual.square().mean()
    delta_loss = cf_loss(residual)
    aux = nn.functional.mse_loss(visual.float(), state)
    loss = prediction_loss + 0.1 * aux
    if model.counterfactual:
        loss = loss + delta_loss
    return loss, torch.stack((prediction_loss, delta_loss, aux)).detach()


def change_graph(graph, mode, rng):
    ids, values, edges = graph
    if mode == "missing":
        return tuple(torch.zeros_like(array) for array in graph)
    if mode == "shuffle":
        order = torch.randperm(len(ids), generator=rng, device=ids.device)
        return tuple(array[order] for array in graph)
    if mode in {"no_properties", "no_mass_node", "no_friction_node"}:
        ids, values, edges = ids.clone(), values.clone(), edges.clone()
        mask = ids[..., 0] == TYPE_INDEX["property"]
        if mode != "no_properties":
            symbol = "mass" if mode == "no_mass_node" else "coefficient"
            mask &= ids[..., 1] == SYMBOL_INDEX[symbol]
        ids[mask] = 0
        values[mask] = 0
        invalid = mask.gather(1, edges[..., 0]) | mask.gather(1, edges[..., 1])
        edges[invalid] = 0
        return ids, values, edges
    if mode == "no_edges":
        return ids, values, torch.zeros_like(edges)
    if mode == "no_direction_edges":
        edges = edges.clone()
        mask = (ids[..., 0] == TYPE_INDEX["relation"]) & (ids[..., 1] == SYMBOL_INDEX["direction"])
        invalid = mask.gather(1, edges[..., 0]) | mask.gather(1, edges[..., 1])
        edges[invalid] = 0
        return ids, values, edges
    if mode == "permuted":
        order = torch.randperm(ids.shape[1], device=ids.device, generator=rng)
        inverse = torch.argsort(order)
        edges = edges.clone()
        edges[..., :2] = inverse[edges[..., :2]]
        return ids[:, order], values[:, order], edges
    return graph


@torch.inference_mode()
def collect(model, data, batch_size, scale, intervention=None, features=False):
    all_pred, before, after, attention, identifiers = [], [], [], [], []
    if intervention == "irrelevant_property":
        equivalent = np.char.add(data.programs, "\nPROPERTY(block, appearance, striped)")
        ids, values, edges, index = encode_programs(equivalent)
        device = data.images.device
        ids = torch.as_tensor(ids, dtype=torch.long, device=device)
        raw = torch.as_tensor(values, device=device)
        offset, spread = scale.graph_stats[ids[..., 1]].unbind(-1)
        values = torch.stack(((raw[..., 0] - offset) / spread * raw[..., 1], raw[..., 1]), dim=-1)
        edges = torch.as_tensor(edges, dtype=torch.long, device=device)
        index = torch.as_tensor(index, dtype=torch.long, device=device)
    generator = torch.Generator(device=data.images.device).manual_seed(314159)
    for batch in torch.arange(len(data.images), device=data.images.device).split(batch_size):
        images, actions, params, graph, _, _ = data.take(batch)
        if intervention == "irrelevant_property":
            idx = index[batch].flatten()
            graph = ids[idx], values[idx], edges[idx]
        elif graph is not None and intervention is not None:
            graph = change_graph(graph, intervention, generator)
        output = model(images, actions, params, graph, ablate=intervention == "interface", features=features)
        all_pred.append(output[0].float())
        if features:
            before.append(output[2].float().cpu().numpy())
            after.append(output[3].float().cpu().numpy())
            if output[4] is not None and not attention:
                attention.append(output[4][:8].float().cpu().numpy())
                identifiers.append(graph[0][:8].cpu().numpy())
    prediction = (torch.cat(all_pred) * scale.state_std + scale.state_mean).cpu().numpy()
    extra = None if not features else (np.concatenate(before), np.concatenate(after), attention, identifiers)
    return prediction, extra


def metrics(predicted, truth):
    horizons = np.array(HORIZONS) - 1
    i, j = np.triu_indices(truth.shape[1], 1)
    delta, target = (predicted[:, i] - predicted[:, j]), (truth[:, i] - truth[:, j])
    truth_motion = abs(target[..., horizons, 1]) > 0.05
    return {
        "position_rmse_m": np.sqrt(np.mean((predicted[..., horizons, 0] - truth[..., horizons, 0])**2, axis=(0, 1))).tolist(),
        "velocity_rmse_mps": np.sqrt(np.mean((predicted[..., horizons, 1] - truth[..., horizons, 1])**2, axis=(0, 1))).tolist(),
        "cf_position_rmse_m": np.sqrt(np.mean((delta[..., horizons, 0] - target[..., horizons, 0])**2, axis=(0, 1))).tolist(),
        "cf_velocity_rmse_mps": np.sqrt(np.mean((delta[..., horizons, 1] - target[..., horizons, 1])**2, axis=(0, 1))).tolist(),
        "cf_velocity_correct_direction": (
            np.sum((np.sign(delta[..., horizons, 1]) == np.sign(target[..., horizons, 1])) & truth_motion, axis=(0, 1))
            / np.maximum(np.sum(truth_motion, axis=(0, 1)), 1)
        ).tolist(),
        "predicted_cf_velocity_rms_mps": np.sqrt(np.mean(delta[..., horizons, 1]**2, axis=(0, 1))).tolist(),
        "observed_cf_velocity_rms_mps": np.sqrt(np.mean(target[..., horizons, 1]**2, axis=(0, 1))).tolist(),
        "families": len(truth),
    }


def linear_probe(train_features, test_features, train_y, test_y):
    mean = train_features.mean(axis=0, dtype=np.float64)
    scale = train_features.std(axis=0, dtype=np.float64).clip(1e-6)
    x, test = (train_features - mean) / scale, (test_features - mean) / scale
    y = train_y - train_y.mean(axis=0)
    weights = np.linalg.solve(x.T @ x + 5 * np.eye(x.shape[1]), x.T @ y)
    pred = test @ weights + train_y.mean(axis=0)
    return np.sqrt(np.mean((pred - test_y)**2, axis=0)).tolist()


def truth(data, scale):
    return (data.future * scale.state_std + scale.state_mean).cpu().numpy()


def fit(args, full_training, eval_sets, storage, policy, seed, fraction):
    device = torch.device(args.device)
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(full_training.images))
    count = int(np.ceil(len(order) * fraction / 100))
    members = order[:count]
    selected = type(full_training)(**{key: value[members] for key, value in vars(full_training).items()})
    scale = Scale(selected, device)
    has_graph = MODELS[policy][0] in {"flat", "graph"}
    train = DeviceData(selected, scale, device, use_graph=has_graph)
    validation = DeviceData(eval_sets["validation"], scale, device, use_graph=has_graph)
    model = WorldModel(policy).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, fused=device.type == "cuda")
    rng = torch.Generator(device=device).manual_seed(seed)
    checkpoint = args.out / "weights" / f"{policy}-{fraction}-{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    run_started = monotonic()
    train_log = []
    accumulated = torch.zeros(4, device=device)
    interval = 0
    best_score = float("inf")
    best_step = 0
    first_gradients = {}
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(count, (args.batch,), generator=rng, device=device)
        optimizer.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        with amp:
            loss, pieces = forward_loss(model, train.take(idx))
        loss.backward()
        if step == 1:
            for group in ("visual", "knowledge", "attention", "recurrence", "numeric"):
                entries = [p.grad.norm().detach() for name, p in model.named_parameters()
                           if name.startswith(group + ".") and p.grad is not None]
                if entries:
                    first_gradients[group] = float(torch.linalg.vector_norm(torch.stack(entries)))
            if not all(np.isfinite(grad) and grad > 0 for grad in first_gradients.values()):
                raise RuntimeError(f"Invalid first-step gradients {first_gradients}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        accumulated += torch.cat((loss.detach().view(1), pieces))
        interval += 1
        if step == 1 or step % args.validate_every == 0 or step == args.steps:
            model.eval()
            predicted, _ = collect(model, validation, args.batch, scale)
            target = truth(validation, scale)
            score = float(np.mean(((predicted - target) / scale.state_std.cpu().numpy())**2))
            point = dict(zip(("loss", "prediction_loss", "counterfactual_loss", "visual_loss"),
                             (accumulated / interval).tolist()))
            point.update(step=step, validation_prediction_loss=score)
            train_log.append(point)
            accumulated.zero_()
            interval = 0
            if score < best_score:
                best_step, best_score = step, score
                torch.save({"model": model.state_dict(), "scale": scale.record(), "model_id": policy,
                            "fraction": fraction, "seed": seed, "step": step}, checkpoint)
            print(policy, fraction, seed, point, flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])
    model.eval()

    test_metrics, interventions = {}, {}
    for split, data in eval_sets.items():
        if split == "validation":
            continue
        collect_details = args.diagnostics and fraction == 100 and split == "id" and policy in {"E", "F"}
        test = DeviceData(data, scale, device, phases=collect_details, use_graph=has_graph)
        predicted, features = collect(model, test, args.batch, scale, features=collect_details)
        reference = truth(test, scale)
        test_metrics[split] = metrics(predicted, reference)
        if split == "composition":
            groups = {}
            presence = data.numerical[..., 6:].astype(bool)
            for pattern in np.unique(presence.reshape(-1, len(INTERACTIONS)), axis=0):
                keep = (presence == pattern).all(axis=-1)
                name = "+".join(kind for kind, active in zip(INTERACTIONS, pattern) if active)
                error = (predicted[keep] - reference[keep])[:, np.array(HORIZONS) - 1]
                groups[name] = {
                    "trajectories": int(keep.sum()),
                    "position_rmse_m": np.sqrt((error[..., 0] ** 2).mean(axis=0)).tolist(),
                    "velocity_rmse_mps": np.sqrt((error[..., 1] ** 2).mean(axis=0)).tolist(),
                }
            test_metrics[split]["by_combination"] = groups
        if collect_details:
            key = f"{policy}-{fraction}-{seed}"
            subset = range(min(len(data.images), 96))
            storage.arrays(f"{key}-predictions.npz", predicted=predicted[subset], truth=reference[subset],
                           parameters=data.numerical[subset], families=data.family[subset],
                           attention=features[2][0], node_ids=features[3][0])
            for mode in ("missing", "shuffle", "no_properties", "no_edges", "no_direction_edges",
                         "interface", "permuted", "irrelevant_property"):
                altered, _ = collect(model, test, args.batch, scale, intervention=mode)
                interventions[mode] = metrics(altered, reference)
                interventions[mode]["change_from_clean_velocity_rms_mps"] = (
                    np.square(altered[..., np.array(HORIZONS) - 1, 1] -
                              predicted[..., np.array(HORIZONS) - 1, 1]).mean(axis=(0, 1))**0.5
                ).tolist()
            _, valid_features = collect(model, validation, args.batch, scale, features=True)
            target_index = [0, 1] if args.phase == "friction" else [0, 1, 2, 3, 4, 5]
            valid_y = eval_sets["validation"].numerical[..., target_index].reshape(len(valid_features[0]), -1)
            test_y = data.numerical[..., target_index].reshape(len(features[0]), -1)
            interventions["linear_probe"] = {
                "parameter_indices": target_index,
                "before_attention_rmse": linear_probe(valid_features[0], features[0], valid_y, test_y),
                "after_attention_rmse": linear_probe(valid_features[1], features[1], valid_y, test_y),
            }
    return {
        "phase": args.phase,
        "policy": policy,
        "seed": seed,
        "training_fraction": fraction,
        "training_families": count,
        "family_ids": selected.family.tolist(),
        "steps": args.steps,
        "batch_families": args.batch,
        "best_step": best_step,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "normalization": scale.record(),
        "first_gradient_norms": first_gradients,
        "elapsed_seconds": monotonic() - run_started,
        "checkpoint": str(checkpoint),
        "curves": train_log,
        "metrics": test_metrics,
        "interventions": interventions,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("friction", "composition"), required=True)
    cli.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    cli.add_argument("--seeds", nargs="+", type=int, default=list(TRAINING_SEEDS))
    cli.add_argument("--fractions", nargs="+", type=int, choices=FRACTIONS, default=[100])
    cli.add_argument("--steps", type=int, default=600)
    cli.add_argument("--validate-every", type=int, default=100)
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--diagnostics", action="store_true")
    args = cli.parse_args()
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    data = read(args.data, "train")
    population = FRICTION_SPLITS if args.phase == "friction" else COMPOSITION_SPLITS
    eval_sets = {split: read(args.data, split) for split in ("validation", *population)}
    storage = Artifacts(args.out)
    for seed in args.seeds:
        for model in args.models:
            for fraction in args.fractions:
                name = f"{model}-{fraction}-{seed}.json"
                if (args.out / name).exists():
                    continue
                output = fit(args, data, eval_sets, storage, model, seed, fraction)
                storage.json(name, output)
                print(f"completed {args.phase} {model} {fraction}% seed={seed}", flush=True)


if __name__ == "__main__":
    main()
