"""Re-run V15 with longer schedules and additional counterfactual controls."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from v5.artifacts import Artifacts
from v15.data import COMPOSITION_SPLITS, FRICTION_SPLITS, read
from v15.model import WorldModel
from v15.train import DeviceData, Scale, collect, forward_loss, metrics, truth

SOURCES = {"B": "B", "G": "G", "D": "D", "E": "E", "F": "F", "X": "D", "Y": "C"}


def gradients(model):
    result = {}
    for group in ("visual", "knowledge", "attention"):
        pieces = [p.grad.norm().detach() for name, p in model.named_parameters()
                  if name.startswith(group + ".") and p.grad is not None]
        if pieces:
            result[group] = float(torch.linalg.vector_norm(torch.stack(pieces)))
    return result


def run(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    model = WorldModel(SOURCES[args.policy]).to(device)
    if args.policy in {"X", "Y"}:
        model.counterfactual = True
    graph = model.source in {"flat", "graph"}
    dataset = read(args.data, "train")
    ordered = np.random.default_rng(args.seed).permutation(len(dataset.images))
    dataset = type(dataset)(**{key: value[ordered] for key, value in vars(dataset).items()})
    scale = Scale(dataset, device)
    train = DeviceData(dataset, scale, device, use_graph=graph)
    validation = DeviceData(read(args.data, "validation"), scale, device, use_graph=graph)
    splits = FRICTION_SPLITS if args.phase == "friction" else COMPOSITION_SPLITS
    tests = {split: DeviceData(read(args.data, split), scale, device, use_graph=graph) for split in splits}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, fused=gpu)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    milestones = sorted({m for m in (600, 2000, 5000, 10000, args.steps) if m <= args.steps})
    run_log, outcomes = [], {}
    best_value = float("inf")
    selected, best_step = None, 0
    started = monotonic()
    validation_truth = truth(validation, scale)

    def attention_ratio():
        if not hasattr(model, "attention"):
            return None
        values = []

        def hook(_module, inputs, output):
            values.append(float(output[0].norm() / inputs[0].norm().clamp_min(1e-9)))

        handle = model.attention.register_forward_hook(hook)
        try:
            collect(model, validation, 16, scale)
        finally:
            handle.remove()
        return float(np.mean(values))

    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(len(train.images), (16,), generator=rng, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if gpu else nullcontext():
            loss, pieces = forward_loss(model, train.take(idx))
        loss.backward()
        inspect = step == 1 or step in milestones or step % 250 == 0
        norms = gradients(model) if inspect else None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        validate = step == 1 or step % 100 == 0 or step in milestones
        if validate or inspect:
            model.eval()
            val, _ = collect(model, validation, 16, scale)
            error = float(np.mean(((val - validation_truth) / scale.state_std.cpu().numpy())**2))
            val_metrics = metrics(val, validation_truth)
            if validate and error < best_value:
                best_step, best_value = step, error
                selected = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
            point = {
                "step": step, "training_loss": float(loss.detach()), "prediction_loss": float(pieces[0]),
                "validation_loss": error,
                "validation_cf_velocity_rmse": val_metrics["cf_velocity_rmse_mps"],
                "validation_cf_prediction_rms": val_metrics["predicted_cf_velocity_rms_mps"],
                "validation_cf_truth_rms": val_metrics["observed_cf_velocity_rms_mps"],
                "attention_residual_ratio": attention_ratio() if inspect else None,
                "gradient_norms": norms,
                "elapsed_seconds": monotonic() - started,
            }
            run_log.append(point)
            if inspect:
                print(args.policy, args.seed, point, flush=True)
        if step in milestones:
            live = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
            model.load_state_dict(selected)
            outcomes[str(step)] = {
                "best_step": best_step, "validation_loss": best_value,
                "elapsed_seconds": monotonic() - started,
                "test": {split: metrics(collect(model, data, 16, scale)[0], truth(data, scale))
                         for split, data in tests.items()},
            }
            target = args.out / "weights" / f"{args.policy}-{args.seed}-{step}.pt"
            target.parent.mkdir(exist_ok=True, parents=True)
            torch.save({"model": selected, "scale": scale.record(), "model_id": SOURCES[args.policy],
                        "step": best_step, "seed": args.seed, "policy": args.policy}, target)
            model.load_state_dict(live)
    return {"policy": args.policy, "seed": args.seed, "phase": args.phase, "steps": args.steps,
            "curves": run_log, "milestones": outcomes, "device": torch.cuda.get_device_name() if gpu else str(device),
            "parameters": sum(p.numel() for p in model.parameters()),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if gpu else None,
            "elapsed_seconds": monotonic() - started}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--policy", choices=SOURCES, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--phase", choices=("friction", "composition"), default="friction")
    cli.add_argument("--steps", type=int, default=5000)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    name = f"{args.policy}-{args.seed}.json"
    if not (args.out / name).exists():
        Artifacts(args.out).json(name, run(args))


if __name__ == "__main__":
    main()
