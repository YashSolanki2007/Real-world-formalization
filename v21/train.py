"""Resumable physical-only skill imitation on CPU or CUDA."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from v5.artifacts import Artifacts
from v21.models import (COMMAND_DIM, GOAL_DIM, SkillNetwork, executor_teacher, expert_samples)
from v21.tasks import SEEDS


def fit(stage, width, seed, args, store, executor=None, tracker=None):
    device = torch.device(args.device)
    torch.manual_seed(seed + (5000 if stage == "instructor" else 0))
    generator = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(seed + 870)
    model = SkillNetwork(COMMAND_DIM if stage == "executor" else GOAL_DIM, width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0018)
    tag = f"{stage}-{width}-{seed}"
    file = args.out / f"resume/{tag}.pt"
    start, curve = 0, []
    if args.resume and file.exists():
        check = torch.load(file, map_location=device, weights_only=True)
        model.load_state_dict(check["model"])
        opt.load_state_dict(check["optimizer"])
        generator.set_state(check["random"].cpu())
        start, curve = check["step"], check["curve"]
    if executor is not None:
        executor.eval().requires_grad_(False)
    tick = perf_counter()
    amp = args.amp and device.type == "cuda"
    for step in range(start, args.steps):
        robot, geo, skill, command, structured = expert_samples(args.batch, generator, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            target = executor_teacher(robot, command, skill) if executor is None else structured
            chosen = model(robot, command if executor is None else geo, skill)
            loss = nn.functional.mse_loss(chosen, target)
            if executor is not None:
                loss = loss + .16 * nn.functional.mse_loss(executor(robot, chosen, skill),
                                                              executor(robot, structured, skill))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        opt.step()
        completed = step + 1
        if completed % max(1, args.steps // 10) == 0 or completed == args.steps:
            row = {"step": completed, "loss": float(loss.detach().cpu())}
            curve.append(row)
            if tracker is not None:
                tracker.log({f"{tag}/loss": row["loss"], f"{tag}/step": completed})
            store.tensor(f"resume/{tag}.pt", {"model": model.state_dict(), "optimizer": opt.state_dict(),
                         "step": completed, "random": generator.get_state(), "curve": curve})
        if completed in (max(1, args.steps // 10), max(1, args.steps // 2), args.steps):
            store.tensor(f"progress/{tag}-{completed}.pt", model.state_dict())
    test_rng = torch.Generator(device=generator.device).manual_seed(92107)
    with torch.inference_mode():
        robot, geo, skill, command, structured = expert_samples(8192, test_rng, device)
        target = executor_teacher(robot, command, skill) if executor is None else structured
        error = (model(robot, command if executor is None else geo, skill)-target).abs().mean(dim=1)
        errors = [float(error[skill == i].mean().cpu()) for i in range(5)]
    store.tensor(f"checkpoints/{tag}.pt", model.state_dict())
    receipt = {"stage": stage, "seed": seed, "width": width, "updates": args.steps, "samples": args.steps * args.batch,
               "wall_seconds": perf_counter() - tick, "model_parameters": sum(p.numel() for p in model.parameters()),
               "validation_mae": errors, "curve": curve, "device": str(device), "amp": amp}
    if device.type == "cuda":
        receipt.update(gpu=torch.cuda.get_device_name(device), peak_device_memory_bytes=torch.cuda.max_memory_allocated(device))
    store.json(f"training/{tag}.json", receipt)
    print(tag, "validation MAE", [round(error, 4) for error in errors], flush=True)
    return model


def run(args):
    torch.set_num_threads(2)
    store = Artifacts(args.out)
    tracker = None
    if args.wandb:
        import wandb
        args.out.mkdir(parents=True, exist_ok=True)
        tracker = wandb.init(project="formal-blueprint-mobile", dir=str(args.out), mode=args.wandb,
                             config={"widths": args.widths, "seeds": args.seeds, "steps_per_model": args.steps,
                                     "batch": args.batch, "device": args.device})
    try:
        for width in args.widths:
            for seed in args.seeds:
                executor = fit("executor", width, seed, args, store, tracker=tracker)
                fit("instructor", width, seed, args, store, executor=executor, tracker=tracker)
    finally:
        if tracker is not None:
            tracker.finish()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--widths", type=int, nargs="+", default=(64, 128))
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    cli.add_argument("--steps", type=int, default=2200)
    cli.add_argument("--batch", type=int, default=1024)
    cli.add_argument("--amp", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--wandb", choices=("offline", "online"))
    run(cli.parse_args())


if __name__ == "__main__":
    main()
