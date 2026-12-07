"""Controlled optimizer and telemetry shared by all variants."""
import errno
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .data import STRATEGY_SEMANTICS, encode
from .model import WorldModel, losses

PROJECT = "formal-strategy-world-models"


def on_quota_retry(operation):
    for attempt in range(25):
        try:
            return operation()
        except OSError as error:
            if error.errno not in (errno.EDQUOT, errno.ENOSPC) or attempt == 24:
                raise
            if attempt in (0, 4, 12):
                print(f"GPFS quota blocked a write; retaining data in memory for retry {attempt + 1}", flush=True)
            time.sleep(min(8, 1 + attempt))


def append_records(path, values):
    records = "".join(json.dumps(value, allow_nan=False) + "\n" for value in values).encode()
    compressed = gzip.compress(records, compresslevel=4)
    initial = path.stat().st_size if path.exists() else 0

    def commit():
        # Recover a partial append before retrying the same frame.
        if path.exists() and path.stat().st_size != initial:
            with path.open("r+b") as handle:
                handle.truncate(initial)
        with path.open("ab") as handle:
            handle.write(compressed)

    on_quota_retry(commit)


def append_record(path, value):
    append_records(path, [value])


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".new")
    def commit():
        temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
        temporary.replace(path)

    on_quota_retry(commit)


class Logger:
    def __init__(self, folder, group, name, config, wandb_mode):
        self.folder = folder
        self.name = name
        self.pending = []
        self.run = None
        self.wandb = None
        self.mode = wandb_mode
        self.backend = "local JSONL"
        if wandb_mode == "disabled":
            return
        try:
            import wandb
        except ImportError as error:
            print(f"Weights & Biases SDK unavailable ({error}); preserving local JSONL", flush=True)
            return
        try:
            self.wandb = wandb
            self.run = wandb.init(project=PROJECT, group=group, name=name, config=config,
                                  mode=wandb_mode, dir=str(folder.resolve()),
                                  settings=wandb.Settings(console="off", disable_git=True))
            self.backend = "W&B " + wandb_mode
        except Exception as error:
            print(f"Weights & Biases {wandb_mode} initialization failed ({type(error).__name__}); "
                  "preserving local JSONL", flush=True)

    def log(self, step, payload):
        row = {"run": self.name, "step": step, "slurm_job": os.environ.get("SLURM_JOB_ID"), **payload}
        self.pending.append(row)
        if self.run:
            self.run.log({key: value for key, value in row.items() if key != "run"})

    def flush(self):
        if self.pending:
            shards = sorted(self.folder.glob("metrics-*.jsonl.gz"))
            idx = int(shards[-1].name.split("-")[1].split(".")[0]) if shards else 0
            path = self.folder / f"metrics-{idx:03}.jsonl.gz"
            if path.exists() and path.stat().st_size > 90 * 1024:
                path = self.folder / f"metrics-{idx + 1:03}.jsonl.gz"
            append_records(path, self.pending)
            self.pending.clear()

    def examples(self, rows):
        if self.run and rows:
            from .export_wandb import rollout_table
            self.run.log({"representative_rollouts": rollout_table(self.wandb, rows)})

    def finish(self, result, manifest, checkpoint=None):
        if self.run:
            artifact = self.wandb.Artifact(self.name, type="evaluation")
            with artifact.new_file("evaluation.json", mode="w") as handle:
                json.dump(result, handle, allow_nan=False)
            artifact.add_file(str(manifest), name="dataset.json")
            if checkpoint:
                artifact.add_file(str(checkpoint))
            self.run.log_artifact(artifact)
            self.run.finish()


def meter_gpu(device):
    if device.type != "cuda":
        return {}
    result = {"allocated_mib": torch.cuda.memory_allocated(device)/(1024**2),
              "peak_allocated_mib": torch.cuda.max_memory_allocated(device)/(1024**2),
              "reserved_mib": torch.cuda.memory_reserved(device)/(1024**2)}
    ident = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    command = ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used", "--format=csv,noheader,nounits"]
    if ident:
        command += ["-i", ident]
    try:
        raw = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=5).strip().splitlines()
        if len(raw) == 1:
            gpu, mem, used = map(float, raw[0].split(","))
            result.update(utilization_pct=gpu, memory_utilization_pct=mem, device_memory_mib=used)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return result


def device_data(arrays, device):
    return {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}


def context(kind, device):
    return torch.as_tensor(np.stack([encode(s, kind) for s in STRATEGY_SEMANTICS.values()]), device=device)


def get_batch(data, index, device):
    return {key: value[index].to(device, non_blocking=True) for key, value in data.items() if key != "episode"}


def batch_metrics(model, batch, contexts, beta, regularizer, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        action, state = model(batch, contexts[batch["task"].long()], batch["action"].long())
    return losses(action, state, batch, beta, regularizer)


@torch.no_grad()
def validation(model, data, contexts, beta, regularizer, device, batch_size):
    rng = torch.Generator(device=device).manual_seed(491)
    keys = {}
    for indices in torch.randint(len(data["action"]), (6, batch_size), device=device, generator=rng):
        batch = get_batch(data, indices, device)
        _, metrics = batch_metrics(model, batch, contexts, beta, regularizer, device)
        for key, value in metrics.items():
            keys.setdefault(key, []).append(float(value))
    return {key: float(np.mean(value)) for key, value in keys.items()}


def fit(configuration, training, valid, device, logger):
    seed, steps, batch_size = (configuration[field] for field in ("seed", "steps", "batch"))
    kind, beta, regularizer = (configuration[field] for field in ("variant", "beta", "regularizer"))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = WorldModel(width=configuration["width"], heads=configuration["heads"],
                       layers=configuration["layers"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=configuration["lr"], weight_decay=0.02,
                            fused=device.type == "cuda")
    encoded = context(kind, device)
    selection = torch.Generator(device=device).manual_seed(seed+3171)
    configuration["parameters"] = sum(p.numel() for p in model.parameters())
    limit = len(training["action"])
    if configuration["fraction"] < 1:
        n = int(configuration["fraction"] * configuration["trajectories"])
        limit = int(torch.searchsorted(training["episode"], n))
    configuration["training_transitions"] = limit
    warmup = min(100, max(2, steps // 12))
    report_every = max(1, min(200, steps // 4))
    clock = window_start = time.perf_counter()
    sums = {}
    iterations = 0
    for step in range(1, steps+1):
        lr = configuration["lr"] * (step/warmup if step <= warmup else
              0.15 + 0.85*0.5*(1+math.cos(math.pi*(step-warmup)/max(1, steps-warmup))))
        opt.param_groups[0]["lr"] = lr
        batch = get_batch(training, torch.randint(limit, (batch_size,), device=device, generator=selection), device)
        opt.zero_grad(set_to_none=True)
        total, report = batch_metrics(model, batch, encoded, beta, regularizer, device)
        probes = {}
        if step == 1 or step == steps:
            parameters = tuple(model.parameters())
            for loss in ("action", "state", "reverse_kl", "abstract_kl", "forward_kl"):
                derivatives = torch.autograd.grad(report[loss], parameters, retain_graph=True, allow_unused=True)
                probes[f"gradient_norm/{loss}"] = float(torch.linalg.vector_norm(torch.stack(
                    [value.detach().float().norm() for value in derivatives if value is not None])))
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if not sums:
            sums = {key: value.detach() for key, value in report.items()}
            sums["gradient_norm"] = norm.detach()
        else:
            for key, value in report.items():
                sums[key] = sums[key] + value.detach()
            sums["gradient_norm"] = sums["gradient_norm"] + norm.detach()
        iterations += 1
        if step == 1 or step % report_every == 0 or step == steps:
            train_metrics = {f"training/{key}": float(value/iterations) for key, value in sums.items()}
            duration = time.perf_counter() - window_start
            model.eval()
            val = validation(model, valid, encoded, beta, regularizer, device, batch_size)
            model.train()
            logger.log(step, {**train_metrics, **{f"validation/{key}": value for key, value in val.items()},
                              **probes, **{f"gpu/{key}": value for key, value in meter_gpu(device).items()},
                              "learning_rate": lr, "examples_per_second": iterations * batch_size / duration,
                              "elapsed_training_seconds": time.perf_counter()-clock})
            print(f"{configuration['run']} step {step}/{steps} val action {val['action_accuracy']:.3f} "
                  f"val loss {val['total']:.3f} {iterations*batch_size/duration:.0f} transitions/s", flush=True)
            sums, iterations, window_start = {}, 0, time.perf_counter()
    model.eval().requires_grad_(False)
    return model, val, time.perf_counter() - clock


def checkpoint(model, path, configuration):
    """Use compact half-precision weights; retain numeric logs if quota is exhausted."""
    temporary = path.with_suffix(".pt.new")
    try:
        torch.save({"config": configuration,
                    "weights": {key: value.detach().cpu().to(torch.float16)
                                for key, value in model.state_dict().items()}}, temporary)
        temporary.replace(path)
        return path
    except (RuntimeError, OSError) as error:
        temporary.unlink(missing_ok=True)
        print(f"Could not save {path.name}: {type(error).__name__}", flush=True)
        return None


def benchmark_batches(train, device, architecture, candidates):
    """Time synchronized optimizer steps using identical BF16 settings."""
    rates = {}
    for batch_size in candidates:
        torch.manual_seed(1741)
        seed = torch.Generator(device=device).manual_seed(553)
        model = WorldModel(**architecture).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=device.type == "cuda")
        encoded = context("D", device)
        start = None
        for step in range(21):
            if step == 5:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
            index = torch.randint(len(train["action"]), (batch_size,), device=device, generator=seed)
            opt.zero_grad(set_to_none=True)
            total, _ = batch_metrics(model, get_batch(train, index, device), encoded, 0.1, "reverse", device)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        rates[batch_size] = 16 * batch_size / (time.perf_counter() - start)
    return rates
