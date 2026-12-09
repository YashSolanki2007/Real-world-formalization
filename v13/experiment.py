"""Train direct force policies under matched friction conditioning controls."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from .block import FORCE_LIMIT, GRAVITY, MASS, REFERENCE_MU, TEST_MU, TRAIN_MU
from .block import evaluate, training_data

POLICIES = ("observations", "numeric", "executed", "qwen_coefficient", "qwen_law")
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
LAW = (
    " Applied force is signed. While sliding, F_friction = -mu * m * g * "
    "sign(v). Net force = applied force + friction force. "
    "Net force equals mass times acceleration."
)


def blueprint(policy, coefficient):
    value = "unknown" if coefficient is None else f"{coefficient:.2f}"
    text = f"Sliding block. Kinetic friction coefficient mu = {value}."
    return text + LAW if policy == "qwen_law" else text


class Actor(nn.Module):
    def __init__(self, policy, qwen_path=None):
        super().__init__()
        self.policy = policy
        self.backbone = None
        self.tokenizer = None
        context_width = 0
        if policy.startswith("qwen"):
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True)
            self.tokenizer.padding_side = "right"
            self.backbone = AutoModel.from_pretrained(
                qwen_path, local_files_only=True, attn_implementation="sdpa"
            )
            hidden = self.backbone.config.hidden_size
            self.project = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 32), nn.SiLU())
            context_width = 32
        elif policy == "numeric":
            context_width = 2
        self.head = nn.Sequential(
            nn.Linear(5 + context_width, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def prepare_context(self, coefficients, device):
        if self.backbone is not None:
            texts = [blueprint(self.policy, mu) for mu in coefficients]
            return dict(self.tokenizer(texts, padding=True, return_tensors="pt").to(device))
        return torch.tensor(
            [[0.0, 0.0] if mu is None else [mu, 1.0] for mu in coefficients],
            device=device,
        )

    def encode_context(self, context):
        if self.backbone is None:
            return context
        hidden = self.backbone(**context, use_cache=False).last_hidden_state
        final_token = context["attention_mask"].sum(dim=1) - 1
        return self.project(hidden[torch.arange(hidden.shape[0], device=hidden.device), final_token])

    def action(self, observations, context_table, indices):
        if self.backbone is not None or self.policy == "numeric":
            observations = torch.cat((observations, context_table[indices]), dim=-1)
        force = self.head(observations).squeeze(-1)
        if self.policy == "executed":
            value, known = context_table[indices].unbind(dim=-1)
            mu = torch.where(known.bool(), value, REFERENCE_MU)
            velocity_sign = torch.sign(10 * observations[:, 1] - 4 * observations[:, 0])
            force = force + mu * (MASS * GRAVITY / FORCE_LIMIT) * velocity_sign
        return force

    def forward(self, observations, context, indices):
        return self.action(observations, self.encode_context(context), indices)


def gradient_norms(actor):
    groups = {"force_head": actor.head[0].weight}
    if actor.backbone is not None:
        groups.update(
            projection=actor.project[1].weight,
            embeddings=actor.backbone.embed_tokens.weight,
            first_transformer_block=actor.backbone.layers[0].self_attn.q_proj.weight,
            last_transformer_block=actor.backbone.layers[-1].self_attn.q_proj.weight,
        )
    return {name: float(parameter.grad.norm()) for name, parameter in groups.items()}


def checkpoint(actor, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".pt.part")
    state = {name: tensor.cpu() for name, tensor in actor.state_dict().items()}
    torch.save(state, draft)
    draft.replace(path)
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"file": str(path), "bytes": path.stat().st_size, "sha256": checksum}


def fit(args, regime, policy, seed):
    torch.manual_seed(seed)
    device = torch.device(args.device)
    count = args.samples
    inputs, index, force = [
        torch.as_tensor(item, device=device) for item in training_data(regime, seed, count)
    ]
    force = force / FORCE_LIMIT
    actor = Actor(policy, args.qwen_path).to(device)
    context = actor.prepare_context((*TRAIN_MU[regime], None), device)
    gpu = device.type == "cuda"
    use_amp = gpu and actor.backbone is not None
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.002, fused=gpu)
    if actor.backbone is not None:
        optimizer = torch.optim.AdamW([
            {"params": actor.backbone.parameters(), "lr": 0.00002},
            {"params": list(actor.head.parameters()) + list(actor.project.parameters()), "lr": 0.002},
        ], fused=gpu)
    num_steps = args.qwen_steps if actor.backbone is not None else args.small_steps
    stats = []
    first_gradients = None
    started = monotonic()
    for step in range(num_steps):
        samples = torch.randint(count, (args.batch,), device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext():
            predicted = actor(inputs[samples], context, index[samples])
            loss = nn.functional.mse_loss(predicted.float(), force[samples])
        loss.backward()
        if step == 0:
            first_gradients = gradient_norms(actor)
            if not all(np.isfinite(value) and value > 0 for value in first_gradients.values()):
                raise RuntimeError(f"Expected nonzero finite gradients: {first_gradients}")
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step == num_steps - 1:
            stats.append({"step": step + 1, "force_rmse_n": FORCE_LIMIT * float(loss.detach()) ** 0.5})
            print(f"{regime} {policy} seed={seed} {stats[-1]}", flush=True)

    actor.eval()
    with torch.no_grad():
        values = (*TEST_MU, None)
        table = actor.encode_context(actor.prepare_context(values, device))

        def predict(inputs, coefficient):
            context_ids = torch.full((len(inputs),), values.index(coefficient), device=device)
            inputs = torch.as_tensor(inputs, device=device)
            return (actor.action(inputs, table, context_ids) * FORCE_LIMIT).cpu().numpy()

        modes = ("current",) if policy == "observations" else ("current", "stale", "missing")
        rollouts = evaluate(predict, modes)
    metadata = {
        "regime": regime,
        "train_mu": TRAIN_MU[regime],
        "policy": policy,
        "seed": seed,
        "train_steps": num_steps,
        "train_rows": count,
        "batch": args.batch,
        "backbone_revision": REVISION if actor.backbone is not None else None,
        "device": torch.cuda.get_device_name() if gpu else args.device,
        "trainable_parameters": sum(p.numel() for p in actor.parameters() if p.requires_grad),
        "first_gradient_norms": first_gradients,
        "training_log": stats,
        "fit_and_evaluation_seconds": monotonic() - started,
    }
    if args.weights:
        metadata["checkpoint"] = checkpoint(
            actor, args.weights / f"{regime}_{policy}_{seed}.pt"
        )
    return metadata, rollouts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--regime", choices=TRAIN_MU, nargs="+", default=list(TRAIN_MU))
    cli.add_argument("--policy", choices=POLICIES, nargs="+", default=list(POLICIES))
    cli.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    cli.add_argument("--qwen-seeds", type=int, nargs="+", default=[17])
    cli.add_argument("--samples", type=int, default=16384)
    cli.add_argument("--batch", type=int, default=256)
    cli.add_argument("--small-steps", type=int, default=900)
    cli.add_argument("--qwen-steps", type=int, default=600)
    cli.add_argument("--qwen-path", type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--weights", type=Path)
    args = cli.parse_args()
    if any(name.startswith("qwen") for name in args.policy) and args.qwen_path is None:
        cli.error("--qwen-path is required for Qwen policies")
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    artifacts = Artifacts(args.out)
    for regime in args.regime:
        for policy in args.policy:
            seeds = args.qwen_seeds if policy.startswith("qwen") else args.seeds
            for seed in seeds:
                name = f"{regime}/{policy}-{seed}"
                if (args.out / f"{name}.json").exists():
                    continue
                metadata, rollouts = fit(args, regime, policy, seed)
                artifacts.json(f"{name}.json", {"fit": metadata, "rollouts": rollouts})
                print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
