"""Train small and Qwen force policies on identical paired observations."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from v13.block import FORCE_LIMIT
from v13.experiment import REVISION
from .task import LAWS, SPLITS, TRAIN_MU, blueprint, evaluate, training_data

POLICIES = ("observations", "numeric", "qwen_pooled", "qwen_cross")


class Policy(nn.Module):
    def __init__(self, kind, model_path):
        super().__init__()
        self.kind = kind
        self.backbone = None
        self.tokenizer = None
        context_size = 0
        if kind.startswith("qwen"):
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self.tokenizer.padding_side = "right"
            self.backbone = AutoModel.from_pretrained(
                model_path, local_files_only=True, attn_implementation="sdpa"
            )
            hidden = self.backbone.config.hidden_size
            self.context_project = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 32), nn.SiLU())
            context_size = 32
        elif kind == "numeric":
            context_size = 2
        if kind == "qwen_cross":
            self.obs_embedding = nn.Linear(1, context_size)
            self.obs_type = nn.Parameter(torch.empty(5, context_size))
            nn.init.normal_(self.obs_type, std=0.1)
            self.attention = nn.MultiheadAttention(context_size, 4, batch_first=True)
            self.attention_norm = nn.LayerNorm(context_size)
        self.head = nn.Sequential(
            nn.Linear(5 + context_size, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def prepare(self, cases, device):
        if self.backbone is not None:
            texts = [blueprint(mu, law, rewritten) for mu, law, rewritten in cases]
            return dict(self.tokenizer(texts, padding=True, return_tensors="pt").to(device))
        return torch.tensor(
            [[mu, {"coulomb": 0.0, "linear": 1.0, "mixed": 0.5}[law]]
             for mu, law, _ in cases], device=device,
        )

    def encode(self, context):
        if self.backbone is None:
            return context, None
        hidden = self.backbone(**context, use_cache=False).last_hidden_state
        valid = context["attention_mask"].bool()
        if self.kind == "qwen_pooled":
            indices = torch.arange(len(valid), device=hidden.device), valid.sum(dim=-1) - 1
            return self.context_project(hidden[indices]), None
        return self.context_project(hidden), ~valid

    def action(self, observations, encoded, indices):
        features, padding = encoded
        if self.kind == "qwen_cross":
            queries = self.obs_embedding(observations.unsqueeze(-1)) + self.obs_type
            words = features[indices]
            selected, _ = self.attention(
                queries, words, words, key_padding_mask=padding[indices], need_weights=False
            )
            context = self.attention_norm(queries + selected).mean(dim=1)
            observations = torch.cat((observations, context), dim=-1)
        elif self.kind != "observations":
            observations = torch.cat((observations, features[indices]), dim=-1)
        return self.head(observations).squeeze(-1)

    def forward(self, observations, context, indices):
        return self.action(observations, self.encode(context), indices)


def grad_norms(policy):
    groups = {"head": policy.head[0].weight}
    if policy.backbone is not None:
        groups.update(
            qwen_input=policy.backbone.embed_tokens.weight,
            qwen_last_block=policy.backbone.layers[-1].self_attn.q_proj.weight,
            context_projection=policy.context_project[1].weight,
        )
    if policy.kind == "qwen_cross":
        groups["cross_attention"] = policy.attention.in_proj_weight
    return {name: float(value.grad.norm()) for name, value in groups.items()}


def run(args, kind, seed):
    torch.manual_seed(seed)
    dev = torch.device(args.device)
    model = Policy(kind, args.qwen_path).to(dev)
    gpu = dev.type == "cuda"
    uses_qwen = model.backbone is not None
    model.train()
    if uses_qwen:
        backbone = list(model.backbone.parameters())
        other = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
        optimizer = torch.optim.AdamW([
            {"params": backbone, "lr": 0.00002},
            {"params": other, "lr": 0.002},
        ], fused=gpu)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, fused=gpu)

    x, y = [torch.as_tensor(t, device=dev) for t in training_data(seed, args.rows_per_coefficient)]
    y = y / FORCE_LIMIT
    generator = torch.Generator(device=dev).manual_seed(seed)
    prompt_generator = torch.Generator().manual_seed(seed)
    training_prompts = [(mu, law, False) for mu in TRAIN_MU for law in LAWS]
    n_steps = args.steps if uses_qwen else args.small_steps
    started = monotonic()
    first_gradients = {}
    train_log = []
    for step in range(1, n_steps + 1):
        # Reuse each blueprint encoding across independently sampled, paired observations.
        selected = torch.randperm(len(TRAIN_MU), generator=prompt_generator)[:args.coefficients].tolist()
        prompts = [training_prompts[2 * j + i] for j in selected for i in range(2)]
        tokens = model.prepare(prompts, dev)
        rows = torch.randint(x.shape[1], (len(selected), args.pairs), device=dev, generator=generator)
        groups = torch.as_tensor(selected, device=dev)[:, None]
        observations = x[groups, rows].unsqueeze(2).expand(-1, -1, 2, -1).reshape(-1, x.shape[-1])
        labels = y[groups, rows].flatten()
        table_indices = torch.arange(len(prompts), device=dev).view(-1, 1, 2)
        table_indices = table_indices.expand(-1, args.pairs, -1).flatten()

        optimizer.zero_grad(set_to_none=True)
        precision = torch.autocast("cuda", dtype=torch.bfloat16) if uses_qwen and gpu else nullcontext()
        with precision:
            output = model(observations, tokens, table_indices)
            loss = nn.functional.mse_loss(output.float(), labels)
        loss.backward()
        if step == 1:
            first_gradients = grad_norms(model)
            if not all(np.isfinite(g) and g > 0 for g in first_gradients.values()):
                raise RuntimeError(f"Expected finite nonzero gradients: {first_gradients}")
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == n_steps:
            point = {"step": step, "train_force_rmse_n": float(loss.detach()) ** 0.5 * FORCE_LIMIT}
            train_log.append(point)
            print(kind, seed, point, flush=True)

    model.eval()
    with torch.inference_mode():
        test_mu = sorted({p[0] for rows in SPLITS.values() for p in rows} | {0.15, 0.82})
        test_prompts = [(mu, law, False) for mu in test_mu for law in (*LAWS, "mixed")]
        test_prompts += [(mu, law, True) for mu in test_mu for law in LAWS]
        lookup = {prompt: i for i, prompt in enumerate(test_prompts)}
        context = model.encode(model.prepare(test_prompts, dev))

        def predict(inputs, mu, law, rewritten):
            indices = [lookup[(coefficient, law, rewritten)] for coefficient in mu]
            x = torch.as_tensor(inputs, device=dev)
            ids = torch.as_tensor(indices, device=dev)
            return (model.action(x, context, ids) * FORCE_LIMIT).cpu().numpy()

        report = evaluate(predict)
    metadata = {
        "policy": kind,
        "seed": seed,
        "device": torch.cuda.get_device_name() if gpu else str(dev),
        "steps": n_steps,
        "rows_per_coefficient": args.rows_per_coefficient,
        "batch_actions": args.pairs * args.coefficients * len(LAWS),
        "qwen_revision": REVISION if uses_qwen else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "first_gradient_norms": first_gradients,
        "training_log": train_log,
        "fit_and_eval_seconds": monotonic() - started,
    }
    if args.weights:
        args.weights.mkdir(parents=True, exist_ok=True)
        path = args.weights / f"{kind}-{seed}.pt"
        draft = path.with_suffix(".tmp")
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        torch.save(state, draft)
        draft.replace(path)
        metadata["checkpoint"] = str(path)
    return {"fit": metadata, "evaluation": report}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--policy", nargs="+", choices=POLICIES, default=list(POLICIES))
    cli.add_argument("--seeds", nargs="+", type=int, default=[17, 29])
    cli.add_argument("--rows-per-coefficient", type=int, default=3072)
    cli.add_argument("--coefficients", type=int, default=3)
    cli.add_argument("--pairs", type=int, default=48)
    cli.add_argument("--steps", type=int, default=850)
    cli.add_argument("--small-steps", type=int, default=1200)
    cli.add_argument("--qwen-path", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    if any(kind.startswith("qwen") for kind in args.policy) and not args.qwen_path:
        cli.error("--qwen-path is required for Qwen policies")
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    artifacts = Artifacts(args.out)
    for seed in args.seeds:
        for kind in args.policy:
            file = f"{kind}-{seed}.json"
            if (args.out / file).exists():
                continue
            result = run(args, kind, seed)
            artifacts.json(file, result)
            print(json.dumps(result["fit"]), flush=True)


if __name__ == "__main__":
    main()
