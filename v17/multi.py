"""Object-grounded language pilot on the unchanged V16 multi-object benchmark."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from v16.scenes import MULTI_SPLITS, decode_source, load
from v16.train import measures, prediction_loss
from .data import tokens
from .model import Cross, FrameEncoder, TextEncoder, dense

LENGTH = 248


def phrase(masses, interactions):
    text = [f"Block {i} has mass {m:.4g} kg." for i, m in enumerate(masses) if m]
    for e in interactions:
        if e.peer >= 0:
            label = "A spring of stiffness" if e.kind == "spring" else "A linear damper of strength"
            line = f"{label} {e.parameter:.4g} connects blocks {e.receiver} and {e.peer}."
        elif e.kind == "spring":
            line = f"Block {e.receiver} is tethered to {e.anchor:.4g} by a spring of stiffness {e.parameter:.4g}."
        else:
            modifier = " leftward" if e.direction < 0 else " rightward"
            label = {"friction": "kinetic friction", "drag": "linear drag",
                     "external": f"a{modifier} force", "incline": f"a{modifier} incline"}[e.kind]
            line = f"Block {e.receiver} has {label} of magnitude {e.parameter:.4g}."
        text.append(line)
    return " ".join(text)


class MultiModel(nn.Module):
    def __init__(self, width, use_text):
        super().__init__()
        self.width, self.use_text = width, use_text
        self.vision = FrameEncoder(width)
        if use_text:
            self.text = TextEncoder(width, "mean", length=LENGTH)
            self.cross = Cross(width)
            self.identity = dense(8, width, width)
        self.peer = nn.MultiheadAttention(width, 4, batch_first=True)
        self.action = dense(1, 24, 16)
        self.transition = nn.GRUCell(2 * width + 16, width)
        self.out = dense(width, width, 2)

    def forward(self, image, actions, text, mask):
        f, slots = image.shape[:2]
        members = text.shape[1]
        tokens, visual, auxiliary = self.vision(image.flatten(0, 1))
        z = visual.reshape(f, slots, -1).repeat_interleave(members, 0)
        n = len(z)
        valid = mask.repeat_interleave(members, 0)
        actions = self.action(actions.unsqueeze(-1)).repeat_interleave(members, 0)
        context = torch.zeros_like(z)
        if self.use_text:
            condition = self.text(text.flatten(0, 1))
            position = torch.arange(slots, device=image.device)[:, None] / torch.tensor([1, 2, 4, 8], device=image.device)
            identifier = self.identity(torch.cat((torch.sin(position), torch.cos(position)), -1))
            query = (tokens.reshape(f, slots, 16, -1) + identifier[None, :, None])
            query = query.repeat_interleave(members, 0).flatten(1, 2)
            context = self.vision.readout(self.cross(query, condition).reshape(n * slots, 16, -1)).reshape(n, slots, -1)
        future = []
        for act in actions.unbind(2):
            received, _ = self.peer(z, z, z, key_padding_mask=~valid, need_weights=False)
            x = torch.cat((context, received, act), -1)
            z = self.transition(x.flatten(0, 1), z.flatten(0, 1)).reshape_as(z)
            future.append(self.out(z).reshape(f, members, slots, 2))
        return torch.stack(future, dim=-2), auxiliary.reshape(f, slots, 2)


class Dataset:
    def __init__(self, raw, device, stats):
        self.raw = raw
        self.images = torch.as_tensor(raw.images, device=device)
        self.actions = torch.as_tensor(raw.actions, device=device) / stats[2]
        self.current = (torch.as_tensor(raw.current, device=device) - stats[0]) / stats[1]
        self.future = (torch.as_tensor(raw.future, device=device) - stats[0]) / stats[1]
        self.mask = torch.as_tensor(raw.mask, device=device)
        descriptions = []
        for i in range(len(raw.images)):
            descriptions.append([
                tokens(phrase(raw.mass[i,j], decode_source(raw.original_edge[i,j], raw.original_values[i,j])), LENGTH)
                for j in range(raw.mass.shape[1])
            ])
        self.tokens = torch.as_tensor(np.stack(descriptions), device=device).long()

    def batch(self, rows):
        return self.images[rows].float() / 255, self.actions[rows], self.tokens[rows], self.mask[rows]


@torch.inference_mode()
def score(net, pack, stats):
    outcomes = []
    for idx in torch.arange(len(pack.images), device=pack.images.device).split(12):
        mean, _ = net(*pack.batch(idx))
        outcomes.append((mean.float() * stats[1] + stats[0]).cpu().numpy())
    return measures(np.concatenate(outcomes), pack.raw.future, pack.raw.mask)


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    raw = load(args.data / "train.npz")
    visible = np.broadcast_to(raw.mask[:, None, :], raw.future.shape[:3])
    values = raw.future[visible].reshape(-1, 2)
    stats = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in (
        values.mean(0), values.std(0).clip(.05), raw.actions[raw.mask].std(),
    ))
    bank = Dataset(raw, device, stats)
    val = Dataset(load(args.data / "validation.npz"), device, stats)
    kind = args.kind
    net = MultiModel(args.width, kind != "images").to(device)
    if kind == "text-transfer":
        state = torch.load(args.initial, map_location=device, weights_only=True)["model"]
        mapped = {key.split("text.", 1)[1]: value for key, value in state.items() if key.startswith("text.")}
        padded = net.text.pos.detach().clone()
        padded[:len(mapped["pos"])] = mapped["pos"]
        mapped["pos"] = padded
        net.text.load_state_dict(mapped)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=.0016, fused=device.type == "cuda")
    curves = []
    best_rmse = float("inf")
    out = args.out
    (out / "weights").mkdir(exist_ok=True, parents=True)
    name = f"{kind}-{args.seed}"
    started = monotonic()
    for step in range(1, args.steps + 1):
        net.train()
        rows = torch.randint(len(raw.images), (12,), device=device, generator=rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            estimate, aux = net(*bank.batch(rows))
            loss, stats_loss = prediction_loss(estimate, aux, bank.current[rows], bank.future[rows], bank.mask[rows],
                                               float(kind != "images"))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step == 1 or step % 200 == 0 or step == args.steps:
            net.eval()
            metrics = score(net, val, stats)
            point = {"step": step, "loss": float(loss.detach()), "validation": metrics["velocity_rmse_mps"]}
            curves.append(point)
            print(kind, args.seed, point, flush=True)
            val_rmse = sum(metrics["velocity_rmse_mps"])
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                torch.save({"model":net.state_dict(), "stats":[x.tolist() for x in stats], "best_step":step,
                            "width":args.width, "kind":kind}, out / "weights" / f"{name}.pt")
    net.load_state_dict(torch.load(out / "weights" / f"{name}.pt", weights_only=True, map_location=device)["model"])
    net.eval()
    elapsed = monotonic() - started
    scores = {}
    for split in MULTI_SPLITS:
        pack = Dataset(load(args.data / f"{split}.npz"), device, stats)
        scores[split] = score(net, pack, stats)
    Artifacts(out).json(f"{name}.json", {
        "kind":kind, "seed":args.seed, "training_families":len(raw.images), "steps":args.steps,
        "seconds":elapsed, "parameters":sum(p.numel() for p in net.parameters()), "curves":curves,
        "results":scores, "device":torch.cuda.get_device_name() if device.type=="cuda" else str(device),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--initial", type=Path)
    cli.add_argument("--kind", choices=("images", "text-scratch", "text-transfer"), required=True)
    cli.add_argument("--steps", type=int, default=1100)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--width", type=int, default=96)
    cli.add_argument("--device", default="cuda")
    train(cli.parse_args())
