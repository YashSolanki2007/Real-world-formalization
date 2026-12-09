"""Reusable learned interaction modules and object-centric latent rollouts."""

from dataclasses import dataclass

import torch
from torch import nn

from .compiler import KINDS

MODELS = {
    "A": "images and actions",
    "B": "numeric conditioning",
    "C": "flat formal tokens",
    "D": "formal graph concatenation",
    "E": "formal graph cross-attention",
    "F": "typed modules with additive composition",
    "G": "typed modules with Deep Sets",
    "H": "typed modules with relational message passing",
    "I": "numerical interaction graph with shared messages",
    "J": "numerically routed equivalent of H",
    "K": "shared neural property and interaction operations",
}


@dataclass
class Wiring:
    masses: torch.Tensor
    edges: torch.Tensor
    values: torch.Tensor
    coupling: torch.Tensor
    mask: torch.Tensor

    def repeat(self):
        families, members, _ = self.masses.shape
        return Wiring(self.masses.flatten(0, 1), self.edges.flatten(0, 1),
                      self.values.flatten(0, 1), self.coupling.flatten(0, 1),
                      self.mask[:, None].expand(families, members, -1).flatten(0, 1))


def gather(objects, index):
    return objects.gather(1, index.unsqueeze(-1).expand(*index.shape, objects.shape[-1]))


def aggregate(messages, receiver, slots):
    shape = (len(receiver), slots, messages.shape[-1])
    expanded = receiver.unsqueeze(-1).expand_as(messages)
    return messages.new_zeros(shape).scatter_add(1, expanded, messages)


def mlp(in_dim, width, out_dim):
    return nn.Sequential(nn.Linear(in_dim, width), nn.SiLU(), nn.Linear(width, out_dim))


class Vision(nn.Module):
    def __init__(self, width, latent):
        super().__init__()
        dimensions = (4, max(8, width // 5 // 8 * 8), max(16, width // 3 // 8 * 8),
                      max(24, width // 2 // 8 * 8), width)
        blocks = []
        for before, after in zip(dimensions, dimensions[1:]):
            blocks += [nn.Conv2d(before, after, 3, stride=2, padding=1),
                       nn.GroupNorm(8, after), nn.SiLU()]
        self.encoder = nn.Sequential(*blocks)
        self.position = nn.Parameter(torch.zeros(16, width))
        self.project = nn.Sequential(nn.Linear(16 * width, width), nn.LayerNorm(width),
                                     nn.SiLU(), nn.Linear(width, latent))
        self.ground = mlp(latent, width // 2, 2)

    def forward(self, images):
        spatial = self.encoder(images.flatten(0, 1)).flatten(2).transpose(1, 2) + self.position
        features = self.project(spatial.flatten(1)).reshape(*images.shape[:2], -1)
        return features, self.ground(features)


class ModuleRegistry(nn.Module):
    """Parameter bank for one distinct learned MLP per interaction type."""

    def __init__(self, input_dim, hidden, output):
        super().__init__()
        count = len(KINDS) + 1
        self.in_weight = nn.Parameter(torch.empty(count, input_dim, hidden))
        self.in_bias = nn.Parameter(torch.zeros(count, hidden))
        self.out_weight = nn.Parameter(torch.empty(count, hidden, output))
        self.out_bias = nn.Parameter(torch.zeros(count, output))
        for tensor in (self.in_weight, self.out_weight):
            for matrix in tensor:
                nn.init.xavier_uniform_(matrix)

    def select(self, kind):
        return self.in_weight[kind], self.in_bias[kind], self.out_weight[kind], self.out_bias[kind]

    @staticmethod
    def run(features, weights):
        in_w, in_b, out_w, out_b = weights
        x = torch.bmm(features.unsqueeze(1), in_w).squeeze(1) + in_b
        return torch.bmm(nn.functional.silu(x).unsqueeze(1), out_w).squeeze(1) + out_b


class Dynamics(nn.Module):
    def __init__(self, name, latent=48, message=16, width=128):
        super().__init__()
        # H and J deliberately share the full parameterization and initialization.
        self.mode = "H" if name == "J" else name
        self.latent, self.message = latent, message
        self.vision = Vision(width, latent)
        self.action = mlp(1, 24, 16)
        self.clock = nn.Parameter(torch.zeros(20, 8))
        self.transition = nn.GRUCell(latent + message + 24, latent)
        self.readout = mlp(latent, width // 2, 2)
        self.property = mlp(1, width // 2, latent) if self.mode != "A" else None
        if self.mode == "B":
            self.numeric = mlp(3 * len(KINDS) + 1, width, message)
        if self.mode in {"C", "D", "E", "K"}:
            self.symbol = nn.Embedding(len(KINDS) + 1, message, padding_idx=0)
        if self.mode in {"C", "D", "E"}:
            self.tokens = mlp(message + 7, width, message)
        if self.mode in {"D", "E"}:
            self.graph_tokens = mlp(2 * message, width, message)
        if self.mode == "E":
            self.query = nn.Linear(latent, message)
            self.attention = nn.MultiheadAttention(message, 4, batch_first=True)
        if self.mode in {"F", "G", "H"}:
            self.registry = ModuleRegistry(2 * latent + 6, max(24, width // 2), message)
        if self.mode in {"H", "I", "K"}:
            self.relational = mlp(3 * message + 2 * latent, max(24, width // 2), message)
        if self.mode == "I":
            self.shared_edge = mlp(2 * latent + 6 + len(KINDS), width, message)
        if self.mode == "K":
            self.read_property = mlp(6, max(24, width // 2), message)
            self.read_state = mlp(latent, max(24, width // 2), message)
            self.compare = mlp(2 * message, max(24, width // 2), message)
            self.interact = mlp(3 * message, max(24, width // 2), message)
            self.modify = mlp(2 * message, max(24, width // 2), message)
        if self.mode == "G":
            self.phi = mlp(message, max(24, width // 2), message)
            self.rho = mlp(message, max(24, width // 2), message)

    def encode_wiring(self, wiring, z):
        mass, edges, values = wiring.masses, wiring.edges, wiring.values
        kind, receivers, peers = edges.unbind(dim=-1)
        enabled = kind > 0
        physical_peer = peers >= 0
        peers = peers.clamp_min(0)
        mass = mass.unsqueeze(-1) / 3
        props = torch.stack((values[..., 0] / 3, values[..., 1], values[..., 2] / 2), dim=-1)
        local = torch.cat((props, gather(mass, receivers), gather(mass, peers) * physical_peer.unsqueeze(-1),
                           physical_peer.unsqueeze(-1)), dim=-1)
        sparse = nn.functional.one_hot(kind, len(KINDS) + 1)[..., 1:].to(z.dtype)
        return kind, receivers, peers, enabled, physical_peer, mass, local, sparse

    def context(self, wiring, encoded, z):
        kind, receiver, peer, mask, linked, mass, props, sparse = encoded
        if self.mode == "A":
            return z.new_zeros((*z.shape[:-1], self.message))
        if self.mode == "B":
            values = aggregate(torch.cat((sparse * (props[..., :1] * props[..., 1:2]),
                                          sparse, sparse * linked.unsqueeze(-1)), dim=-1),
                               receiver, z.shape[1])
            return self.numeric(torch.cat((values, mass), dim=-1))
        absolute_binding = peer.unsqueeze(-1).to(z.dtype) / max(1, z.shape[1] - 1)
        tokens = self.tokens(torch.cat((self.symbol(kind), props, absolute_binding), dim=-1))
        tokens = tokens * mask.unsqueeze(-1)
        pooled = aggregate(tokens, receiver, z.shape[1])
        if self.mode == "C":
            return pooled
        rel = gather(pooled, peer) * linked.unsqueeze(-1)
        msg = self.graph_tokens(torch.cat((tokens, rel), dim=-1)) * mask.unsqueeze(-1)
        if self.mode == "D":
            return aggregate(msg, receiver, z.shape[1])
        safe_mask = mask.clone()
        safe_mask[:, 0] |= ~mask.any(dim=1)
        summary, _ = self.attention(self.query(z), msg, msg, key_padding_mask=~safe_mask, need_weights=False)
        return summary

    def messages(self, z, wiring, encoded, weights, intervention=None):
        kind, receiver, peer, mask, linked, _, props, onehot = encoded
        here = gather(z, receiver)
        there = gather(z, peer) * linked.unsqueeze(-1)
        if weights is not None:
            model_input = torch.cat((here, there, props), dim=-1)
            result = ModuleRegistry.run(model_input.flatten(0, 1), weights)
            effect = result.reshape(*kind.shape, self.message)
        elif self.mode == "I":
            effect = self.shared_edge(torch.cat((here, there, props, onehot), dim=-1))
        else:
            p = self.read_property(props)
            hi = self.read_state(here)
            lo = self.read_state(there) * linked.unsqueeze(-1)
            interpreted = self.compare(torch.cat((hi, lo), dim=-1))
            typed = self.symbol(kind)
            effect = self.interact(torch.cat((interpreted, p, typed), dim=-1))
            effect = self.modify(torch.cat((effect, hi), dim=-1))
        effect = effect * mask.unsqueeze(-1)
        if intervention is not None:
            effect = effect * intervention.unsqueeze(-1)
        if self.mode == "G":
            return self.rho(aggregate(self.phi(effect) * mask.unsqueeze(-1), receiver, z.shape[1])), effect
        first = aggregate(effect, receiver, z.shape[1])
        if self.mode in {"H", "I", "K"}:
            from_peer = gather(first, peer) * linked.unsqueeze(-1)
            explicit = torch.bmm(wiring.coupling.to(effect.dtype), effect)
            second = self.relational(torch.cat((effect, from_peer, explicit, here, there), dim=-1))
            second = second * mask.unsqueeze(-1)
            if intervention is not None:
                second = second * intervention.unsqueeze(-1)
            return first + aggregate(second, receiver, z.shape[1]), effect
        return first, effect

    def forward(self, images, actions, wiring, intervention=None, trace=False, cached=None):
        families, members, slots = wiring.masses.shape
        encoded_images, auxiliary = cached if cached is not None else self.vision(images)
        z = encoded_images.repeat_interleave(members, dim=0)
        actions = self.action(actions.repeat_interleave(members, dim=0).unsqueeze(-1))
        wiring = wiring.repeat()
        encoded = self.encode_wiring(wiring, z)
        if self.property is not None:
            physical = self.property(encoded[5])
        else:
            physical = torch.zeros_like(z)
        dynamic_edges = self.mode in {"F", "G", "H", "I", "K"}
        weights = self.registry.select(encoded[0].flatten()) if hasattr(self, "registry") else None
        static = None if dynamic_edges else self.context(wiring, encoded, z)
        states = []
        first_effects = None
        for step, frame in enumerate(actions.unbind(dim=2)):
            if dynamic_edges:
                context, effects = self.messages(z, wiring, encoded, weights, intervention)
                if trace and step == 0:
                    first_effects = effects.reshape(families, members, *effects.shape[1:])
            else:
                context = static
            timing = self.clock[step].expand(*z.shape[:2], -1)
            update = torch.cat((physical, context, frame, timing), dim=-1)
            z = self.transition(update.flatten(0, 1), z.flatten(0, 1)).reshape_as(z)
            states.append(self.readout(z).reshape(families, members, slots, 2))
        predictions = torch.stack(states, dim=-2)
        return predictions, auxiliary, first_effects
