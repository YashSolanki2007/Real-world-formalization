"""Patch-token transformer with separate policy and action-conditioned dynamics heads."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import CONTEXT, VOCAB_SIZE
from .environment import MAX_COUNT, MAX_GRID

CELLS = MAX_GRID**2
PATCH = 2
PATCHES = (MAX_GRID // PATCH)**2
ACTIONS = 7
COUNT_OPTIONS = MAX_COUNT + 1
FORWARD_FIELDS = ("grid", "prev_grid", "scalar", "prev_scalar", "initial", "terrain", "previous")


class WorldModel(nn.Module):
    def __init__(self, width=160, layers=4, heads=5, context=CONTEXT):
        super().__init__()
        self.context = context
        self.terrain = nn.Embedding(4, 12)
        self.objects = nn.Embedding(4, 12)
        self.position = nn.Embedding(CELLS, 24)
        self.carry = nn.Embedding(4, 16)
        self.count = nn.Embedding(3 * COUNT_OPTIONS, 16)
        self.previous_action = nn.Embedding(ACTIONS + 1, 16)
        self.patch = nn.Linear(PATCH**2 * (36 + 2), width)
        self.summary = nn.Linear(3 * 24 + 2 * (16 + 3 * 16) + 16, width)
        self.words = nn.Embedding(VOCAB_SIZE, width, padding_idx=0)
        self.positions = nn.Parameter(torch.empty(1, 1 + context + PATCHES, width))
        nn.init.normal_(self.positions, std=0.02)
        block = nn.TransformerEncoderLayer(width, heads, 3 * width, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, nn.LayerNorm(width), enable_nested_tensor=False)
        for layer in self.encoder.layers:
            for parameter in layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.policy = nn.Linear(width, ACTIONS)
        self.action = nn.Embedding(ACTIONS, width)
        self.dynamics = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.dynamics_grid = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.next_cell = nn.Linear(width, PATCH**2 * 5)
        self.next_carry = nn.Linear(width, 4)
        self.next_counts = nn.Linear(width, 3 * COUNT_OPTIONS)
        self.register_buffer("cells", torch.arange(CELLS), persistent=False)
        self.register_buffer("count_offsets", torch.arange(3) * COUNT_OPTIONS, persistent=False)
        n = MAX_GRID
        self.register_buffer("patch_order", torch.arange(CELLS).view(n//2, 2, n//2, 2)
                             .permute(0, 2, 1, 3).reshape(CELLS), persistent=False)
        self.register_buffer("cell_order", self.patch_order.argsort(), persistent=False)

    def encode(self, batch, strategy):
        grid, old, state, prev, initial, terrain, action = (batch[field].long() for field in FORWARD_FIELDS)
        pos, carry, counts = state[:, 0], state[:, 1], state[:, 2:]
        old_pos, old_carry, old_counts = prev[:, 0], prev[:, 1], prev[:, 2:]
        patch = torch.cat((self.terrain(terrain), self.objects(grid), self.objects(old),
                           (self.cells == pos[:, None]).unsqueeze(-1),
                           (self.cells == old_pos[:, None]).unsqueeze(-1)), dim=-1)
        patch = self.patch(patch[:, self.patch_order].reshape(len(grid), PATCHES, -1))
        global_ = torch.cat((self.position(pos), self.position(old_pos), self.position(initial),
                             self.carry(carry), self.carry(old_carry),
                             self.count(counts + self.count_offsets).flatten(1),
                             self.count(old_counts + self.count_offsets).flatten(1),
                             self.previous_action(action)), dim=-1)
        # Trim only according to the fixed representation budget before entering the model.
        k = strategy.shape[1]
        encoded = torch.cat((self.summary(global_)[:, None], self.words(strategy.long()), patch), dim=1)
        encoded = encoded + torch.cat((self.positions[:, :1+k], self.positions[:, 1+self.context:]), dim=1)
        mask = F.pad(strategy == 0, (1, PATCHES), value=False)
        transformed = self.encoder(encoded, src_key_padding_mask=mask)
        pooled = transformed[:, 0]
        return self.policy(pooled), (pooled, transformed[:, 1+k:])

    def future(self, features, action):
        pooled, spatial = features
        x = self.action(action)
        conditioned = self.dynamics(pooled + x)
        cells = self.dynamics_grid(spatial + conditioned[:, None, :])
        cell_logits = self.next_cell(cells).reshape(len(x), CELLS, 5)[:, self.cell_order]
        return (cell_logits[:, :, :4], cell_logits[:, :, 4], self.next_carry(conditioned),
                self.next_counts(conditioned).reshape(len(x), 3, COUNT_OPTIONS))

    def forward(self, batch, strategy, action=None):
        policy, features = self.encode(batch, strategy)
        if action is None:
            action = policy.argmax(-1)
        return policy, self.future(features, action)


def decode(future):
    objects, agent, carry, counts = future
    return objects.argmax(-1), torch.cat((agent.argmax(-1, keepdim=True), carry.argmax(-1, keepdim=True),
                                           counts.argmax(-1)), dim=1)


def state_cost(future, batch):
    objects, agent, carry, counts = (logits.float() for logits in future)
    next_grid, next_scalar = batch["next_grid"].long(), batch["next_scalar"].long()
    current_grid, current_scalar = batch["grid"], batch["scalar"]
    grid_error = F.cross_entropy(objects.transpose(1, 2), next_grid, reduction="none")
    grid_weight = 1 + 10 * (current_grid != next_grid) + 2 * (next_grid > 0)
    nll_agent = F.cross_entropy(agent, next_scalar[:, 0], reduction="none")
    nll_carry = F.cross_entropy(carry, next_scalar[:, 1], reduction="none")
    nll_counts = F.cross_entropy(counts.transpose(1, 2), next_scalar[:, 2:], reduction="none")
    carry_weight = 1 + 5 * (current_scalar[:, 1] != next_scalar[:, 1])
    count_weight = 1 + 9 * (current_scalar[:, 2:] != next_scalar[:, 2:])
    loss = ((grid_error * grid_weight).sum() / grid_weight.sum() + nll_agent.mean()
            + (nll_carry * carry_weight).sum() / carry_weight.sum()
            + (nll_counts * count_weight).sum() / count_weight.sum()) / 4
    joint_nll = (grid_error.sum(-1) + nll_agent + nll_carry + nll_counts.sum(-1)).mean()
    return loss, joint_nll


def aggregate(probs, groups):
    return torch.zeros_like(probs).scatter_add(1, groups.long(), probs)


def entropy(probs):
    return -(probs * probs.clamp_min(1.0e-12).log()).sum(-1)


def kl(p, q):
    return (p * (p.clamp_min(1.0e-12).log() - q.clamp_min(1.0e-12).log())).sum(-1)


def losses(policy, future, batch, beta=0.0, regularizer="reverse"):
    action_loss = F.cross_entropy(policy.float(), batch["action"].long())
    state_loss, nll = state_cost(future, batch)
    p = policy.float().softmax(-1)
    q = batch["reference"].float()
    q = q / q.sum(-1, keepdim=True)
    pa, qa = aggregate(p, batch["groups"]), aggregate(q, batch["groups"])
    reverse, forward, abstract = kl(p, q).mean(), kl(q, p).mean(), kl(pa, qa).mean()
    chosen = {"reverse": reverse, "forward": forward, "abstract": abstract}[regularizer]
    total = action_loss + state_loss + beta * chosen
    return total, {"total": total, "action": action_loss, "state": state_loss, "joint_state_nll": nll,
                   "reverse_kl": reverse, "forward_kl": forward, "abstract_kl": abstract,
                   "action_entropy": entropy(p).mean(), "abstract_entropy": entropy(pa).mean(),
                   "conditional_path_entropy": (entropy(p) - entropy(pa)).mean(),
                   "reference_entropy": entropy(q).mean(), "reference_abstract_entropy": entropy(qa).mean(),
                   "invalid_mass": (p * batch["invalid"]).sum(-1).mean(),
                   "action_accuracy": (policy.argmax(-1) == batch["action"]).float().mean()}
