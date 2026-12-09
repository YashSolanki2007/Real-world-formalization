"""Small state-predicting world models with interchangeable knowledge interfaces."""

import torch
from torch import nn

from .data import EDGE_INDEX, SYMBOLS, TYPE_INDEX
from .physics import HORIZONS

MODELS = {
    "A": ("none", "concat", False),
    "B": ("numeric", "concat", False),
    "C": ("flat", "concat", False),
    "D": ("graph", "concat", False),
    "E": ("graph", "attention", False),
    "F": ("graph", "attention", True),
    "G": ("numeric", "concat", True),
    "H": ("flat", "attention", False),
}
DIM = 128
GRAPH_DIM = 48


class MessageLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.sender = nn.Linear(GRAPH_DIM, GRAPH_DIM, bias=False)
        self.relation = nn.Embedding(2 * len(EDGE_INDEX) + 1, GRAPH_DIM, padding_idx=0)
        self.update = nn.Sequential(nn.Linear(2 * GRAPH_DIM, GRAPH_DIM), nn.SiLU())
        self.norm = nn.LayerNorm(GRAPH_DIM)

    def forward(self, nodes, adjacency):
        src, dst, kind = adjacency.unbind(-1)
        transformed = self.sender(nodes)
        src = src.unsqueeze(-1).expand(-1, -1, GRAPH_DIM)
        messages = transformed.gather(1, src) * (1 + self.relation(kind).to(transformed.dtype))
        valid = kind != 0
        messages = messages * valid.unsqueeze(-1)
        total = torch.zeros_like(transformed).scatter_add_(
            1, dst.unsqueeze(-1).expand_as(messages), messages
        )
        degree = torch.zeros_like(nodes[..., 0]).scatter_add_(1, dst, valid.to(nodes.dtype))
        merged = total / degree.clamp(min=1).unsqueeze(-1)
        return self.norm(nodes + self.update(torch.cat((nodes, merged), dim=-1)))


class KnowledgeEncoder(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.types = nn.Embedding(len(TYPE_INDEX) + 1, GRAPH_DIM, padding_idx=0)
        self.symbols = nn.Embedding(len(SYMBOLS) + 1, GRAPH_DIM, padding_idx=0)
        self.values = nn.Sequential(nn.Linear(2, GRAPH_DIM), nn.SiLU(), nn.Linear(GRAPH_DIM, GRAPH_DIM))
        self.network = network
        self.layers = nn.ModuleList(MessageLayer() for _ in range(3)) if network == "graph" else nn.Sequential(
            nn.Linear(GRAPH_DIM, GRAPH_DIM), nn.SiLU(),
            nn.Linear(GRAPH_DIM, GRAPH_DIM), nn.SiLU(),
        )
        self.output = nn.Linear(GRAPH_DIM, DIM)

    def forward(self, features):
        ids, continuous, edges = features
        kind, symbol = ids.unbind(-1)
        mask = kind != 0
        x = self.types(kind) + self.symbols(symbol) + self.values(continuous)
        if self.network == "graph":
            for layer in self.layers:
                x = layer(x, edges)
        else:
            x = x + self.layers(x)
        x = self.output(x) * mask.unsqueeze(-1)
        return x, mask


class WorldModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.source, self.fusion, self.counterfactual = MODELS[kind]
        layers = []
        for source, target in zip((4, 24, 40, 64), (24, 40, 64, DIM)):
            layers.extend((nn.Conv2d(source, target, 3, stride=2, padding=1),
                           nn.GroupNorm(8, target), nn.SiLU()))
        self.visual = nn.Sequential(*layers)
        self.position = nn.Parameter(torch.empty(16, DIM))
        nn.init.normal_(self.position, std=0.02)
        self.visual_summary = nn.Sequential(
            nn.Flatten(1), nn.Linear(16 * DIM, DIM), nn.LayerNorm(DIM), nn.SiLU()
        )
        self.visual_supervision = nn.Sequential(nn.Linear(DIM, 64), nn.SiLU(), nn.Linear(64, 2))

        if self.source == "numeric":
            self.numeric = nn.Sequential(
                nn.Linear(11, DIM), nn.SiLU(), nn.Linear(DIM, DIM), nn.SiLU()
            )
        if self.source in {"flat", "graph"}:
            self.knowledge = KnowledgeEncoder(self.source)
        if self.fusion == "attention":
            self.attention = nn.MultiheadAttention(DIM, 4, batch_first=True)
            self.fusion_norm = nn.LayerNorm(DIM)
        self.initial = nn.Sequential(nn.Linear(2 * DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
        self.action_embedding = nn.Sequential(nn.Linear(1, 32), nn.SiLU())
        self.time_embedding = nn.Parameter(torch.empty(max(HORIZONS), 16))
        nn.init.normal_(self.time_embedding, std=0.02)
        self.recurrence = nn.GRU(48, DIM, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(DIM, 64), nn.SiLU(), nn.Linear(64, 2))

    def visual_tokens(self, images):
        tokens = self.visual(images).flatten(2).transpose(1, 2) + self.position
        return tokens, self.visual_summary(tokens)

    def forward(self, images, actions, parameters, graph, ablate=False, features=False):
        visual, pre = self.visual_tokens(images)
        aux = self.visual_supervision(pre)
        members = parameters.shape[1]
        repeat = lambda value: value.repeat_interleave(members, dim=0)
        visual_context = repeat(pre)
        knowledge = torch.zeros_like(visual_context)
        attention = None
        if self.source == "numeric" and not ablate:
            knowledge = self.numeric(parameters.flatten(0, 1))
        if self.source in {"flat", "graph"} and not ablate:
            tokens, mask = self.knowledge(graph)
            if self.fusion == "attention":
                visual = repeat(visual)
                safe_mask = mask.clone()
                safe_mask[:, 0] |= ~mask.any(dim=1)
                update, attention = self.attention(
                    visual, tokens, tokens, key_padding_mask=~safe_mask,
                    need_weights=features, average_attn_weights=False,
                )
                conditioned = self.fusion_norm(visual + update)
                knowledge = self.visual_summary(conditioned)
            else:
                knowledge = tokens.sum(dim=1) / mask.sum(1).clamp(min=1).unsqueeze(-1)
        hidden = self.initial(torch.cat((visual_context, knowledge), dim=-1))
        actions = self.action_embedding(repeat(actions).unsqueeze(-1))
        step = self.time_embedding.expand(len(actions), -1, -1)
        with torch.autocast(device_type=actions.device.type, enabled=False):
            latent, _ = self.recurrence(torch.cat((actions, step), dim=-1).float(), hidden.unsqueeze(0).float())
        prediction = self.readout(latent).reshape(len(images), members, actions.shape[1], 2)
        if features:
            return prediction, aux, visual_context, knowledge, attention
        return prediction, aux
