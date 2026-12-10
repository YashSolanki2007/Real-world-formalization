"""Compact multimodal state predictors. The student never calls the simulator or teacher."""

from dataclasses import dataclass

import torch
from torch import nn

from .data import DIM_NUM, MAX_TOKENS, VOCAB

MODES = {
    "A": "images only", "B": "oracle numbers", "C": "V16 learned modules",
    "D": "text concatenation", "E": "text cross-attention", "F": "distilled cross-attention",
    "G": "trajectory-aligned cross-attention", "H": "distilled and aligned cross-attention",
    "I": "unified transformer", "J": "distilled and aligned unified transformer",
    "K": "frozen Qwen adapter", "L": "untrained Qwen distillation control",
    "M": "text feature modulation", "N": "numbers plus their redundant text",
}
TEXT = frozenset("DEFGHIJLMN")
ALIGN = frozenset("GHJ")
DISTILL = frozenset("FHJL")


@dataclass
class Blueprint:
    words: torch.Tensor
    pooled: torch.Tensor
    valid: torch.Tensor


def dense(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


def block(width):
    return nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.0, activation="gelu",
                                      batch_first=True, norm_first=True)


class FrameEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        chans = (4, max(8, width // 4 // 8 * 8), max(16, width // 3 // 8 * 8),
                 max(24, width // 2 // 8 * 8), width)
        layers = []
        for x, y in zip(chans, chans[1:]):
            layers += [nn.Conv2d(x, y, 3, 2, 1), nn.GroupNorm(8, y), nn.SiLU()]
        self.cnn = nn.Sequential(*layers)
        self.position = nn.Parameter(torch.randn(16, width) * .03)
        self.readout = nn.Sequential(nn.Flatten(1), nn.Linear(16 * width, width),
                                     nn.LayerNorm(width), nn.SiLU())
        self.ground = dense(width, width // 2, 2)

    def forward(self, images):
        spatial = self.cnn(images).flatten(2).transpose(1, 2) + self.position
        pre = self.readout(spatial)
        return spatial, pre, self.ground(pre)


class TextEncoder(nn.Module):
    def __init__(self, width, pooling, length=MAX_TOKENS):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, width, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(length, width) * .03)
        self.encoder = nn.TransformerEncoder(block(width), 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.pooling = pooling
        if pooling == "learned":
            self.weights = nn.Linear(width, 1)

    def forward(self, ids):
        valid = ids != 0
        safe = valid.clone()
        safe[:, 0] = True
        states = self.norm(self.encoder(self.embedding(ids) + self.pos[:ids.shape[-1]], src_key_padding_mask=~safe))
        if self.pooling == "mean":
            weight = valid.unsqueeze(-1) / valid.sum(-1, keepdim=True).clamp_min(1).unsqueeze(-1)
        else:
            weight = self.weights(states).masked_fill(~safe.unsqueeze(-1), -1e4).softmax(1)
            weight = weight * valid.unsqueeze(-1)
        return Blueprint(states * valid.unsqueeze(-1), (states * weight).sum(1), safe)


class Cross(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.ff = dense(width, width * 2, width)

    def forward(self, image, text, ablate_head=None):
        b, n, width = image.shape
        q, k, v = [layer(x).reshape(b, x.shape[1], 4, width // 4).transpose(1, 2)
                   for layer, x in zip(self.projections, (image, text.words, text.words))]
        update = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=text.valid[:, None, None])
        if ablate_head is not None:
            gate = (torch.arange(4, device=image.device) != ablate_head).view(1, 4, 1, 1)
            update = update * gate
        z = self.norm(image + self.output(update.transpose(1, 2).reshape(b, n, width)))
        return z + self.ff(z)


class TrajectoryEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(4, 16, 5, 2, 2), nn.SiLU(),
                                 nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.SiLU(),
                                 nn.AvgPool2d(2), nn.Flatten())
        self.output = dense(16 * 32 + 20, width, width)

    def forward(self, future_frames, actions):
        features = self.cnn(future_frames)
        return self.output(torch.cat((features, actions), -1))


class Student(nn.Module):
    def __init__(self, kind, width=96, pooling="mean", injection="every", probabilistic=False,
                 strategy="scratch"):
        super().__init__()
        self.kind, self.width, self.injection = kind, width, injection
        self.probabilistic = probabilistic
        self.visual = FrameEncoder(width)
        self.action = dense(1, 24, 16)
        self.time = nn.Parameter(torch.zeros(20, 8))
        if kind in TEXT:
            self.text = TextEncoder(width, pooling)
        if kind in "BN":
            self.numeric = dense(DIM_NUM, width, width)
        if kind == "K":
            self.teacher_adapter = dense(128, width, width)
        if kind in "EFGHL":
            self.cross = Cross(width)
        if kind in "IJ":
            self.unified = nn.TransformerEncoder(block(width), 2, enable_nested_tensor=False)
            self.modality = nn.Parameter(torch.randn(3, width) * .03)
            self.action_token = nn.Linear(16, width)
        if kind == "M":
            self.film = dense(width, width, 2 * width)
        self.initial = dense(width * 2, width, width)
        self.rnn = nn.GRU(24 + width, width, batch_first=True)
        self.output = dense(width, width, 4 if probabilistic else 2)
        if kind in DISTILL:
            self.teacher_projection = nn.Linear(width, 128)
        if kind in ALIGN:
            self.trajectory = TrajectoryEncoder(width)
            self.language_alignment = dense(width, width, width)
        if strategy in {"joint", "curriculum", "unrelated", "reason", "strict", "mlm", "pre", "frozen"} and kind in TEXT:
            self.reason = dense(width, width, 2)
        if strategy == "mlm":
            self.masked_word = nn.Linear(width, VOCAB)

    def forward(self, images, actions, ids, numeric, teacher=None, visual=None, blueprint=None,
                no_interface=False, head=None):
        families, members = ids.shape[:2]
        spatial, pre, aux = self.visual(images) if visual is None else visual
        action = self.action(actions.unsqueeze(-1)).repeat_interleave(members, dim=0)
        visual_tokens = spatial.repeat_interleave(members, dim=0)
        pre = pre.repeat_interleave(members, dim=0)
        text = blueprint
        if text is None and self.kind in TEXT and not no_interface:
            text = self.text(ids.flatten(0, 1))
        context = torch.zeros_like(pre)
        if text is not None and not no_interface:
            context = text.pooled
            if self.kind in "EFGHL":
                context = self.visual.readout(self.cross(visual_tokens, text, head))
            elif self.kind in "IJ":
                b, l = text.valid.shape
                sequence = torch.cat((visual_tokens + self.modality[0],
                                      text.words + self.modality[1],
                                      self.action_token(action) + self.modality[2]), dim=1)
                mask = torch.cat((torch.ones((b, 16), dtype=torch.bool, device=action.device),
                                  text.valid, torch.ones((b, 20), dtype=torch.bool, device=action.device)), 1)
                fused = self.unified(sequence, src_key_padding_mask=~mask)
                context = self.visual.readout(fused[:, :16])
            elif self.kind == "M":
                gamma, beta = self.film(text.pooled).chunk(2, dim=-1)
                context = pre * (1 + gamma) + beta
        if not no_interface and self.kind in "BN":
            context = context + self.numeric(numeric.flatten(0, 1))
        if not no_interface and self.kind == "K":
            context = self.teacher_adapter(teacher.flatten(0, 1).float())
        state = self.initial(torch.cat((context, pre), -1))
        repeated = context if self.injection == "every" else torch.zeros_like(context)
        recurrent = torch.cat((action, self.time.expand(len(action), -1, -1),
                               repeated.unsqueeze(1).expand(-1, action.shape[1], -1)), -1)
        with torch.autocast(device_type=action.device.type, enabled=False):
            latent, _ = self.rnn(recurrent.float(), state.unsqueeze(0).float())
        outcome = self.output(latent).reshape(families, members, 1, action.shape[1], -1)
        mean = outcome[..., :2]
        std = .025 + nn.functional.softplus(outcome[..., 2:].float()) if self.probabilistic else None
        return mean, std, aux[:, None], text

    def deployment_parameters(self):
        auxiliary = ("teacher_projection.", "trajectory.", "language_alignment.", "reason.", "masked_word.")
        return sum(p.numel() for name, p in self.named_parameters() if not name.startswith(auxiliary))
