"""Attach evaluated relations to the existing V6 per-requirement object inputs."""
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import torch

from v5.train import frozen_hash
from v6.model import Batch, Policy, dynamic
from v6.train import model_batch
from .formal import ENV_TYPES, ENV_WIDTH, LIBRARY, PROC_FIELDS, compile_library, physical_inputs


RESULT = Path("results/active_blueprint_manipulation_v7")
DESIGNS = {"I": "environmental", "J": "environmental + procedural"}
WIDTH = 132
FIELDS = ENV_WIDTH + len(PROC_FIELDS)


class FormalPolicy(Policy):
    def __init__(self, key, width=WIDTH, library=LIBRARY):
        if key not in DESIGNS: raise ValueError(f"Unknown V7 policy {key}")
        super().__init__("D", width, physical_fields=FIELDS)
        self.key = key
        self.library = compile_library(library)
        self.experiment_config = {"design": DESIGNS[key], "library_sha256": hashlib.sha256(library.encode()).hexdigest(),
                                  "model_observations": "V6 behavioral records plus observation-derived physical fields",
                                  "procedural": key == "J"}

    def features(self, batch, mode="normal"):
        goal = dynamic(batch, "D")
        geometry = batch.geometry
        if mode == "wrong_geometry": geometry = geometry[:, [0, 2, 3, 1, 4]]
        environment, procedure = physical_inputs(batch.history, geometry, goal[0], goal[1], batch.phase_age,
                                                 self.key == "J", self.library)
        if mode == "environment_mask": environment[:] = 0
        if mode == "environment_corrupt":
            channel = 0
            for name, typ in ENV_TYPES.items():
                size = 2 if typ == "vec2" else 1
                if name in ("surface_gap", "obstacle_gap", "neighbor_gap", "wall_gap"):
                    environment[..., channel] = .12-environment[..., channel]
                elif name in ("contact_normal", "improvement_direction", "approach_alignment", "normal_alignment", "velocity_alignment"):
                    environment[..., channel:channel+size] *= -1
                channel += size
        expanded = np.zeros((*goal[1].shape[:3], FIELDS), dtype=np.float32)
        expanded[:, :, 1:4, :ENV_WIDTH] = environment
        if procedure is not None and mode != "procedure_mask":
            expanded[:, :, 1:4, ENV_WIDTH:] = procedure
        return (*goal, expanded)

    def neural(self, batch, prepared, mode="normal"):
        return super().neural(batch, prepared[:-1], physical=prepared[-1])


def replay_batch(replay, index):
    batch, target = model_batch(replay, index)
    episodes, ticks = index
    start = np.fromiter((next(start for start, _ in reversed(replay.groups[group]["phases"]) if start <= tick)
                         for group, tick in zip(replay.group[episodes], ticks)), dtype=int, count=len(ticks))
    return replace(batch, phase_age=ticks-start), target


class Frozen:
    def __init__(self, model):
        self.model = model.eval()
        self.start = 0

    def start_phase(self, tick):
        self.start = tick

    @torch.inference_mode()
    def __call__(self, h, a, g, r, source, tick, monitor, witness, mode):
        if not isinstance(source, str): source = source.program.source
        b = Batch(h, a, g, r, source, tick, monitor, witness, tick-self.start)
        action, bundle = self.model(b, mode)
        return action.float().cpu().numpy(), bundle[7]


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = FormalPolicy(config["architecture"], config["width"])
    if config["library_sha256"] != model.experiment_config["library_sha256"]:
        raise ValueError(f"Physical library changed for frozen checkpoint {path}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if frozen_hash(model) != checkpoint["weight_hash"]: raise ValueError(f"Frozen weight checksum failed for {path}")
    return model.eval(), config, checkpoint["step"], checkpoint["weight_hash"]
