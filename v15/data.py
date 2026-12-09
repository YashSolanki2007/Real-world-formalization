"""Generate grouped world-model datasets and encode formal programs reproducibly."""

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .formal import EDGE_TYPES, NODE_TYPES, Graph, Node, to_graph
from .physics import DT, INTERACTIONS, render, rollout

DATA_SEED = 20261208
MEMBERS = 5
TRAIN_MU = np.array([0.1, 0.2, 0.3, 0.4])
TRAIN_MASS = np.array([1.25, 2.0, 2.75, 3.5, 4.25])
COMP_TRAIN = ((), *( (kind,) for kind in INTERACTIONS ),
              ("friction", "drag"), ("friction", "external"), ("drag", "incline"),
              ("spring", "external"), ("spring", "incline"), ("external", "incline"))
COMP_HELD = (("friction", "spring"), ("drag", "spring"), ("friction", "drag", "spring"))
FRICTION_SPLITS = ("id", "mu_inside", "mu_outside", "mass_inside", "mass_outside",
                   "force_inside", "force_outside")
COMPOSITION_SPLITS = ("id", "composition", "relation")
DIRECTIONS = {"friction": "opposite_velocity", "drag": "opposite_velocity",
              "spring": "towards_origin", "external": "positive_x", "incline": "positive_x"}
# Symbols cover the static grammar and benchmark concepts without fitting on test parameters.
SYMBOLS = ("<unknown>", "rigid_body", "plane", *INTERACTIONS, "mass", "coefficient",
           "strength", "direction", "block.velocity", "opposite_velocity", "towards_origin",
           "positive_x", "negative_x", "joint", "appearance", "striped", "observed")
SYMBOL_INDEX = {name: i + 1 for i, name in enumerate(SYMBOLS)}
TYPE_INDEX = {name: i + 1 for i, name in enumerate(NODE_TYPES)}
EDGE_INDEX = {name: i + 1 for i, name in enumerate(EDGE_TYPES)}
MAX_NODES = 42
MAX_EDGES = 52


@dataclass
class Dataset:
    images: np.ndarray
    actions: np.ndarray
    current: np.ndarray
    future: np.ndarray
    numerical: np.ndarray
    programs: np.ndarray
    family: np.ndarray


def make_program(mass, strengths, present, irrelevant=False):
    lines = ["ENTITY(block, rigid_body)", "ENTITY(surface, plane)",
             f"PROPERTY(block, mass, {mass:.8g})"]
    for kind, value, active in zip(INTERACTIONS, strengths, present):
        if not active:
            continue
        direction = "negative_x" if value < 0 else DIRECTIONS[kind]
        prop = "coefficient" if kind == "friction" else "strength"
        lines.extend((f"INTERACTION({kind}, block, surface)", f"PROPERTY({kind}, {prop}, {abs(value):.8g})",
                      f"AFFECTS({kind}, block.velocity)", f"RELATION({kind}, direction, {direction})"))
    active_names = [kind for kind, active in zip(INTERACTIONS, present) if active]
    for left, right in combinations(active_names, 2):
        lines.append(f"COMPOSE({left}, {right})")
    if irrelevant:
        lines.append("PROPERTY(block, appearance, striped)")
    return "\n".join(lines)


def graph_features(graph):
    if len(graph.nodes) > MAX_NODES or 2 * len(graph.edges) > MAX_EDGES:
        raise ValueError("Program exceeds the tensor capacity configured for this benchmark")
    node_ids = np.zeros((MAX_NODES, 2), dtype=np.uint8)
    numbers = np.zeros((MAX_NODES, 2), dtype=np.float32)
    edges = np.zeros((MAX_EDGES, 3), dtype=np.uint8)
    for idx, node in enumerate(graph.nodes):
        node_ids[idx] = TYPE_INDEX[node.kind], SYMBOL_INDEX.get(node.symbol, 1)
        if node.number is not None:
            numbers[idx] = node.number, 1
    for idx, (src, dst, kind) in enumerate(graph.edges):
        rel = EDGE_INDEX[kind]
        edges[2 * idx] = src, dst, rel
        edges[2 * idx + 1] = dst, src, rel + len(EDGE_TYPES)
    return node_ids, numbers, edges


def encode_programs(programs):
    unique, index = np.unique(programs, return_inverse=True)
    encoded = [graph_features(to_graph(text)) for text in unique]
    ids, numeric, edges = (np.stack(group) for group in zip(*encoded))
    used_nodes = np.count_nonzero(ids[..., 0], axis=1).max()
    used_edges = np.count_nonzero(edges[..., 2], axis=1).max()
    return (ids[:, :used_nodes], numeric[:, :used_nodes], edges[:, :used_edges],
            index.reshape(programs.shape))


def generate(phase, split, count, seed):
    rng = np.random.default_rng(seed)
    family = (np.int64(seed) << np.int64(32)) + np.arange(count, dtype=np.int64)
    current = np.stack((rng.uniform(-2.4, 2.4, count), rng.uniform(-3, 3, count)), axis=-1)
    current[rng.random(count) < 0.2, 1] = 0
    frames = current[:, :1] + current[:, 1:] * DT * np.arange(-3, 1)
    batches = [render(frames[start:start + 256], rng) for start in range(0, count, 256)]
    images = np.concatenate(batches, axis=0)
    magnitude = rng.choice([0.0, 3.0, 6.0, 14.0, 18.0, 22.0], size=(count, 4))
    if split == "force_inside":
        magnitude = rng.uniform(8, 12, (count, 4))
    elif split == "force_outside":
        magnitude = rng.uniform(24, 30, (count, 4))
    actions = np.repeat(magnitude * rng.choice([-1, 1], size=(count, 4)), 5, axis=-1)

    mass_values = {
        "mass_inside": np.array([1.625, 2.375, 3.125, 3.875]),
        "mass_outside": np.array([0.5, 0.75, 4.65, 5.0]),
    }.get(split, TRAIN_MASS)
    mass = rng.choice(mass_values, (count, 1)) * np.ones((count, MEMBERS))
    strengths = np.zeros((count, MEMBERS, len(INTERACTIONS)))
    present = np.zeros_like(strengths, dtype=bool)
    if phase == "friction":
        coefficients = {"mu_inside": [0.15, 0.25, 0.35], "mu_outside": [0.5, 0.6, 0.8, 1.0]}.get(split, TRAIN_MU)
        # Four friction interventions plus a mass intervention during training.
        order = np.argsort(rng.random((count, len(coefficients))), axis=1)
        slots = np.arange(MEMBERS) % len(coefficients) if split.startswith("mu_") else [0, 1, 2, 3, 0]
        strengths[..., 0] = np.asarray(coefficients)[order[:, slots]]
        present[..., 0] = True
        if not split.startswith("mu_"):
            mass[:, -1] = np.asarray(mass_values)[
                (np.searchsorted(mass_values, mass[:, 0]) + 1) % len(mass_values)
            ]
    else:
        choices = COMP_HELD if split == "composition" else COMP_TRAIN
        if split == "relation":
            choices = (("external",),)
        combos = rng.integers(len(choices), size=(count, MEMBERS))
        for i, combo in enumerate(choices):
            for kind in combo:
                present[..., INTERACTIONS.index(kind)] |= combos == i
        amplitudes = ([0.1, 0.2, 0.3, 0.4], [0.8, 1.2, 1.6, 2.0], [0.6, 1.0, 1.4, 1.8],
                      [2.0, 3.0, 4.0, 5.0], [0.10, 0.14, 0.18, 0.22])
        for index, values in enumerate(amplitudes):
            strength = rng.choice(values, size=(count, 1))
            if INTERACTIONS[index] in {"external", "incline"}:
                signs = rng.choice([-1, 1], size=(count, MEMBERS))
                if split == "relation":
                    signs = np.ones_like(signs)
                    signs[:, 1::2] = -1
                strength = strength * signs
            strengths[..., index] = strength * present[..., index]
    args = current[:, None, 0], current[:, None, 1], actions[:, None], mass, strengths
    state = rollout(*args)
    numerical = np.concatenate((mass[..., None], strengths, present.astype(float)), axis=-1)
    programs = [
        make_program(mass[i, j], strengths[i, j], present[i, j])
        for i in range(count) for j in range(MEMBERS)
    ]
    return Dataset(images, actions.astype(np.float32), current.astype(np.float32),
                   state.astype(np.float32), numerical.astype(np.float32),
                   np.asarray(programs).reshape(count, MEMBERS), family)


def build(phase, profile, root):
    train = 256 if profile == "pilot" else (4000 if phase == "friction" else 2400)
    test = 48 if profile == "pilot" else 192
    splits = FRICTION_SPLITS if phase == "friction" else COMPOSITION_SPLITS
    root.mkdir(parents=True, exist_ok=True)
    phase_seed = DATA_SEED + (500 if phase == "composition" else 0)
    for index, split in enumerate(("train", "validation", *splits)):
        count = train if split == "train" else test
        data = generate(phase, split, count, phase_seed + index)
        path = root / f"{split}.npz"
        np.savez(path, **data.__dict__)
        print(f"{phase} {split} {count} families from seed {phase_seed + index}", flush=True)


def read(root, split):
    with np.load(root / f"{split}.npz", allow_pickle=False) as data:
        return Dataset(**{key: data[key] for key in Dataset.__dataclass_fields__})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("friction", "composition"), required=True)
    cli.add_argument("--profile", choices=("pilot", "full"), required=True)
    args = cli.parse_args()
    build(args.phase, args.profile, args.out)
