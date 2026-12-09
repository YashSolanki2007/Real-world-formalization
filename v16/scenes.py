"""Reproduce V15 datasets and generate controlled multi-object relational worlds."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from v15.data import DATA_SEED, FRICTION_SPLITS, read
from v15.physics import DT, G, INTERACTIONS, constant_step, render
from .compiler import Circuit, Interaction, KINDS, compile_program, formalize, numeric_route

SINGLE_COMPOSITION = ("id", "composition", "relation", "four_interactions", "stiction")
MULTI_SPLITS = ("id", "rewire", "redirect_force", "redirect_friction", "ring3", "disconnected3",
                "chain4", "chain5", "chain6", "chain8", "ring6", "star6", "branched6",
                "multiplex3", "parameters")
MULTI_SEED = DATA_SEED + 1600


@dataclass
class Scenes:
    images: np.ndarray
    actions: np.ndarray
    current: np.ndarray
    future: np.ndarray
    mask: np.ndarray
    mass: np.ndarray
    edge: np.ndarray
    values: np.ndarray
    coupling: np.ndarray
    original_edge: np.ndarray
    original_values: np.ndarray
    families: np.ndarray


def batch_circuits(masses, interactions, verify=True):
    families, members, slots = masses.shape
    circuits = []
    max_edges, max_source = 1, 1
    for family in range(families):
        for member in range(members):
            # Slots are inferred from the shared grounding mask, never from trajectories.
            active = tuple(float(m) for m in masses[family, member] if m > 0)
            original = interactions[family][member]
            direct = numeric_route(active, original)
            if verify:
                text, bindings = formalize(active, original)
                circuit = compile_program(text, bindings)
                if direct != circuit:
                    raise ValueError("Formal and numeric routes disagree")
            else:
                circuit = direct
            circuits.append((circuit, original))
            max_edges = max(max_edges, len(circuit.edges))
            max_source = max(max_source, len(original))
    edges = np.zeros((families, members, max_edges, 3), dtype=np.int16)
    values = np.zeros_like(edges, dtype=np.float32)
    source_edges = np.zeros((families, members, max_source, 3), dtype=np.int16)
    source_values = np.zeros_like(source_edges, dtype=np.float32)
    coupled = np.zeros((families, members, max_edges, max_edges), dtype=bool)
    for pair_idx, (circuit, original) in enumerate(circuits):
        row, member = divmod(pair_idx, members)
        for collection, edge_tensor, property_tensor in ((circuit.edges, edges, values),
                                                          (original, source_edges, source_values)):
            for slot, item in enumerate(collection):
                edge_tensor[row, member, slot] = KINDS.index(item.kind) + 1, item.receiver, item.peer
                property_tensor[row, member, slot] = item.parameter, item.direction, item.anchor
        for left, right in circuit.links:
            coupled[row, member, left, right] = True
    return edges, values, coupled, source_edges, source_values


def decode_source(edges, values):
    return tuple(Interaction(KINDS[kind - 1], int(receiver), int(peer), *map(float, props))
                 for (kind, receiver, peer), props in zip(edges, values) if kind)


def single_world(data):
    mass = data.numerical[..., :1]
    interactions = [
        [tuple(Interaction(kind, 0, -1, abs(float(value)), -1 if value < 0 else 1)
               for kind, value, active in zip(INTERACTIONS, traj[1:6], traj[6:]) if active)
         for traj in family] for family in data.numerical
    ]
    edges, values, coupled, orig, orig_values = batch_circuits(mass, interactions)
    return Scenes(data.images[:, None], data.actions[:, None], data.current[:, None],
                  data.future[:, :, None], np.ones((len(mass), 1), dtype=bool),
                  mass, edges, values, coupled, orig, orig_values, data.family)


def make_four(data):
    from v15.physics import rollout
    rng = np.random.default_rng(DATA_SEED + 1610)
    mass = data.mass
    params = np.zeros((*mass.shape[:2], len(KINDS)))
    on = np.arange(len(mass) * mass.shape[1]).reshape(mass.shape[:2]) % 5
    for kind, choices in enumerate(((.1, .4), (.8, 2.0), (.6, 1.8), (2., 5.), (.1, .22))):
        params[..., kind] = rng.choice(choices, size=on.shape) * (on != kind)
    states = rollout(data.current[:, 0, 0, None], data.current[:, 0, 1, None],
                     data.actions[:, :1], mass[..., 0], params)
    interactions = [[tuple(Interaction(kind, 0, -1, float(p)) for kind, p in zip(KINDS, row) if p)
                     for row in family] for family in params]
    edges, values, coupled, orig, orig_values = batch_circuits(mass, interactions)
    return Scenes(data.images, data.actions, data.current, states[:, :, None].astype(np.float32),
                  data.mask, mass, edges, values, coupled, orig, orig_values, data.families + 12345678)


def make_stiction(data):
    from v15.physics import STATIC_RATIO
    length = len(data.images)
    rng = np.random.default_rng(DATA_SEED + 1611)
    mass = rng.choice([1.25, 2.0, 2.75], (length, 1, 1))
    masses = np.broadcast_to(mass, (length, 4, 1)).copy()
    friction = rng.choice([.2, .3, .4], length)
    position = data.current[:, :1, 0]
    initial = np.stack((position, np.zeros_like(position)), axis=-1)
    actions = np.zeros((length, 1, 20), dtype=np.float32)
    frames = render(np.repeat(position, 4, axis=1), rng)[:, None]
    grouped = []
    for m, mu in zip(mass.flatten(), friction):
        stationary = (Interaction("friction", 0, -1, float(mu)),)
        threshold = m * mu * G * STATIC_RATIO
        left = (Interaction("external", 0, -1, float(.67 * threshold)),)
        right = (Interaction("external", 0, -1, float(.59 * threshold)),)
        grouped.append((stationary, stationary + left, stationary + right, stationary + left + right))
    edges, vals, links, orig, orig_vals = batch_circuits(masses, grouped)
    future = physical_rollout(initial, actions, masses, edges, vals)
    families = data.families + 12345679
    return Scenes(frames, actions, initial.astype(np.float32), future, data.mask,
                  masses.astype(np.float32), edges, vals, links, orig, orig_vals, families)


def topology(split, n):
    if split.startswith("ring"):
        return [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)]
    if split == "star6":
        return [(0, i) for i in range(1, n)]
    if split == "disconnected3":
        return [(0, 1)]
    if split == "branched6":
        return [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)]
    return [(i, i + 1) for i in range(n - 1)]


def physical_rollout(initial, actions, masses, edges, values):
    """Dry friction plus explicit elastic, damping, incline and external forces."""
    n = initial.shape[1]
    kind, dst, src = np.moveaxis(edges, -1, 0)
    param, direction, anchor = np.moveaxis(values, -1, 0)
    eye = np.eye(n)
    receive = eye[dst]
    sending = eye[np.maximum(src, 0)] * (src >= 0)[..., None]
    friction = np.einsum("fme,fmen->fmn", param * (kind == 1), receive)
    constant = np.einsum("fme,fmen->fmn", param * direction * (kind == 4), receive)
    constant += masses * G * np.einsum("fme,fmen->fmn", param * direction * (kind == 5), receive)
    mass = np.maximum(masses, .1)
    source_offset = np.where(src < 0, anchor, 0.0)
    spring = param * (kind == 3)
    drag = param * (kind == 2)
    x, v = initial[:, None, :, 0], initial[:, None, :, 1]
    states = []
    for tick in range(actions.shape[-1]):
        action = actions[:, None, :, tick]
        for _ in range(4):
            offset = np.einsum("fmn,fmen->fme", x, sending - receive) + source_offset
            velocity_diff = np.einsum("fmn,fmen->fme", v, sending - receive)
            effects = np.einsum("fme,fmen->fmn", spring * offset + drag * velocity_diff, receive)
            x, v = constant_step(x, v, action + constant + effects, mass, friction, DT / 4)
            x, v = np.where(masses > 0, x, 0), np.where(masses > 0, v, 0)
        states.append(np.stack((x, v), axis=-1))
    return np.stack(states, axis=-2).astype(np.float32)


def multi(split, count, seed):
    rng = np.random.default_rng(seed)
    sizes = {"chain4": 4, "chain5": 5, "chain6": 6, "chain8": 8, "ring6": 6, "star6": 6, "branched6": 6}
    fixed = sizes.get(split, 3)
    slots = 3 if split in {"train", "validation", "id"} else fixed
    sizes = rng.integers(1, 4, count) if split in {"train", "validation", "id"} else np.full(count, fixed)
    mask = np.arange(slots)[None] < sizes[:, None]
    mass = rng.choice([1.25, 2.0, 2.75, 3.5], size=(count, slots)) * mask
    if split == "parameters":
        mass = rng.choice([.55, .85, 4.6, 5.0], size=(count, slots)) * mask
    positions = rng.uniform(-2.1, 2.1, (count, slots)) * mask
    velocities = rng.uniform(-2.6, 2.6, (count, slots)) * mask
    velocities[rng.random((count, slots)) < .15] = 0
    initial = np.stack((positions, velocities), axis=-1)
    camera_states = positions[..., None] + velocities[..., None] * DT * np.arange(-3, 1)
    # An oracle visual correspondence returns each tracked object's masked foreground stream.
    # No numeric position, velocity or future information is fed to the encoders.
    flat = camera_states.reshape(-1, 4)
    frames = np.concatenate([render(flat[i:i + 256], rng) for i in range(0, len(flat), 256)])
    frames = frames.reshape(count, slots, 4, 64, 64)
    frames = frames * mask[..., None, None, None]
    actions = rng.choice([-8., -4., 0., 4., 8.], (count, slots, 4))
    actions = np.repeat(actions * mask[..., None], 5, axis=-1)
    grouped = []
    for family, n in enumerate(sizes):
        chain = topology(split, n)
        links = [
            Interaction("spring" if rng.random() < .8 or split == "multiplex3" else "drag",
                        a, b, float(rng.choice([.75, 1.25, 2.0, 2.75])))
            for a, b in chain
        ]
        if split == "multiplex3":
            links.append(Interaction("drag", chain[0][0], chain[0][1], 1.0))
        unary = [Interaction("friction", int(rng.integers(n)), -1, float(rng.choice([.1, .2, .3, .4]))),
                 Interaction("external", int(rng.integers(n)), -1, 2.5, 1 if rng.random() < .5 else -1)]
        if rng.random() < .5:
            unary.append(Interaction("drag", int(rng.integers(n)), -1, 1.25))
        if rng.random() < .35:
            unary.append(Interaction("spring", int(rng.integers(n)), -1, 1.0, anchor=.5))
        if rng.random() < .3:
            unary.append(Interaction("incline", int(rng.integers(n)), -1, .14))
        if split == "parameters":
            links = [Interaction(e.kind, e.receiver, e.peer, e.parameter * 1.5) for e in links]
        base = links + unary
        if split in {"rewire", "redirect_force", "redirect_friction"}:
            if split == "rewire":
                base[:2] = [Interaction("spring", 0, 1, 1.25), Interaction("spring", 1, 2, 2.75)]
                changed = [Interaction("spring", 0, 2, 1.25), base[1], *unary]
            else:
                kind = "external" if split == "redirect_force" else "friction"
                changed = [
                    Interaction(e.kind, (e.receiver + 1) % n, e.peer, e.parameter, e.direction, e.anchor)
                    if e.kind == kind else e for e in base
                ]
            grouped.append((tuple(base), tuple(changed)))
        else:
            permutation = rng.permutation(n)
            def reroute(e):
                return Interaction(e.kind, int(permutation[e.receiver]),
                                   int(permutation[e.peer]) if e.peer >= 0 else -1,
                                   e.parameter, e.direction, e.anchor)
            grouped.append((tuple(base), tuple(map(reroute, base)),
                            tuple(edge for index, edge in enumerate(base) if index != len(links))))
    members = len(grouped[0])
    mass = np.repeat(mass[:, None], members, axis=1).astype(np.float32)
    edges, values, coupled, orig, orig_values = batch_circuits(mass, grouped)
    future = physical_rollout(initial, actions, mass, edges, values)
    families = (np.int64(seed) << np.int64(32)) + np.arange(count, dtype=np.int64)
    return Scenes(frames, actions.astype(np.float32), initial.astype(np.float32), future, mask,
                  mass, edges, values, coupled, orig, orig_values, families)


def save(data, path):
    np.savez(path, **vars(data))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return Scenes(**{name: data[name] for name in Scenes.__dataclass_fields__})


def prepare(phase, base, output, pilot=False):
    output.mkdir(exist_ok=True, parents=True)
    if phase == "multi":
        splits = ("train", "validation", *MULTI_SPLITS)
        for i, split in enumerate(splits):
            count = (256 if pilot else 1800) if split == "train" else (40 if pilot else 144)
            save(multi(split, count, MULTI_SEED + i), output / f"{split}.npz")
            print(phase, split, count, flush=True)
    else:
        splits = ("train", "validation", *(FRICTION_SPLITS if phase == "friction" else SINGLE_COMPOSITION[:3]))
        for split in splits:
            data = read(base, split)
            if pilot:
                limit = 256 if split == "train" else 48
                data = type(data)(**{key: val[:limit] for key, val in vars(data).items()})
            save(single_world(data), output / f"{split}.npz")
            print(phase, split, len(data.images), flush=True)
        if phase == "composition":
            reference = load(output / "composition.npz")
            save(make_four(reference), output / "four_interactions.npz")
            save(make_stiction(reference), output / "stiction.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("friction", "composition", "multi"), required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.phase != "multi" and args.base is None:
        parser.error("V15 data is required for the single-object phases")
    prepare(args.phase, args.base, args.out, args.pilot)
