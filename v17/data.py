"""Reproducible counterfactual sliding-block data and natural-language blueprints."""

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from v15.data import DATA_SEED, FRICTION_SPLITS, generate
from v15.physics import DT, G, constant_step, render
from v16.scenes import Scenes, load, make_stiction, single_world

SEED = 172026
VARIANTS = ("standard", "alt", "order", "held", "words", "irrelevant", "omit", "conflict")
NOVEL = ("quadratic", "spatial", "threshold")
SPLITS = (*FRICTION_SPLITS, "composition", "drag_inside", "drag_outside",
          "spring_inside", "spring_outside", "stiction", *NOVEL)
TOK_PATTERN = re.compile(r"[a-z]+|[0-9]|[^\s]")
VOCAB = 1024
MAX_TOKENS = 112
DIM_NUM = 14
NUM_NAMES = ("mass", "friction", "drag", "spring", "external", "incline", "quadratic",
             "spatial", "threshold", "count_force", "friction_present", "drag_power", "switch", "secondary")


def tokens(text, length=MAX_TOKENS):
    """Hash lexical pieces. Digits are ordinary tokens, with no value extraction."""
    result = np.zeros(length, np.int16)
    values = TOK_PATTERN.findall(text.lower())
    if len(values) >= length:
        raise ValueError(f"Description has {len(values)} tokens, exceeds budget {length - 1}")
    result[0] = 1
    for i, word in enumerate(values, 1):
        result[i] = 2 + int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "little") % (VOCAB - 2)
    return result


SMALL = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
TEENS = ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def spelling(number):
    digits = f"{abs(float(number)):.3f}".rstrip("0").rstrip(".")
    whole, _, fractional = digits.partition(".")
    value = int(whole)
    if value < 10:
        words = SMALL[value]
    elif value < 20:
        words = TEENS[value - 10]
    elif value < 100:
        words = TENS[value // 10] + (" " + SMALL[value % 10] if value % 10 else "")
    else:
        words = " ".join(SMALL[int(d)] for d in whole)
    if fractional:
        words += " point " + " ".join(SMALL[int(d)] for d in fractional)
    return ("minus " if number < 0 else "") + words


def describe(mass, edges, strengths, variant, novel=None):
    v = "standard" if variant in {"irrelevant", "omit", "conflict"} else variant
    fmt = spelling if v == "words" else lambda x: f"{float(x):.5g}"
    mass_text = fmt(mass)
    if v == "held":
        opening = f"Weighing in at {mass_text} kg, the slider travels along a horizontal track."
    elif v == "alt":
        opening = f"A block of mass {mass_text} kilograms is on a level floor."
    else:
        opening = f"The block has a mass of {mass_text} kilograms."
    lines = []
    for edge, parameter in zip(edges, strengths):
        kind = int(edge[0])
        coefficient, direction, _ = parameter
        p = fmt(coefficient)
        sense = "leftward" if direction < 0 else "rightward"
        if kind == 1:
            if variant == "omit":
                continue
            if v == "held":
                p = fmt(coefficient * 100)
                item = f"Sliding resistance is {p} percent of the normal contact force and acts against travel."
            elif v == "alt":
                item = f"Kinetic friction opposes motion. Its coefficient is {p}."
            else:
                item = f"The kinetic friction coefficient is {p}."
        elif kind == 2:
            item = (f"Motion is damped in proportion to speed, at a rate of {p}." if v == "held"
                    else f"Linear drag has coefficient {p} and opposes the direction of motion.")
        elif kind == 3:
            item = (f"A tether attached at the origin has stiffness {p}." if v == "held"
                    else f"A spring of stiffness {p} pulls the block toward the origin.")
        elif kind == 4:
            item = f"A constant {sense} push of {p} newtons acts on the block."
        elif kind == 5:
            item = f"The incline contributes a {sense} pull with slope sine {p}."
        else:
            continue
        lines.append(item)
    if not lines:
        lines.append("The surface is frictionless and there are no background interactions." if variant != "omit"
                     else "The surface properties are unspecified.")
    if novel:
        law, coefficient = novel
        p = fmt(coefficient)
        if law == "quadratic":
            novel_line = f"Air resistance opposes travel and grows with the square of speed. Its strength is {p}."
        elif law == "spatial":
            novel_line = f"The surface has friction coefficient {p} to the left of the origin. It triples to the right."
        else:
            novel_line = f"Additional drag turns on only above a speed of 1.4 meters per second, with strength {p}."
        lines = [novel_line]
    if variant == "order":
        sentence = " ".join(reversed(lines)) + " " + opening
    else:
        sentence = f"{opening} {' '.join(lines)}"
    if variant == "irrelevant":
        sentence += " A blue camera records the trial for an illustrated lab notebook."
    if variant == "conflict":
        sentence += " A contradictory note says the kinetic friction coefficient is 0.91."
    return sentence


def law_world(data, name, seed):
    rng = np.random.default_rng(seed)
    size = len(data.images)
    mass = data.mass[:, :5, 0].copy()
    actions = data.actions[:, 0]
    x_initial, v_initial = data.current[:, 0].T
    if name.startswith(("drag", "spring")):
        kind = 2 if name.startswith("drag") else 3
        values = ([.95, 1.35, 1.75, 1.9, 1.] if kind == 2 else [.7, .9, 1.2, 1.5, 1.7])
        if name.endswith("outside"):
            values = [.2, .3, 2.8, 3.6, 4.5] if kind == 2 else [.15, .3, 2.4, 3.2, 4.]
        strength = np.asarray(values)[rng.permuted(np.tile(np.arange(5), (size, 1)), axis=1)]
        coefficient = None
    else:
        strength = rng.choice([.11, .23, .41, .57], (size, 5))
        strength[:, 0] = 0.0
        kind = 0
        coefficient = strength
    positions = np.broadcast_to(x_initial[:, None], mass.shape).copy()
    velocity = np.broadcast_to(v_initial[:, None], mass.shape).copy()
    path = []
    for action in actions.T:
        for _ in range(8):
            extra = np.zeros_like(positions)
            mu = np.zeros_like(extra)
            if name == "quadratic":
                extra = -strength * velocity * np.abs(velocity)
            elif name == "spatial":
                mu = strength * np.where(positions > 0, 3, 1)
            elif name == "threshold":
                extra = -strength * velocity * (abs(velocity) > 1.4)
            elif kind == 2:
                extra = -strength * velocity
            elif kind == 3:
                extra = -strength * positions
            positions, velocity = constant_step(positions, velocity, action[:, None] + extra, mass, mu, DT / 8)
        path.append(np.stack((positions, velocity), -1))
    edge = np.zeros((size, 5, 1, 3), np.int16)
    edge[..., 0, 0] = kind
    edge[..., 0, 2] = -1
    vals = np.zeros_like(edge, dtype=np.float32)
    vals[..., 0, 0] = strength
    vals[..., 0, 1] = 1
    return Scenes(data.images, data.actions, data.current, np.stack(path, axis=-2)[:, :, None].astype(np.float32),
                  data.mask, mass[..., None], edge, vals, np.zeros((size, 5, 1, 1), bool),
                  edge, vals, data.families + (seed << 8)), coefficient


def take(source, limit, seed):
    idx = np.random.default_rng(seed).choice(len(source.images), min(limit, len(source.images)), replace=False)
    return Scenes(**{field.name: getattr(source, field.name)[idx] for field in fields(Scenes)})


def blueprint_arrays(data, bank, variants, novel=None, coefficient=None):
    shape = data.mass.shape[:2]
    numeric = np.zeros((*shape, DIM_NUM), np.float32)
    ids = np.zeros((*shape, len(variants)), np.int32)
    env = np.zeros(shape, np.int32)
    vocabulary = bank["vocabulary"]
    env_table = bank["env"]
    for idx in np.ndindex(shape):
        mass = float(data.mass[idx][0])
        edges, values = data.original_edge[idx], data.original_values[idx]
        n = numeric[idx]
        n[0] = mass
        for edge, param in zip(edges, values):
            kind = edge[0]
            if kind:
                n[kind] += param[0] * (param[1] if kind >= 4 else 1)
                if kind == 1:
                    n[10] = 1
                if kind == 2:
                    n[11] = 1
                if kind == 4:
                    n[9] += 1
        law = None
        if novel:
            p = float(coefficient[idx])
            n[6 + NOVEL.index(novel)] = p
            n[11:14] = (2., 0., 0.) if novel == "quadratic" else (0., 0., 3.) if novel == "spatial" else (1., 1.4, 0.)
            law = novel, p
        key = tuple(round(float(z), 6) for z in n)
        env[idx] = env_table.setdefault(key, len(env_table))
        for vi, variant in enumerate(variants):
            words = describe(mass, edges, values, variant, law)
            ids[(*idx, vi)] = vocabulary.setdefault(words, len(vocabulary))
    return numeric, ids, env


def future_frames(data, seed):
    x = data.future[:, :, 0, [0, 4, 9, 19], 0]
    if x.shape != (*data.mass.shape[:2], 4):
        raise RuntimeError(f"Unexpected trajectory dimensions {x.shape}")
    all_images = []
    for alternative in range(x.shape[1]):
        rng = np.random.default_rng(seed)
        all_images.append(np.concatenate([render(x[i:i + 128, alternative], rng)
                                          for i in range(0, len(x), 128)]))
    return np.stack(all_images, axis=1)


def save_dataset(directory, name, part, bank, variants, novel=None, coefficient=None, has_future_video=False):
    numeric, ids, env = blueprint_arrays(part, bank, variants, novel, coefficient)
    frame = future_frames(part, SEED + 73) if has_future_video else np.empty(0, np.uint8)
    np.savez(directory / f"{name}.npz", images=part.images, actions=part.actions, current=part.current,
             future=part.future, mass=part.mass, mask=part.mask, edge=part.edge, values=part.values,
             coupling=part.coupling, numeric=numeric, text_id=ids, env=env, families=part.families,
             video=frame)
    print(name, len(part.images), part.mass.shape[1], len(bank["vocabulary"]), flush=True)
    return np.unique(ids)


def build(args):
    output, base = args.out, args.base
    output.mkdir(parents=True, exist_ok=True)
    bank = {"vocabulary": {}, "env": {}}
    train_styles, eval_styles = VARIANTS[:3], VARIANTS
    n = 240 if args.pilot else 1600
    limit = 32 if args.pilot else 128

    def source(phase, split, count, marker):
        if base is not None:
            return take(load(base / phase / f"{split}.npz"), count, SEED + marker)
        original_phase = "friction" if phase == "friction" else "composition"
        return single_world(generate(original_phase, split, count, DATA_SEED + 1700 + marker))

    # Keep the mixed in-distribution settings in separate files for transparent provenance.
    train_ids = []
    for phase in ("friction", "composition"):
        part = source(phase, "train", n, 0 if phase == "friction" else 10)
        train_ids.extend(save_dataset(output, "train_" + phase, part, bank, train_styles, has_future_video=True).tolist())
    ordinary = source("friction", "validation", limit, 20)
    save_dataset(output, "validation", ordinary, bank, train_styles, has_future_video=True)
    composition = source("composition", "composition", limit, 122)
    for index, split in enumerate(SPLITS):
        if split in FRICTION_SPLITS:
            part = source("friction", split, limit, 24 + index)
        elif split == "composition":
            part = composition
        elif split == "stiction":
            part = make_stiction(composition) if base is None else source("composition", split, limit, 82)
        else:
            initial = source("friction", "id", limit, 100 + index)
            part, coeff = law_world(initial, split, SEED + 100 + index)
        save_dataset(output, split, part, bank, eval_styles,
                     novel=split if split in NOVEL else None,
                     coefficient=coeff if split in NOVEL else None,
                     has_future_video=split == "id")
    manifest = {"seed": SEED, "pilot": args.pilot, "variants": list(eval_styles),
                "train_variants": list(train_styles), "train_ids": sorted(set(train_ids)),
                "texts": list(bank["vocabulary"]), "numeric_names": NUM_NAMES,
                "novel_laws_present_in_student_linguistic_training": ["quadratic"],
                "strict_student_holdouts": ["spatial", "threshold"]}
    (output / "language.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base", type=Path, help="Directory containing V16 friction and composition data directories")
    cli.add_argument("--pilot", action="store_true")
    build(cli.parse_args())
