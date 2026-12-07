"""Reproducible, disjoint demonstrations generated in memory."""
from dataclasses import dataclass
from itertools import chain
import multiprocessing as mp

import numpy as np

from .environment import dynamic_observation, fingerprint, layout_from_seed, static_observation
from .formal import Interpreter, expert
from .strategy import COLORS, EDIT_PAIRS, HOLDOUT, TASKS, TRAIN, parse, tokens

CONTEXT = 56
START = 7
STRATEGY_SEMANTICS = {key: parse(value.dsl()) for key, value in TASKS.items()}


def compact(strategy):
    words = []
    for quantity in sorted(strategy.goals, key=lambda q: q.color.value):
        words.append("G_" + quantity.color.value + "_" + str(quantity.count or "ALL"))
    words.extend("A_" + color.value for color in strategy.avoid)
    words.extend("O_" + str(i) + "_" + color.value for i, color in enumerate(strategy.order))
    words.extend(name for name, value in (
        ("RESTRICTED", strategy.restricted), ("NEAREST", strategy.nearest),
        ("DISTANCE", strategy.minimize), ("NO_COLLISION", strategy.collision_free),
    ) if value)
    return words


def prompt(strategy, kind, alternate=False):
    if kind == "A":
        return compact(strategy)
    if kind == "B":
        sentences = strategy.natural().lower().split(".")
        return tokens(". ".join(reversed(sentences[:-1])) + "." if alternate else strategy.natural().lower())
    clauses = strategy.dsl(reorder=alternate).split(" ; ")
    return tokens(" ; ".join(reversed(clauses)) if alternate else strategy.dsl())


# Fit representation dictionaries on training strategies only.
VOCABULARIES = {}
for kind in ("A", "B", "C"):
    words = set(chain.from_iterable(prompt(strategy, kind) for strategy in TRAIN.values()))
    if kind == "A":
        # The compact baseline shares the same factorized fields across colors and counts.
        for color in COLORS:
            for quantity in ("ALL", 1, 2, 3):
                words.update((f"G_{color.value}", f"N_{quantity}"))
        words = {word for word in words if not word.startswith("G_") or word.count("_") == 1}
    VOCABULARIES[kind] = {word: index + 2 for index, word in enumerate(sorted(words))}
VOCAB_SIZE = max(map(len, VOCABULARIES.values())) + 2


def encode(strategy, kind, alternate=False):
    kind = kind if kind in ("A", "B") else "C"
    words = prompt(strategy, kind, alternate)
    if kind == "A":
        factored = []
        for word in words:
            if word.startswith("G_"):
                _, color, count = word.split("_")
                factored.extend(("G_" + color, "N_" + count))
            else:
                factored.append(word)
        words = factored
    if len(words) > CONTEXT:
        raise ValueError(f"Strategy has {len(words)} tokens with context={CONTEXT}")
    values = np.zeros(CONTEXT, dtype=np.uint8)
    values[:len(words)] = [VOCABULARIES[kind].get(word, 1) for word in words]
    return values


@dataclass
class Episode:
    key: str
    seed: int
    layout: object
    states: list
    actions: list


@dataclass
class Pair:
    key: str
    original: Episode
    edited: Episode


def scenario(seed, key, mode="layout", paired=None):
    size = 10 if mode == "larger" else 8
    rng = np.random.default_rng(seed)
    for _ in range(500):
        layout = layout_from_seed(int(rng.integers(2**62)), size, mode in ("longer", "layout_ood"))
        interpreter = Interpreter(layout, STRATEGY_SEMANTICS[key])
        result = expert(interpreter, rng)
        if not result or (mode == "longer" and len(result[1]) < 56):
            continue
        episode = Episode(key, seed, layout, *result)
        if paired is None:
            return episode
        other = expert(Interpreter(layout, STRATEGY_SEMANTICS[paired]), rng)
        if other:
            return Pair("", episode, Episode(paired, seed, layout, *other))
    raise RuntimeError(f"No feasible layout for {seed=} {key=} {mode=} {paired=}")


def arrays(episode):
    layout, states, actions = episode.layout, episode.states, episode.actions
    context = Interpreter(layout, STRATEGY_SEMANTICS[episode.key])
    grid, scalar = zip(*(dynamic_observation(layout, state) for state in states))
    grid, scalar = np.stack(grid), np.stack(scalar)
    probabilities, groups, invalid, _ = zip(*(context.reference(state) for state in states[:-1]))
    horizon = len(actions)
    return {
        "grid": grid[:-1], "prev_grid": grid[np.maximum(0, np.arange(horizon) - 1)],
        "scalar": scalar[:-1], "prev_scalar": scalar[np.maximum(0, np.arange(horizon) - 1)],
        "initial": np.full(horizon, scalar[0, 0], dtype=np.uint8),
        "terrain": np.repeat(static_observation(layout)[None, :], horizon, axis=0),
        "action": np.array(actions, dtype=np.uint8), "previous": np.array([START, *actions[:-1]], dtype=np.uint8),
        "next_grid": grid[1:], "next_scalar": scalar[1:],
        "reference": np.stack(probabilities).astype(np.float16), "groups": np.stack(groups),
        "invalid": np.stack(invalid), "task": np.full(horizon, list(TASKS).index(episode.key), dtype=np.uint8),
    }


def generate_chunk(args):
    offset, length, domain, seed = args
    result, examples = [], []
    cases = tuple(TRAIN)
    sequence = np.random.SeedSequence([seed, domain, offset]).generate_state(length, dtype=np.uint64)
    for i, raw_seed in enumerate(sequence):
        key = cases[(i + offset) % len(cases)]
        episode = scenario(int(raw_seed), key)
        row = arrays(episode)
        row["episode"] = np.full(len(episode.actions), i + offset, dtype=np.int32)
        result.append(row)
        examples.append(fingerprint(episode.layout))
    return combine(result), examples


def combine(data):
    return {key: np.concatenate([row[key] for row in data]) for key in data[0]}


def train_data(n, domain, seed=856074, workers=1):
    args = [(offset, min(100, n - offset), domain, seed) for offset in range(0, n, 100)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            value = pool.map(generate_chunk, args)
    else:
        value = list(map(generate_chunk, args))
    return combine([data for data, _ in value]), [fp for _, fps in value for fp in fps]


def evaluation_splits(n, pairs, seed=94621, seen=()):
    used = set(seen)
    buckets = {}

    def fresh(stream, offset, key, mode, paired=None):
        for attempt in range(200):
            raw_seed = int(np.random.SeedSequence([seed, stream, offset, attempt]).generate_state(
                1, dtype=np.uint64)[0])
            case = scenario(raw_seed, key, mode, paired)
            episode = case.original if paired is not None else case
            fp = fingerprint(episode.layout)
            if fp not in used:
                used.add(fp)
                return case
        raise RuntimeError("Could not create disjoint layout")

    fit, unseen = tuple(TRAIN), tuple(HOLDOUT)
    hard = tuple(key for key in TRAIN if key.startswith("all") or key.startswith("three"))
    for stream, (mode, tasks) in enumerate((
            ("iid", fit), ("layout", fit), ("composition", unseen), ("longer", hard), ("larger", fit)), start=31):
        episodes = []
        for i in range(n):
            # OOD layouts deliberately use thicker obstacle configurations at fixed grid size.
            episodes.append(fresh(stream, i, tasks[i % len(tasks)], "layout_ood" if mode == "layout" else mode))
        buckets[mode] = episodes
    editing = {}
    for i, (label, (original, edited)) in enumerate(EDIT_PAIRS.items()):
        editing[label] = [fresh(55 + i, j, original, "layout", edited) for j in range(pairs)]
    return buckets, editing
