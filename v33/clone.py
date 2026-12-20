"""Plan-level behavior cloning on nested prefixes of successful demonstrations."""

import json
from collections import Counter
from functools import lru_cache

import numpy as np

from .arena import ROOT
from .control import Plan
from .logic import Scene

BUDGETS = (0, 5, 25, 100, 500)


def features(s):
    return np.array(
        [
            s.x,
            s.y,
            5 * s.half_width,
            3 * s.path_length,
            float(s.track == "pivot"),
            float(s.track == "straight"),
            s.pivot_distance * 3,
            s.clearance / 0.06,
            s.terminal_support / 0.044,
            float(s.keep_grip),
            s.coast_min / 0.018,
        ]
    )


@lru_cache(None)
def dataset(split, seed):
    rows = json.loads((ROOT / f"{split}{seed}.json").read_text())
    labels = [r for r in rows if "index" in r]
    return np.array([features(Scene(**r["scene"])) for r in labels]), [
        Plan(**r["label"]) for r in labels
    ]


def clone(s, split, seed, budget):
    if not budget:
        return Plan("push", 0.35, 0.001, 0.15, 0.0)
    X, Y = dataset(split, seed)
    dist = np.linalg.norm(X[:budget] - features(s), axis=1)
    neighbors = np.argsort(dist)[:5]
    votes = Counter()
    for i in neighbors:
        votes[Y[i].skill] += 1 / (dist[i] + 0.001)
    k = votes.most_common(1)[0][0]
    ix = [i for i in neighbors if Y[i].skill == k]
    values = np.array([[Y[i].speed, Y[i].squeeze, Y[i].arc] for i in ix])
    speed, squeeze, arc = np.average(values, weights=1 / (dist[ix] + 0.001), axis=0)
    return Plan(k, float(speed), float(squeeze), float(arc), 0.0)
