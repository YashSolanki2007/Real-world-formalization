"""Fixed-physics and domain randomized demonstrations and known-physics check."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from .arena import ROOT, SEEDS, cases
from .control import episode, expert
from .logic import observe, suite


def sample(c):
    p = expert(c)
    return dict(
        case=asdict(c), scene=asdict(observe(c)), label=asdict(p), result=episode(c, p, True)
    )


def collect(pool, split, seq, limit):
    records = []
    traces = []
    for item in pool.map(sample, seq, chunksize=5):
        trace = item["result"].pop("trace")
        if item["result"]["ok"] or split == "reference":
            traces.append(np.asarray(trace, dtype=np.float32))
            item["index"] = len(traces) - 1
        records.append(item)
        if len(traces) == limit:
            break
    assert len(traces) == limit, (split, len(traces))
    (ROOT / (split + ".json")).write_text(json.dumps(records))
    np.savez_compressed(ROOT / (split + ".npz"), **{str(i): t for i, t in enumerate(traces)})
    print(split, limit, len(records), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(6) as pool:
        collect(pool, "reference", list(suite()), len(list(suite())))
        for split in ("train", "random"):
            for seed in SEEDS:
                collect(pool, split + str(seed), list(cases(split, 95, seed)), 500)
