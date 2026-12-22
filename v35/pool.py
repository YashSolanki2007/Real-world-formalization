"""Share a frozen model across pending shards on workers that pass the camera test."""

import os
import sys
import time

from .eval import ROOT, main


def run(group):
    arms = {
        "pi05": ["pi05"],
        "base": ["smolvla", "v34"],
        "adapt": ["no_memory", "full"],
        "simple": ["no_lm"],
    }[group]
    start = time.monotonic()
    done = 0
    net = None
    pending = [(arm, i) for i in range(12) for arm in arms]
    offset = int(os.getenv("SLURM_ARRAY_TASK_ID", 0)) % len(pending)
    skip = set(os.getenv("V35_BUSY", "").split(","))
    for arm, i in pending[offset:] + pending[:offset]:
        if done >= 5 or time.monotonic() - start > 1200:
            break
        tag = f"{arm}-{i:02d}"
        if tag in skip:
            continue
        lock = ROOT / f".active-{tag}"
        try:
            lock.mkdir()
        except FileExistsError:
            continue
        try:
            p = ROOT / (tag + ".jsonl")
            if p.exists() and len(p.read_text().splitlines()) == 42:
                continue
            print("claim", tag, flush=True)
            net = main(arm, i, net)
            done += 1
        finally:
            lock.rmdir()


if __name__ == "__main__":
    run(sys.argv[1])
