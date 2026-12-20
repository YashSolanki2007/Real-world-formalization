"""Replay per-stream bounded edits potentially proposed by each language model."""

import hashlib
import json
from collections import Counter

from .logic import ROOT, observe, suite
from .repair import requests, signature


def replies(rows):
    source = ROOT / "messages-repair.json"
    expected = requests(rows)
    assert expected == json.loads(source.read_text())
    for size in (4, 27):
        record = json.loads((ROOT / f"qwen{size}-repair.json").read_text())
        assert record["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert expected.keys() == record["answers"].keys()
        yield {k: v["raw"].strip().lower() for k, v in record["answers"].items()}


def replay(rows, policy, small, large):
    memory = {}
    tried = set()
    events = []
    for c, r in zip(suite(), rows):
        s = observe(c)
        key = signature(c)
        methods = r["methods"]
        skill = methods["strict"]["plan"]["skill"]

        def candidate(action):
            # Each edit modifies exactly one active parameter. An edit to
            # an unused parameter is identical to the nominal rollout.
            if action == "grip" and skill in ("lift", "carry", "stack"):
                return "calibrated"
            if action == "tap" and skill == "slide":
                return "calibrated"
            if action == "curve" and skill == "door":
                return "share_door"
            return "strict"

        active = memory.get(key)
        first = methods[candidate(active)]
        event = dict(
            key=c.key,
            prior=active,
            first=first["ok"],
            ok=first["ok"],
            calls=[],
            edits=[],
            saved=None,
            probe_ticks=first["probe_ticks"],
        )
        if not first["ok"] and key not in tried:
            tried.add(key)
            hand = "tap" if s.coast_min else "curve" if s.track == "pivot" else "grip"
            paths = {
                "rules": [hand],
                "4B": ["4B"],
                "27B": ["27B"],
                "cascade": ["4B", "27B"],
                "search": ["tap", "grip", "curve"],
            }
            for op in paths[policy]:
                action = op
                if op in ("4B", "27B"):
                    event["calls"].append(op)
                    action = (small if op == "4B" else large)[c.key]
                if action not in ("tap", "grip", "curve") or action in event["edits"]:
                    continue
                event["edits"].append(action)
                event["probe_ticks"] += {"tap": 78, "grip": 59, "curve": 0}[action]
                if methods[candidate(action)]["ok"]:
                    memory[key] = event["saved"] = action
                    event["ok"] = True
                    break
        events.append(event)
    return events


def main():
    rows = [json.loads(line) for line in (ROOT / "trials.jsonl").read_text().splitlines()]
    small, large = replies(rows)
    data = {}
    for p in ("rules", "4B", "27B", "cascade", "search"):
        ev = data[p] = replay(rows, p, small, large)
        print(
            p,
            sum(e["first"] for e in ev),
            sum(e["ok"] for e in ev),
            sum(e["saved"] is not None for e in ev),
            sum(len(e["edits"]) for e in ev),
            Counter(c for e in ev for c in e["calls"]),
        )
    (ROOT / "repairs.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
