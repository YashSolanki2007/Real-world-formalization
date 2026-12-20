"""Choose a bounded edit after the first physical failure in each goal family."""

import json
from dataclasses import asdict

from .logic import ROOT, observe, suite


def signature(c):
    s = observe(c)
    return tuple(
        c.key.split("-")[:2]
        + [s.track, s.keep_grip, bool(s.coast_min), bool(s.clearance), bool(s.terminal_support)]
    )


def requests(rows):
    packets = {}
    seen = set()
    for c, r in zip(suite(), rows):
        assert c.key == r["case"]["key"]
        v = r["methods"]["strict"]
        key = signature(c)
        if v["ok"] or key in seen:
            continue
        seen.add(key)
        goal = asdict(observe(c))
        evidence = dict(
            goal=goal,
            program=v["plan"]["skill"],
            travel_x=v["final"][0] - c.x,
            travel_y=v["final"][1] - c.y,
            peak_rise=v["lift"],
            free_travel=v["coast"],
            contact_frames=v["contacts"],
            terminal_error=v["error"],
        )
        evidence = {k: round(w, 4) if isinstance(w, float) else w for k, w in evidence.items()}
        packets[c.key] = [
            dict(
                role="system",
                content="""Diagnose the failed robot action. Select one reusable physical correction. Return only the option name in lowercase.""",
            ),
            dict(
                role="user",
                content="""The robot used nominal mass, friction and visible geometry. The block began at rest. Distances in metres. Peak rise must exceed clearance. A positive coast_min requires free motion after release. Path length is travel along the track or horizontal distance on the table. Goal tolerance is 0.016 m.
Available edits
tap = measure ground deceleration before computing slide release speed
grip = weigh with a short pinch and adjust force to prevent slipping
curve = adjust wrist path curvature for a rotary mechanism
Failed trial
"""
                + json.dumps(evidence, sort_keys=True)
                + "\nBest edit (tap, grip or curve)?",
            ),
        ]
    return packets


def main():
    packets = requests(
        [json.loads(line) for line in (ROOT / "trials.jsonl").read_text().splitlines()]
    )
    print(len(packets))
    (ROOT / "messages-repair.json").write_text(json.dumps(packets, indent=1))


if __name__ == "__main__":
    main()
