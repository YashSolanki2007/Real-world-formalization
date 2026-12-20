"""Public scene description, bounded program grammar and model interface."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass

from .arena import ROOT, SEEDS, cases

N = 10


@dataclass(frozen=True)
class Scene:
    x: float
    y: float
    half_width: float
    path_length: float
    track: str
    pivot_distance: float
    clearance: float
    terminal_support: float
    keep_grip: bool
    coast_min: float


def observe(c):
    track = {"drawer": "straight", "door": "pivot"}.get(c.task, "none")
    return Scene(
        c.x,
        c.y,
        c.width,
        c.distance,
        track,
        c.radius if track == "pivot" else 0.0,
        0.06 if c.task in ("stack", "carry") else 0.0,
        0.044 if c.task == "stack" else 0.0,
        c.task == "lift",
        0.018 if c.task == "slide" else 0.0,
    )


def program(s):
    if s.keep_grip:
        return "lift"
    if s.clearance:
        return "stack" if s.terminal_support else "carry"
    if s.coast_min:
        return "slide"
    return {"straight": "drawer", "pivot": "door", "none": "push"}[s.track]


def probe_type(s):
    if s.coast_min:
        return "D"
    if s.keep_grip or s.clearance:
        return "W"
    return "N"


def suite():
    for split, rig in [("test", 0), ("transfer", 3)]:
        for seed in SEEDS:
            yield from cases(split, N, seed, rig)


def packet(s):
    scene = asdict(s)
    for k, v in scene.items():
        if isinstance(v, float):
            scene[k] = round(v, 5)
    return [
        dict(
            role="system",
            content="""Choose a feasible minimum-complexity robot program and the optional diagnostic most relevant to an unknown physical parameter. All distances in metres. Reply with exactly three uppercase letters separated by spaces.
First letter selects contact motion
P = surface contact until target and brake
F = accelerate with early separation and free motion
H = pinch and raise vertically
R = move along a linear rail
A = trace an arc around a pivot
Second letter selects continuation
E = end motion (retain any pinch)
T = transport horizontally, lower onto the original flat surface and release
S = transport horizontally, lower onto an elevated support and release
Third letter selects one optional measurement
D = deceleration after a tap to compute release speed
W = wrist load during test pinch to choose holding force
N = no probe when visible geometry and continuous contact suffice
Path length is vertical if the target must stay gripped, otherwise horizontal along the specified track or +x. Clearance is required above the surface during transport. coast_min is minimum distance with no hand contact. A positive terminal_support is the support height at destination. The object starts at rest.""",
        ),
        dict(role="user", content=json.dumps(scene, sort_keys=True)),
    ]


GRAMMAR = {
    "PE": "push",
    "FE": "slide",
    "HE": "lift",
    "HT": "carry",
    "HS": "stack",
    "RE": "drawer",
    "AE": "door",
}


def parse(raw):
    code = re.sub(r"\s", "", raw.upper())
    if len(code) != 3 or code[-1] not in "DWN" or code[:2] not in GRAMMAR:
        return (None, None)
    return GRAMMAR[code[:2]], code[-1]


def verified(s, choice):
    skill, diag = choice
    return skill == program(s) and diag == probe_type(s)


def messages():
    return {c.key: packet(observe(c)) for c in suite()}


def read_models(named=False):
    from .named import decode, named_messages

    tag = "-named" if named else ""
    decoder = decode if named else parse
    f = ROOT / f"messages{tag}.json"
    expected = named_messages() if named else messages()
    assert json.loads(f.read_text()) == expected
    for size in (4, 27):
        data = json.loads((ROOT / f"qwen{size}{tag}.json").read_text())
        assert data["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
        assert data["answers"].keys() == expected.keys()
        yield {k: decoder(v["raw"]) for k, v in data["answers"].items()}


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "messages.json").write_text(json.dumps(messages(), indent=1))
