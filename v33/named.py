"""Post-pilot interface comparison with explicit legal choices. No new observations."""

import json

from .logic import ROOT, observe, packet, suite

ACTIONS = dict(
    brake="push",
    launch="slide",
    raise_hold="lift",
    place_flat="carry",
    rail="drawer",
    arc="door",
    place_high="stack",
)
MEASURES = dict(none="N", drag="D", weight="W")


def named(s):
    return [
        dict(
            role="system",
            content="You plan robot motions. Respond with only one action name followed by one sensor name. Lowercase. Separate the two words with a space.",
        ),
        dict(
            role="user",
            content="""Choose the simplest feasible way to reach the goal. Choose a measurement only if needed to set release speed or holding force.
Action menu
brake = stay in surface contact until the target, brake
launch = accelerate then separate for free travel
raise_hold = pinch and lift vertically, stay gripped
place_flat = pinch, lift over the surface, transport, release on the table
place_high = pinch, lift over the surface, transport, release on elevated support
rail = follow straight track
arc = follow pivot
Sensor menu
none = visible geometry suffices with continuous contact
drag = tap to estimate deceleration for free travel
weight = test pinch to measure load for holding force
Lengths in metres. Positive clearance requires raising the object for transport. coast_min is minimum free travel. terminal_support is support height above the table. Travel is horizontal except for a goal that stays gripped.
Scene
"""
            + packet(s)[1]["content"]
            + "\nAnswer with two words from the menus.",
        ),
    ]


def decode(raw):
    words = raw.strip().lower().split()
    if len(words) != 2 or words[0] not in ACTIONS or words[1] not in MEASURES:
        return None, None
    return ACTIONS[words[0]], MEASURES[words[1]]


def named_messages():
    return {c.key: named(observe(c)) for c in suite()}


if __name__ == "__main__":
    (ROOT / "messages-named.json").write_text(json.dumps(named_messages(), indent=1))
