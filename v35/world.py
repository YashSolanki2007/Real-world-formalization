"""The plant and the experiment schedule. Only the simulator sees the fault."""

from pathlib import Path

import numpy as np

ROOT = Path("results/v35")
TASKS = [
    ("libero_object", 0),
    ("libero_object", 7),
    ("libero_spatial", 2),
    ("libero_goal", 0),
    ("libero_object", 3),
    ("libero_goal", 2),
]
FAULTS = [
    "healthy",
    "A",
    "B",
    "C",
    "D",
    "step",
    "deadband",
    "saturation",
    "backlash",
    "hysteresis",
    "compound",
    "switch",
]
ARMS = ["smolvla", "pi05", "v34", "no_lm", "no_memory", "full"]


def schedule():
    rng = np.random.default_rng(3501)
    entries = []
    for cycle in range(7):
        # Each 12-start block visits all settings. Each cycle visits each task per setting.
        for block in range(6):
            for f in rng.permutation(12).tolist():
                case = (block + f + cycle) % 6
                seq = len(entries)
                entries.append(
                    dict(
                        id=seq,
                        case=case,
                        cycle=cycle,
                        init=16 + (11 * f + cycle + case * 3) % 28,
                        seed=350000 + seq * 250,
                        fault=FAULTS[f],
                        gain=float(rng.choice([0.90, 0.95, 1.0, 1.05, 1.10])),
                    )
                )
    return entries


class Plant:
    def __init__(self, spec):
        self.kind = spec["fault"]
        self.gain = spec["gain"]
        self.prev = 0.0
        self.play = 0.0
        self.latch = 0.0

    def apply(self, cmd, t):
        x, y, z = cmd[:3]
        self.play = np.clip(self.play, y - 0.17, y + 0.17)
        if abs(y) > 0.22:
            self.latch = np.sign(y)
        delta = {
            "healthy": 0.0,
            "A": 0.63 * y,
            "B": -0.75 * z * z,
            "C": 0.48 * (self.prev - x),
            "D": -0.48 * y + 0.52 * z * z + 0.31 * (self.prev - x),
            "step": 0.35 * np.sign(y) * (abs(y) > 0.15),
            "deadband": 0.95 * np.sign(y) * max(0.0, abs(y) - 0.23),
            "saturation": 1.25 * np.clip(y, -0.21, 0.21),
            "backlash": 0.82 * self.play,
            "hysteresis": 0.26 * self.latch,
            "compound": -0.32 * np.sign(y) * (abs(y) > 0.20) + 0.56 * z * z,
            "switch": (0.63 * y if t < 60 else -0.75 * z * z),
        }[self.kind]
        self.prev = x
        out = cmd.copy()
        out[0] = np.clip(x + self.gain * delta, -1.0, 1.0)
        return out


if __name__ == "__main__":
    import json

    (ROOT / "schedule.json").write_text(json.dumps(schedule(), indent=1))
