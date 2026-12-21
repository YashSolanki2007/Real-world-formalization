"""Online transfer to two additional tasks and separate robustness diagnostics."""

import json
import sys

from .run import ROOT, TASKS, Frozen, play, scene


def apply_shift(env, method):
    m = env.sim.model
    if method == "compliance":
        ids = [
            j
            for j, n in enumerate(m.geom_names)
            if n and "finger" in n and "pad_collision" in n
        ]
        assert len(ids) == 2
        m.geom_priority[ids] = 2
        m.geom_solref[ids, 0] = 0.05
    elif method == "damping":
        ids = [
            m.jnt_dofadr[j]
            for j, n in enumerate(m.joint_names)
            if n and "middle_level" in n
        ]
        assert len(ids) == 1
        m.dof_damping[ids] *= 6


def run(name, stage):
    net = Frozen(name)
    prefix = f"{name}-{stage}"
    path = ROOT / (prefix + ".jsonl")
    saved = (
        {r["tag"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    book = json.loads((ROOT / "fits.json").read_text())

    def trial(data, init, case, key, method):
        if f"{prefix}-{case}-{init}-{key}-{method}" in saved:
            return
        rule = book["library"][key]["search"]["rule"] if method == "calibrated" else {}
        r = play(
            net,
            data,
            init,
            case,
            key,
            method,
            rule,
            stage,
            prefix,
            book if method == "blind" else None,
        )
        print(r["tag"], r["ok"], r.get("selected"), r["initial"][:8])
        with path.open("a") as f:
            print(json.dumps(r), file=f)

    if stage == "transfer":
        for case, spec in enumerate([("libero_object", 3), ("libero_goal", 2)], 4):
            data = scene(*spec)
            for init, key in enumerate(["A", "B", "C", "D", "factory"], 4):
                for method in ["none", "blind"] + (
                    ["calibrated"] if key != "factory" else []
                ):
                    trial(data, init, case, key, method)
            data[0].close()
    elif stage in ("check0", "check1"):
        # A fresh matched test. Rotate settings so that every task sees every
        # shift once, each at a different starting state, including controls.
        from .identify import FAULTS

        assert set(FAULTS) == set(["factory", *"ABCD"])
        for case in range(int(stage[-1]), 4, 2):
            data = scene(*TASKS[case])
            for init in range(10, 16):
                key = ["A", "B", "C", "D", "factory", "unseen"][(case + init - 10) % 6]
                methods = ["none", "blind"]
                if key in "ABCD":
                    methods.append("calibrated")
                for method in methods:
                    trial(data, init, case, key, method)
            data[0].close()
    elif stage == "stress":
        for case, spec in enumerate(TASKS):
            for method in ["original", ["delay", "dim", "compliance", "damping"][case]]:
                data = scene(*spec)
                apply_shift(data[0], method)
                for init in (4, 5, 6):
                    trial(data, init, case, "factory", method)
                data[0].close()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    run(*sys.argv[1:])
