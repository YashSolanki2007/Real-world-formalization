"""Chain two independently compiled programs in one live scene, without a reset."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

from .arena import ROOT, SEEDS, arm, cases
from .control import episode, expert
from .library import DEFAULT, compile_plan
from .logic import observe, program
from .probe import measure


def combinations():
    for seed in SEEDS:
        for c in cases("extra", 20, seed, 3):
            if c.task != "slide":
                continue
            # A second free body is placed beyond the intermediate goal.
            scene = replace(c, task="stack", distance=c.distance + 0.107)
            yield (scene, c)


def joined(pair):
    scene, first = pair
    bank = json.loads((ROOT / "bank.json").read_text())
    one, two = observe(first), observe(scene)
    tap = measure(scene, "D")
    load = measure(scene, "W")
    out = {}
    for name in ("known", "strict", "firm", "calibrated", "pooled", "firm_tap"):
        coeff = bank if name == "pooled" else DEFAULT
        p1 = compile_plan(one, program(one), tap if name not in ("strict", "firm") else {}, coeff)
        if name == "known":
            p1 = expert(first)
        # Keep the support in the world even while evaluating the first goal.
        world = arm(scene)
        r1 = episode(first, p1, world=world)
        r2 = None
        if r1["ok"]:
            x, y = r1["final"][:2]
            next_scene = replace(scene, x=x, y=y, distance=scene.x + scene.distance - x)
            goal = replace(two, x=x, y=y, path_length=next_scene.distance)
            p2 = compile_plan(
                goal, program(goal), load if name in ("calibrated", "pooled") else {}, coeff
            )
            if name in ("firm", "firm_tap"):
                p2 = replace(p2, squeeze=0.0035)
            if name == "known":
                p2 = expert(next_scene)
            r2 = episode(next_scene, p2, world=world, resume=True)
            # Test against the original target, including lateral drift.
            x0, y0 = scene.x + scene.distance, scene.y
            err = (
                (r2["final"][0] - x0) ** 2
                + (r2["final"][1] - y0) ** 2
                + (r2["final"][2] - 0.183) ** 2
            ) ** 0.5
            r2["ok"] = bool(
                r2["ok"]
                and err < 0.016
                and ((world.d.qpos[16] - x0) ** 2 + (world.d.qpos[17] - y0) ** 2) ** 0.5 < 0.015
            )
            r2["absolute_error"] = err
        out[name] = dict(first=r1, second=r2, ok=bool(r2 and r2["ok"]))
    return dict(scene=asdict(scene), first=asdict(first), methods=out)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(joined, combinations()))
    (ROOT / "joined.json").write_text(json.dumps(rows))
    for name in rows[0]["methods"]:
        print(
            name,
            sum(r["methods"][name]["first"]["ok"] for r in rows),
            sum(r["methods"][name]["ok"] for r in rows),
        )
