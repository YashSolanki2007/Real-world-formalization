"""Matched physical evaluation. Simulator outcomes are memoized only within one case."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

from .arena import ROOT
from .clone import BUDGETS, clone
from .control import episode, expert
from .library import DEFAULT, compile_plan
from .logic import observe, probe_type, program, read_models, suite, verified
from .probe import measure


def physical_key(p):
    # Only parameters actually read by that script can change its trajectory.
    return (
        p.skill,
        p.speed if p.skill == "slide" else None,
        p.squeeze if p.skill in ("lift", "carry", "stack") else None,
        p.arc if p.skill == "door" else None,
        p.height if p.skill == "stack" else None,
    )


def evaluate(args):
    c, bank, variants = args
    s = observe(c)
    k = program(s)
    d = probe_type(s)
    seed = int(c.key.split("-")[1])
    out = {}
    probes = {}
    cache = {}

    def add(name, p, mode="N", mpc=False):
        if p is None:
            out[name] = dict(ok=False, plan=None, mode="N", ticks=0, probe_ticks=0)
            return
        key = (physical_key(p), mpc)
        if key not in cache:
            cache[key] = episode(c, p, mpc=mpc)
        out[name] = dict(**cache[key], plan=asdict(p), mode=mode, probe_ticks=probes[mode]["ticks"])

    def run(name, choice, coeff=DEFAULT, mpc=False, firm=False):
        skill, mode = choice
        if not skill:
            add(name, None)
            return
        if mode not in probes:
            probes[mode] = measure(c, mode)
        p = compile_plan(s, skill, probes[mode], coeff)
        if firm:
            p = replace(p, squeeze=0.0035)
        add(name, p, mode, mpc)

    run("strict", (k, "N"))
    run("firm", (k, "N"), firm=True)
    run("mpc", (k, "N"), mpc=True)
    run("calibrated", (k, d))
    run("firm_tap", (k, "D" if d == "D" else "N"), firm=True)
    add("known", expert(c))
    for family in bank:
        run("share_" + family, (k, d), {**DEFAULT, family: bank[family]})
    run("pooled", (k, d), bank)
    for split in ("train", "random"):
        for b in BUDGETS:
            add(f"{split}_{b}", clone(s, split, seed, b))
    for name, choice in variants.items():
        run(name, choice)
    return dict(case=asdict(c), probes=probes, methods=out)


def route(named=False):
    small, large = read_models(named)
    choices = {}
    memory = {}
    for c in suite():
        s = observe(c)
        context = c.key.split("-")[:2]
        signature = tuple(
            context
            + [s.track, s.keep_grip, bool(s.coast_min), bool(s.clearance), bool(s.terminal_support)]
        )
        a, b = small[c.key], large[c.key]
        hybrid = a if verified(s, a) else b if verified(s, b) else (program(s), probe_type(s))
        choices[c.key] = dict(
            q4=a,
            q27=b,
            hybrid=hybrid,
            reuse=memory.get(signature, hybrid),
            teacher=not verified(s, a),
            fallback=not verified(s, a) and not verified(s, b),
            hit=signature in memory,
        )
        memory[signature] = hybrid
    return choices


def run():
    bank = json.loads((ROOT / "bank.json").read_text())
    choices = route()
    menu = route(True)
    for key in choices:
        choices[key].update({"menu_" + k: v for k, v in menu[key].items()})
    (ROOT / "decisions.json").write_text(json.dumps(choices, indent=1))
    jobs = [
        (
            c,
            bank,
            {
                k: choices[c.key][k]
                for k in (
                    "q4",
                    "q27",
                    "hybrid",
                    "reuse",
                    "menu_q4",
                    "menu_q27",
                    "menu_hybrid",
                    "menu_reuse",
                )
            },
        )
        for c in suite()
    ]
    with ProcessPoolExecutor(7) as pool:
        with (ROOT / "trials.jsonl").open("w") as f:
            for i, row in enumerate(pool.map(evaluate, jobs)):
                print(json.dumps(row), file=f)
                if i % 50 == 0:
                    print(i, flush=True)


if __name__ == "__main__":
    run()
