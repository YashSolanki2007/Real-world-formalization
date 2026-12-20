import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from v33.arena import ROOT, SEEDS, arm, cases
from v33.combine import combinations, joined
from v33.control import Plan, episode, expert
from v33.library import compile_plan
from v33.logic import observe, packet, parse, program, suite
from v33.named import decode, named
from v33.probe import measure
from v33.replay import replay, replies
from v33.study import route


def trials():
    return [json.loads(line) for line in (ROOT / "trials.jsonl").read_text().splitlines()]


def test_no_parameter_leak():
    for c in cases("dev", 1):
        alt = replace(c, key="secret", mass=1.0, friction=0.01)
        s = observe(c)
        assert s == observe(alt)
        assert program(s) == c.task
        for f in (named, packet):
            assert f(s) == f(observe(alt))
            assert c.key not in str(f(s))
        assert compile_plan(s, program(s), {}) == compile_plan(observe(alt), program(s), {})


def test_bounded_actions():
    assert parse("H S W") == ("stack", "W")
    assert parse("A T N") == (None, None)
    assert parse("PE N; run") == (None, None)
    assert decode("place_high weight") == ("stack", "W")
    assert decode("arc none trailing") == (None, None)


def test_scene_disjoint():
    targets = list(suite())
    assert len({c.key for c in targets}) == len(targets) == 420
    assert all(c.width < 0.019 or c.width > 0.026 for c in targets)
    for seed in SEEDS:
        for group in ("random", "train"):
            demos = json.loads((ROOT / f"{group}{seed}.json").read_text())
            assert all(r["label"]["skill"] != "stack" for r in demos)
            assert [r["index"] for r in demos if "index" in r] == list(range(500))
            with np.load(ROOT / f"{group}{seed}.npz") as traces:
                assert len(traces.files) == 500
                assert traces["0"].shape[1] == 15


def test_controls_and_probes():
    for c in list(suite())[:7]:
        a = arm(c)
        assert a.m.nu == 9
        result = episode(c, expert(c), True)
        assert result["contacts"] > 0
        if c.task == "slide":
            assert result["coast"] > 0.018
            assert abs(measure(c, "D")["mu"] - c.friction) < 0.04
        if c.task == "carry":
            assert abs(measure(c, "W")["mass"] - c.mass) < 0.01
            assert result["lift"] > 0.06
        assert episode(c, expert(c))["final"] == pytest.approx(result["final"], abs=1e-8)


def test_replay_and_accounting():
    rows = trials()
    reference = json.loads((ROOT / "reference.json").read_text())
    effort = json.loads((ROOT / "effort.json").read_text())
    for c, r, ref in zip(suite(), rows, reference):
        assert r["case"] == ref["case"] == asdict(c)
        m = r["methods"]
        assert m["known"]["ok"] == ref["result"]["ok"]
        for name in ("strict", "mpc", "firm", "train_500", "random_500"):
            assert m[name]["probe_ticks"] == 0
        if c.key in effort:
            for name in ("calibrated", "strict", "firm"):
                assert m[name]["ok"] == effort[c.key][name]["ok"]
        for k in ("hybrid", "reuse", "menu_hybrid", "menu_reuse"):
            assert m[k] == m["calibrated"]
    assert len(rows) == len(reference) == 420
    for named_mode in (False, True):
        decisions = route(named_mode)
        assert sum(not v["hit"] for v in decisions.values()) == 42


def test_frozen_predictions():
    rows = trials()
    for i in [0, 1, 2, 3, 4, 5, 6, 212]:
        c = list(suite())[i]
        for name in ("random_25", "firm_tap", "mpc", "menu_q27", "pooled"):
            r = rows[i]["methods"][name]
            if r["plan"]:
                actual = episode(c, Plan(**r["plan"]), mpc=name == "mpc")
                assert actual["ok"] == r["ok"]
                assert actual["final"] == pytest.approx(r["final"], abs=1e-8)


def test_continuous_pair():
    row = joined(next(combinations()))
    saved = json.loads((ROOT / "joined.json").read_text())
    assert len(saved) == 60
    for m, r in row["methods"].items():
        assert saved[0]["methods"][m]["ok"] == r["ok"]
        if r["ok"]:
            assert r["first"]["coast"] > 0.018
            assert r["second"]["lift"] > 0.06
            assert r["second"]["absolute_error"] < 0.016


def test_edits_are_written_only_on_success():
    rows = trials()
    small, large = replies(rows)
    saved = json.loads((ROOT / "repairs.json").read_text())
    for p in saved:
        events = replay(rows, p, small, large)
        assert events == saved[p]
        for e in events:
            if e["saved"]:
                assert e["ok"] and not e["first"] and e["saved"] in e["edits"]
            if e["prior"]:
                assert not e["calls"]


def test_stress_pairing():
    from v33.noise import conditions, run_one
    from v33.stress import fresh

    stress = json.loads((ROOT / "stress.json").read_text())
    reflex = json.loads((ROOT / "reflex.json").read_text())
    noise = json.loads((ROOT / "noise.json").read_text())
    assert len(stress) == len(list(fresh())) == 480
    assert len(reflex) == 360
    assert len(noise) == len(list(conditions())) == 180
    index = {(r["case"]["key"], r["pad_friction"], r["mass_scale"]): r for r in stress}
    assert len(index) == len(stress)
    assert not {r["key"] for r in noise}.intersection({r["key"] for r in reflex})
    for r in reflex:
        v = index[r["key"], r["mu"], r["load"]]
        assert v["methods"]["firm"]["ok"] == r["methods"]["firm"]["ok"]
    first = run_one(next(conditions()))
    for m in first["methods"]:
        assert first["methods"][m]["ok"] == noise[0]["methods"][m]["ok"]
        assert first["methods"][m]["impulse"] == pytest.approx(noise[0]["methods"][m]["impulse"])
