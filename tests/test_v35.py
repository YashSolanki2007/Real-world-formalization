import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from v35.language import proposals, sequence
from v35.learn import initial, prompt, search, unpack
from v35.probe import commands
from v35.solver import Controller, error, read, split
from v35.verify import audit
from v35.world import FAULTS, ROOT, schedule


def test_design_and_calibration():
    plan = schedule()
    assert read("schedule") == plan
    assert Counter((s["case"], s["fault"]) for s in plan) == {
        (c, f): 7 for c in range(6) for f in FAULTS
    }
    assert len(set(s["seed"] for s in plan)) == 504
    assert len(set((s["case"], s["fault"], s["init"]) for s in plan)) == 504
    data = np.load(ROOT / "probes.npz")["probes"]
    assert data.shape == (504, 160, 4) and np.isfinite(data).all()
    for s, p in zip(plan, data):
        for j, seq in enumerate(split(p)):
            np.testing.assert_allclose(
                commands(s["seed"] + j, len(seq))[:, :3], seq[:, :3], atol=2e-15, rtol=0
            )


def test_grammar_and_state():
    for q in [
        "1/0",
        "x**3",
        "x.__class__",
        "unknown",
        "sin(y)",
        "x[2]",
        "import sys",
        "lambda x:x",
        "y + 1.2",
        "x+open(x)",
        "x+" * 60 + "x",
    ]:
        assert proposals(json.dumps([q])) == []
    assert not proposals('["y", "x", "z", "x"]')
    term = "where(gt(abs(y), k), sign(y), s)"
    d, _ = unpack(np.zeros((5, 4)))
    d["y"] = np.array([0.05, 0.4, 0.03, -0.3, 0.03])
    np.testing.assert_array_equal(sequence(term, d, 0.2), [0, 1, 1, -1, -1])
    assert proposals(json.dumps([term])) == [term]


def test_packet_provenance():
    data = np.load(ROOT / "probes.npz")["probes"]
    pre = read("preflight")
    for k, row in pre.items():
        screen, a, b, _ = split(data[int(k)])
        assert initial(screen)[0] == row["stage"]
    packets = read("messages")
    assert set(packets) == {
        k for k, r in pre.items() if "fit" in r and r["fit"]["val"] > 0.30
    }
    for k in list(packets)[::15]:
        _, a, b, _ = split(data[int(k)])
        fit = search(a, b)
        assert fit["val"] == pytest.approx(pre[k]["fit"]["val"])
        assert packets[k] == prompt(a, pre[k]["fit"])
    for size, suffix in [("4", ""), ("27", "27")]:
        receipt = read("qwen" + size + suffix)
        path = ROOT / ("messages" + suffix + ".json")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
        assert set(receipt["answers"]) == set(json.loads(path.read_text()))
    assert set(read("messages27")) == {
        k for k, v in read("fits4").items() if v["val"] > 0.30
    }


def test_training_heldout_and_memory():
    probes = np.load(ROOT / "probes.npz")["probes"]
    checks = [read("verify_simple"), read("verify_advanced")]
    pre = read("preflight")
    plan = read("plan")
    assert plan["no_lm"] == read("early")["no_lm"]
    for arm, rows in plan.items():
        assert len(rows) == 504
        bank = 0
        for i, r in enumerate(rows):
            assert i == r["id"] and r["bank"] == bank
            if arm == "no_lm":
                assert not r["queries"]
            if arm == "no_memory":
                assert r["from_id"] is None and bank == 0
            if r["stage"] == "reuse":
                j = r["from_id"]
                assert (
                    j < i
                    and rows[j]["audit"]["accept"]
                    and r["rule"] == rows[j]["rule"]
                )
                assert error(r["rule"], split(probes[i])[0]) < 0.33 and not r["queries"]
            if "audit" in r:
                candidate = r["candidate"]
                val = audit(
                    probes[i],
                    candidate,
                    checks[int(candidate != pre[str(i)]["fit"]["rule"])][str(i)],
                )
                assert val == pytest.approx(r["audit"])
                assert val["accept"] == bool(r["rule"])
                if arm != "no_memory" and r["rule"]:
                    bank += 1


def test_saturated_commands():
    rng = np.random.default_rng(35)
    for row in read("plan")["full"]:
        ctrl = Controller(row["rule"])
        for u in rng.uniform(-1, 1, (4, 7)):
            v = ctrl.action(u, [])
            assert np.isfinite(v).all() and np.max(abs(v)) <= 1.0
            np.testing.assert_array_equal(v[1:], u[1:])


def test_identical_fast_path():
    from v35.index import Index
    from v35.learn import BASE_RULES

    ix = Index()
    plan = read("plan")["full"]
    for i, p in enumerate(np.load(ROOT / "probes.npz")["probes"]):
        stage, j = ix.select(p[:24])
        r = plan[i]
        if stage == "known":
            assert r["rule"] == BASE_RULES[j]
        if stage == "reuse":
            assert r["from_id"] == j
        assert stage == (
            "probe" if r["stage"] in ("discovery", "abstain") else r["stage"]
        )
        if r["stage"] == "discovery":
            ix.add(i, r["rule"])


def test_causal_replay():
    from v35.plan import replay

    data = np.load(ROOT / "probes.npz")["probes"]
    p = read("plan")
    args = [
        read(x)
        for x in [
            "preflight",
            "messages",
            "fits27",
            "messages27",
            "verify_simple",
            "verify_advanced",
        ]
    ]
    for arm in p:
        rows = replay(arm, data, *args)
        for actual, expected in zip(rows, p[arm]):
            expected = expected.copy()
            if "audit" in expected:
                assert actual.pop("audit") == pytest.approx(
                    expected.pop("audit"), abs=1e-12
                )
            assert actual == expected


def test_scoring_and_starts():
    from v35.metrics import aggregate, tabulate, trials

    records = trials()
    p = read("plan")
    assert len(records) == 3024
    rows = tabulate(records, p)
    assert aggregate(rows, p) == read("summary")
    for i, s in enumerate(rows):
        if s["group"] == "healthy":
            assert not s["full_active"]
            assert (
                records["full", i]["trajectory"] == records["smolvla", i]["trajectory"]
            )
        for arm in ["no_lm", "no_memory"]:
            if p[arm][i]["rule"] == p["full"][i]["rule"]:
                assert records[arm, i]["trajectory"] == records["full", i]["trajectory"]
    records["pi05", 0]["initial"] = "changed"
    with pytest.raises(AssertionError):
        tabulate(records, p)


def test_raw_run_evidence():
    for line in (ROOT / "trial-inputs.sha256").read_text().splitlines():
        digest, f = line.split()
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == digest
