import hashlib

import numpy as np
import pytest

from v34.archive import rows
from v34.discover import TERMS, adjust, fit, measurements, packets, parse
from v34.identify import ROOT, servo
from v34.memory import retrieve
from v34.metrics import MODELS, expand, read, report


def test_restricted_dsl():
    for txt in (
        "[]",
        "{}",
        "[null]",
        '["x()"]',
        '["y", "z", "x", "prev_z"]',
        '["x", "eval(secret)"]',
    ):
        assert parse(txt) == []
    assert {TERMS[i] for i in parse('["prev_x - x", "z*z"]')} == {"prev_x-x", "z*z"}


def test_proposal_audit():
    msg = read("messages.json")
    assert msg == packets()
    digest = hashlib.sha256((ROOT / "messages.json").read_bytes()).hexdigest()
    for name in ["qwen4", "qwen27"]:
        receipt = read(name + ".json")
        assert receipt["sha256"] == digest
        assert set(receipt["answers"]) == set(msg)
    assert len(TERMS) == 36


def test_fit_stability_and_heldout():
    bank = read("fits.json")["library"]
    for source in ["probes.json", "clean_probes.json"]:
        data, _ = measurements(read(source))
        for k in "ABCD":
            rule, rms = fit(*data[k, 0], range(len(TERMS)))
            assert rule == pytest.approx(bank[k]["search"]["rule"], abs=1e-5)
            assert rms == pytest.approx(bank[k]["search"]["validation"], abs=2e-5)
            X, y = data[k, 1]
            predicted = np.sum(X * np.array([rule.get(t, 0) for t in TERMS]), axis=1)
            assert np.sqrt(np.mean((predicted - y) ** 2)) == pytest.approx(
                bank[k]["search"]["heldout"], abs=2e-5
            )


def test_bounded_compensation():
    last = np.zeros(7)
    for u in np.random.default_rng(34).uniform(-1, 1, (60, 7)):
        for k, opts in read("fits.json")["library"].items():
            v = adjust(u, last, opts["search"]["rule"])
            assert np.all(abs(v) <= 1)
            np.testing.assert_array_equal(v[1:], u[1:])
            assert np.all(abs(servo(v, last, k)) <= 1)
        last = u.copy()


def test_offline_memory():
    archive = read("fits.json")
    for r in read("memory.json"):
        name, scores = retrieve(
            r["observations"], archive["library"], np.array(archive["fir"])
        )
        assert name == r["selected"]
        assert scores == pytest.approx(r["scores"])


def test_completeness_and_pairing():
    data = list(rows())
    assert len(data) == len({r["tag"] for r in data}) == 370
    summary, scores = report(data)
    assert summary == read("summary.json")
    assert len(scores) == 2 * (12 + 9 + 12 + 10 + 24)
    for model in MODELS:
        assert summary[model]["runs"] == 185
        for level, n in [("transfer", 8), ("check", 16)]:
            assert summary[model][level]["blind"]["n"] == n
    with pytest.raises(AssertionError):
        expand(
            [{**data[0], "initial": "wrong"}, *data[1:]], read("fits.json")["library"]
        )


def test_traces_and_online_diagnosis():
    data = list(rows())
    bank = read("fits.json")
    with np.load(ROOT / "traces.npz") as traces:
        assert set(traces.files) == {r["tag"] for r in data}
        for r in data:
            a = traces[r["tag"]]
            assert a.ndim == 2 and a.shape[1] == 21 and np.isfinite(a).all()
            assert len(a) <= r["ticks"] <= 220
            assert np.max(abs(a[:, 4:18])) <= 1
            if r["method"] != "blind":
                continue
            other = traces[r["tag"].removesuffix("blind") + "none"]
            np.testing.assert_allclose(other[:24], a[:24], atol=1.0e-8)
            obs = [(x[11:18], x[18] - x[0]) for x in a[:24]]
            selected, scores = retrieve(obs, bank["library"], np.array(bank["fir"]))
            assert selected == r["selected"]
            assert scores == pytest.approx(r["scores"])


def test_threshold_replay_matches_ungated_rollouts():
    from v34.gating import sweep

    data = list(rows())
    summary, _ = report(data)
    for r in sweep(data):
        if r["threshold"] != 0:
            continue
        g = summary[r["model"]][r["set"]]
        assert r["known_ok"] == g["blind"]["success"]
        assert r["healthy_active"] == g["false_activations"]
        assert r["novel_ok"] == g["unseen"]["success"]
