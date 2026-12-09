"""Analytical and representational checks for the experiment's measurement apparatus."""

import numpy as np

from .data import COMP_HELD, COMP_TRAIN, DATA_SEED, encode_programs, generate
from .formal import to_graph
from .physics import G, constant_step, render, rollout


def physics():
    def step(x, v, f, m, mu, dt=0.05):
        return np.array(constant_step(*map(np.asarray, (x, v, f, m, mu)), dt))
    np.testing.assert_allclose(step(2, 1, 4, 2, 0), (2 + 0.05 + .0025, 1.1))
    np.testing.assert_allclose(step(0, 0, G * .32, 1, .30), (0, 0))
    np.testing.assert_allclose(step(0, 0, 4, 1, .30), (0.5 * (4 - .3 * G) * .05**2, (4 - .3 * G) * .05))
    np.testing.assert_allclose(step(0, 0.05, 0, 1, .30), (0.05**2 / (2 * .3 * G), 0))
    stop_time = .10 / (8 + .3 * G)
    remaining = .05 - stop_time
    expected_v = (-8 + .3 * G) * remaining
    expected_x = .5 * .10 * stop_time + .5 * expected_v * remaining
    np.testing.assert_allclose(step(0, .10, -8, 1, .30), (expected_x, expected_v))
    np.testing.assert_allclose(step(0, -.10, 8, 1, .30), (-expected_x, -expected_v))
    states = rollout(np.array([[0.0]]), np.array([[2.0]]), np.zeros((1, 1, 20)),
                     np.ones((1, 1)), np.array([[[0., 1., 0., 0., 0.]]]))
    np.testing.assert_allclose(states[0, 0, -1], (2 * (1 - np.exp(-1)), 2 * np.exp(-1)), rtol=.004)
    visible = render(np.array([[1000., -1000., 10000., -10000.]]), np.random.default_rng(17))
    assert (visible.max(axis=(-1, -2)) > 150).all()


def syntax():
    text = """
    ENTITY(block, rigid_body)
    ENTITY(surface, plane)
    PROPERTY(block, mass, 2.0)
    INTERACTION(friction, block, surface)
    PROPERTY(friction, coefficient, 0.3)
    AFFECTS(friction, block.velocity)
    RELATION(friction, direction, opposite_velocity)
    CONDITION(block.velocity != 0)
    """
    graph = to_graph(text)
    assert graph == to_graph("\n".join(reversed(text.splitlines())))
    assert sum(node.number is not None for node in graph.nodes) == 3
    for invalid in ("PROPERTY(block, mass, 3)", "ENTITY(block rigid_body)",
                    "ENTITY(block, body) PROPERTY(block, mass, 1e999)",
                    "ENTITY(block, body) ENTITY(block, plane)", "CONDITION(x = y)"):
        try:
            to_graph(invalid)
        except ValueError:
            continue
        raise AssertionError(f"Parser accepted {invalid}")


def datasets():
    sets = {part: generate("friction", part, 24, DATA_SEED + i)
            for i, part in enumerate(("train", "mu_inside", "mu_outside", "mass_inside",
                                      "mass_outside", "force_inside", "force_outside"))}
    train = sets["train"]
    for test, physical_index in (("mu_inside", 1), ("mu_outside", 1),
                                 ("mass_inside", 0), ("mass_outside", 0)):
        assert not np.intersect1d(train.numerical[..., physical_index],
                                  sets[test].numerical[..., physical_index]).size
    for test in ("force_inside", "force_outside"):
        assert not np.intersect1d(train.actions, sets[test].actions).size
    assert len(set(np.concatenate([data.family for data in sets.values()]))) == len(sets) * 24
    assert train.images.shape == (24, 4, 64, 64)
    assert train.future.shape == (24, 5, 20, 2)
    assert np.any(train.future[:, 0] != train.future[:, 1])
    assert set(COMP_TRAIN).isdisjoint(COMP_HELD)
    for part in ("train", "composition", "relation"):
        data = generate("composition", part, 24, DATA_SEED + 500)
        encode_programs(data.programs)
        if part == "relation":
            np.testing.assert_allclose(abs(data.numerical[:, 0, 4]), abs(data.numerical[:, 1, 4]))
            assert np.all(data.numerical[:, 0, 4] == -data.numerical[:, 1, 4])


if __name__ == "__main__":
    physics()
    syntax()
    datasets()
    print("Analytical physics, syntax, visibility, grouping, and holdout checks passed.")
