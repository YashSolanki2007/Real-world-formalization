"""Independent checks for wiring, correspondence, physical trajectories and baselines."""

import numpy as np
import torch

from v15.physics import DT, G
from .compiler import Interaction, compile_program, formalize, numeric_route
from .model import Dynamics, Wiring
from .scenes import MULTI_SEED, batch_circuits, multi, physical_rollout


def compiler():
    edges = (
        Interaction("spring", 0, 1, 3.0), Interaction("spring", 1, 2, 4.0),
        Interaction("friction", 1, -1, 0.25), Interaction("external", 0, -1, 2.5, -1),
    )
    masses = (1.25, 2.75, 3.5)
    bare = formalize(masses, edges)
    renamed = formalize(masses, edges, ("orange", "quartz", "umber"), decorate=True)
    compiled = compile_program(*bare)
    assert compiled == compile_program(*renamed) == numeric_route(masses, edges)
    composed = compile_program(bare[0] + "\nCOMPOSE(edge0, edge1)", bare[1])
    assert len(composed.links) == 8
    assert composed == numeric_route(masses, edges, compose=((0, 1),))
    assert len(compiled.edges) == 6
    conditional = compile_program(bare[0] + "\nCONDITION(edge0, unless, edge1)", bare[1])
    assert len(conditional.edges) == 4

    for addition in ("AFFECTS(edge0, bad.motion)", "RELATION(edge1, direction, forward)",
                     "PROPERTY(body0, mass, NaN)", "COMPOSE(edge0, missing)"):
        try:
            compile_program(bare[0] + "\n" + addition, bare[1])
        except (ValueError, KeyError):
            continue
        raise AssertionError(f"Compiler accepted {addition}")


def simulator():
    mass = np.array([[[2.0, 2.0]]])
    initial = np.array([[[0.0, -1.0], [0.5, 1.0]]])
    force = np.ones((1, 2, 20)) * 3.0
    edges, vals, *_ = batch_circuits(mass, [[()]])
    trajectory = physical_rollout(initial, force, mass, edges, vals)
    t = DT * np.arange(1, 21)
    np.testing.assert_allclose(trajectory[0, 0, 0, :, 0], -t + .75*t**2, atol=1e-6)
    np.testing.assert_allclose(trajectory[0, 0, 0, :, 1], -1 + 1.5*t, atol=1e-6)
    links = (Interaction("spring", 0, 1, 3.0), Interaction("drag", 0, 1, 1.25))
    edges, vals, *_ = batch_circuits(mass, [[links]])
    trajectory = physical_rollout(initial, force * 0, mass, edges, vals)
    np.testing.assert_allclose(trajectory[0, 0, :, :, 1].sum(axis=0), 0, atol=1e-6)
    initial *= 0
    links = (Interaction("friction", 0, -1, .3), Interaction("external", 0, -1, 5.5))
    edges, vals, *_ = batch_circuits(mass, [[links]])
    stationary = physical_rollout(initial, force * 0, mass, edges, vals)
    np.testing.assert_allclose(stationary, 0)
    move = physical_rollout(initial, force, mass, edges, vals)
    np.testing.assert_allclose(move[0, 0, 0, -1, 1], (8.5 - .3 * 2 * G) / 2, atol=1e-6)


def counterfactual():
    for split in ("rewire", "redirect_force", "redirect_friction"):
        data = multi(split, 10, MULTI_SEED + 123)
        np.testing.assert_array_equal(data.mass[:, 0], data.mass[:, 1])
        np.testing.assert_array_equal(data.original_edge[:, 0, :, 0], data.original_edge[:, 1, :, 0])
        np.testing.assert_array_equal(data.original_values[:, 0], data.original_values[:, 1])
        assert np.mean(abs(data.future[:, 0] - data.future[:, 1])) > .001
    assert multi("chain8", 4, MULTI_SEED + 100).mask.sum() == 32


def equivalence():
    torch.manual_seed(17)
    formal = Dynamics("H").eval()
    numeric = Dynamics("J").eval()
    numeric.load_state_dict(formal.state_dict())
    data = multi("rewire", 4, MULTI_SEED + 121)
    arrays = (data.mass, data.edge, data.values, data.coupling, data.mask)
    wiring = Wiring(*(torch.from_numpy(x).long() if i == 1 else torch.from_numpy(x)
                      for i, x in enumerate(arrays)))
    images = torch.from_numpy(data.images).float() / 255
    actions = torch.from_numpy(data.actions)
    with torch.inference_mode():
        h = formal(images, actions, wiring)[0]
        j = numeric(images, actions, wiring)[0]
        assert torch.equal(h, j)
        before = Dynamics("A").eval()
        prior = before(images, actions, wiring)[0]
        assert torch.equal(prior[:, 0], prior[:, 1])


if __name__ == "__main__":
    compiler()
    simulator()
    counterfactual()
    equivalence()
    print("Compiler, two-body physics, relational counterfactuals, and exact H/J routing checks passed.")
