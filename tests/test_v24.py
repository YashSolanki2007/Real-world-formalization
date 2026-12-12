import math

import numpy as np
import pytest

from v24.dsl import Conditional, ProgramError, Skill, compile_program
from v24.geometry import MOVE, STAND, TURN, command, relative


def test_typed_binding_sequence_and_loop():
    code = compile_program("let target = A; Sequence(Move(target, PREDICT), Repeat(2, Stand(0.5)))", {"A"})
    assert code == (Skill("Move", "A"), Skill("Stand", .5), Skill("Stand", .5))
    program = compile_program("If(IsStanding(), Move(A,-0.4), Stand(1))", {"A"})
    assert isinstance(program[0], Conditional) and program[0].yes[0].speed == -.4


@pytest.mark.parametrize("program", (
    "Move(0.5)", "Turn(181)", "Turn(A)", "Repeat(1.5, Stand(1))", "Repeat(12,Repeat(12, Stand(1)))",
    "If(A,Stand(1),Stand(2))", "Move(__import__('os'))", "Jump(A)", "let a = 0; let a = 1; Stand(a)",
))
def test_rejects_undefined_effects_and_bad_parameters(program):
    with pytest.raises(ProgramError):
        compile_program(program, {"A"})


def test_physical_interfaces_honor_numerical_edits():
    err = relative(np.array([[0., 0., math.pi/2]]), np.array([[0., 1., math.pi]]))
    np.testing.assert_allclose(err, [[1., 0., math.pi/2]], atol=1e-6)
    skill = np.array([MOVE, MOVE, TURN, STAND])
    goal = np.array([[1.2,0.,0.],[-1.2,0.,0.],[0.,0.,.7],[0.,0.,0.]])
    output = command(goal, skill, np.array([.4,-.4,0.,0.]))
    np.testing.assert_allclose(output[:, 0], [.4,-.4,0.,0.])
    assert output[2,2] > 0. and output[3,2] == 0.
    learned = command(goal, skill, np.array([.4,-.4,0.,0.]), np.ones((4,2)))
    np.testing.assert_equal(output[:,0], learned[:,0])


def test_native_joint_actuation_physics():
    pytest.importorskip("mujoco_playground")
    from v24.native import Simulator
    sim = Simulator()
    data = sim.new(17, 0.)
    data2 = sim.new(17, 0.)
    assert sim.model.nu == 12
    np.testing.assert_array_equal(data.qpos, data2.qpos)
    for _ in range(24):
        sim.step(data, np.zeros(12))
        sim.step(data2, np.tile([0., .8, -.4], 4))
    assert not np.allclose(data.qpos[7:], data2.qpos[7:])
    assert sim.sense(data, np.zeros(12)).proprio.shape == (45,)
