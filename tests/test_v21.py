from dataclasses import replace
from pathlib import Path
import hashlib

import pytest
import torch

from v21.dsl import ProgramError, compile_program
from v21.environment import Arena, fixture
from v21.models import COMMAND_DIM, SkillNetwork
from v21.perception import Perception, PerceptionError
from v21.rollout import roll
from v21.runtime import Machine
from v21.tasks import evaluate, suite


def test_parse_and_types():
    b, p = compile_program("let target = Nearest(Filter(Objects(),Red)); PickUp(target)")
    assert b.op == "bind" and b.type == "Object" and p.type == "Task"
    assert compile_program("EXECUTE(PREDICT(Navigate,ApproachPose(Select(Red))))")[-1].op == "EXECUTE"
    for bad in ("PickUp(ZoneA)", "PickUp(Red) more", "PickUp(__import__('os'))",
                "RepeatUntil(True,PickUp(Red),100)", "Sequence(PickUp(Red),Red)"):
        with pytest.raises(ProgramError):
            compile_program(bad)


def test_grounding_and_freshness():
    scene, _ = fixture(77)
    red = Machine(compile_program("PickUp(Red)"))
    blue = Machine(compile_program("PickUp(Blue)"))
    a, b = red.tick(scene), blue.tick(scene)
    assert a.target != b.target and Perception(scene).object_color(a.target) == "Red"
    new = replace(scene, version=1, objects=tuple(replace(obj, position=(2., 1.)) if obj.id == a.target else obj
                                                  for obj in scene.objects))
    assert red.tick(new).goal != a.goal
    assert red.tick(new) is None and red.status == "PerceptionError"
    with pytest.raises(PerceptionError):
        Perception(scene, current_version=2)
    missing = replace(scene, visible=())
    with pytest.raises(PerceptionError):
        Perception(missing).object(a.target)


def test_ambiguity_fails():
    scene, _ = fixture(2, colors=("Red", "Red", "Blue"))
    machine = Machine(compile_program("PickUp(Red)"))
    assert machine.tick(scene) is None and machine.status == "GroundingError"


def test_motor_dynamics_and_failed_grasp():
    scene, d = fixture(2, positions=[(-2., .5), (2.5, .8), (.3, .5), (1.5, .5)])
    env = Arena([(scene, d)])
    start = env.positions.clone()
    action = torch.tensor([[0., 0., 0., 0., 1.]])
    for _ in range(15):
        env.step(action)
    assert env.held.item() == -1 and env.state[0, -1] > .9
    assert torch.equal(start, env.positions)
    first = env.state[0, :2].clone()
    env.step(torch.tensor([[1., 0., 0., 0., 0.]]))
    amount = (first-env.state[0, :2]).norm().item()
    assert .0 < amount < .08


def test_complete_physical_sequences_and_oracle():
    rows = {c.name: c for c in suite(17)}
    cases = [rows[key] for key in ("red", "red_a", "deep_nested", "two_place", "repeat_reds", "swap")]
    machines = [Machine(compile_program(c.program)) for c in cases]
    _, final, _, receipt, _, _ = roll(machines, [c.fixture for c in cases])
    assert all(evaluate(c, s)["success"] for c, s in zip(cases, final)), [(m.status, m.error) for m in machines]
    assert receipt["predictions"] < receipt["control_ticks"]
    assert any(event[1] == "transition:Carry" for event in machines[1].events)
    assert not evaluate(cases[0], replace(final[0], held=(final[0].held + 1) % 4))["success"]


def test_neural_inputs_and_hash(tmp_path):
    model = SkillNetwork(COMMAND_DIM, 16)
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    before = hashlib.sha256(path.read_bytes()).digest()
    rows = {c.name: c for c in suite(43)}
    case = rows["red"]
    with torch.inference_mode():
        roll([Machine(compile_program(case.program), budget=15)], [case.fixture], executor=model, budget=15)
    assert model.net[0].in_features == 8 + 5 + 5
    assert before == hashlib.sha256(path.read_bytes()).digest()
