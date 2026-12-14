import json

import numpy as np
import pytest

from v27.followup import alternatives, inputs
from v27.physics import execute, queried_fields
from v27.plant import FAMILIES, Motor, fit, make_case, measured_outcome, step
from v27.study import decision, replay, second


@pytest.mark.parametrize("family", FAMILIES)
def test_dimension_checked_forward_and_inverse_match_independent_nominal_plant(family):
    scenario = make_case(family, np.random.default_rng(398), 17, 3)
    measured = scenario.physical
    answers = execute(scenario, measured, 4.5)
    ideal = answers["ideal_action"]["value"]
    expected = measured_outcome(family, measured, 4.5, {})
    assert answers["predicted"]["value"] == pytest.approx(expected)
    assert measured_outcome(family, measured, ideal, {}) == pytest.approx(scenario.goal)
    assert answers["predicted"]["status"] == "PHYSICALLY_ESTIMATED"
    assert answers["predicted"]["dependencies"]
    assert any(x["status"] == "UNKNOWN" and x["value"] is None for x in answers.values())


def test_physics_edit_changes_prediction_without_changing_simulator():
    scenario = make_case("block", np.random.default_rng(558), 17, 4)
    p = scenario.physical
    _, start = step(scenario, p, 3.5)
    base = execute(scenario, p, 3.5)["predicted"]["value"]
    wrong = execute(scenario, p, 3.5, "wrong")["predicted"]["value"]
    missing = execute(scenario, p, 3.5, "missing")["predicted"]["value"]
    numeric = execute(scenario, p, 3.5, "numeric")["predicted"]["value"]
    assert len({base, wrong, missing, numeric}) == 4
    assert step(scenario, p, 3.5)[1] == start


def test_information_interventions_share_underlying_observations():
    c = make_case("arm", np.random.default_rng(432), 43, 4)
    raw = queried_fields(c, c.physical, 2.0, "C")
    ir = queried_fields(c, c.physical, 2.0, "D")
    assert all(raw["observations"][k] == item["value"] for k, item in ir["MEASURED"].items())
    assert raw["observations"]["goal"] == ir["COMMANDED"]["local_objective"]["value"]
    assert "environment" not in queried_fields(c, c.physical, 2.0, "I")
    assert all("disturbance" not in view for view in (raw,ir))
    assert ir["COMMANDED"]["shoulder_torque"]["unit"] == "N*m"


def test_prior_discrepancy_and_post_re_evaluation_are_separate(tmp_path):
    model=tmp_path/"motor.npz"
    fit(model)
    motor=Motor(model)
    c=make_case("spring",np.random.default_rng(914),43,4)
    new, observed=replay(c,motor)
    first_action=motor.action(new,new.physical)
    item=dict(case=vars(new),memory=observed,original=first_action)
    requests=second([item],{new.name+"/D":{"reply":{"decision":"correct","value":first_action+.3}}})
    by_key={q["key"].split("/")[1]:q["messages"][1]["content"] for q in requests}
    assert "observed_past_experience" in by_key["F"]
    assert "observed_past_experience" not in by_key["E"]
    assert "POST_CORRECTION_EVALUATION" in by_key["E"]
    assert observed["observed_minus_modeled"]==pytest.approx(c.hidden["disturbance"]/c.physical["mass"],abs=1e-5)
    assert motor.sha==Motor(model).sha


def test_validation_rejects_mismatched_units_and_bounds_valid_action():
    case=make_case("arm",np.random.default_rng(36),29,2)
    invalid=decision({"decision":"correct","value":3.1,"unit":"rad/s^2"},case,8.)
    assert invalid["action"]==8. and not invalid["valid"]
    valid=decision({"decision":"correct","value":1e6,"unit":"N*m"},case,8.)
    assert valid["valid"] and valid["bounded"] and valid["action"]==45.


def test_followup_options_are_matched_across_information_groups():
    case=make_case("block",np.random.default_rng(43),29,4)
    row=dict(case=vars(case),memory={"observed_minus_modeled":.15},original=3.)
    req,meta=inputs([row])
    assert len(req)==5
    expected=alternatives(case,3.,row["memory"])
    assert meta[case.name]==expected
    records={r["key"].split("/")[1]:json.loads(r["messages"][1]["content"]) for r in req}
    a=records["raw_choice"]
    e=records["grounded_choice"]
    j=records["wrong_choice"]
    assert a["original_option"]==e["original_option"]==j["original_option"]
    assert all(a["options"][k]["command"]==e["options"][k]["command"]==j["options"][k]["command"] for k in expected)
    assert any(e["options"][k]["predicted_outcome"]!=j["options"][k]["predicted_outcome"] for k in expected)
