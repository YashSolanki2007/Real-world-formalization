import re

import numpy as np
import pytest

from v25.physics import PhysicsError
from v28.correction import Compiler,identity,pattern
from v28.physics import prediction
from v28.plant import FAMILIES, NOMINAL, draw, evolve
from v28.study import describe,symbols


@pytest.mark.parametrize("family",FAMILIES)
def test_complete_executable_blueprint_matches_sliding_tick_of_independent_plant(family):
    case=draw(family,17,4)
    q=np.asarray(case.q)
    v=np.asarray(case.v)
    u=np.arange(len(v),dtype=float)+3.
    actual=evolve(case,case.physics,q,v,0.,u,refined=False)[1]
    estimated=prediction(case,case.physics,q,v,0.,u,"complete")
    np.testing.assert_allclose(actual,estimated,atol=1e-9)


def test_incline_blueprint_can_be_edited_without_changing_the_plant():
    case=draw("block",43,0)
    q,v,u=np.asarray(case.q),np.asarray(case.v),np.asarray([4.])
    stale=prediction(case,case.physics,q,v,0.,u,"stale")
    updated=prediction(case,case.physics,q,v,0.,u,"complete")
    assert not np.allclose(stale,updated)
    np.testing.assert_allclose(evolve(case,case.physics,q,v,0.,u)[1],updated)


def test_block_static_contact_and_restart():
    case=draw("block",17,0,profile="nominal")
    q,v=np.array([0.]),np.array([0.])
    p=NOMINAL["block"]
    assert evolve(case,p,q,v,0.,np.array([3.]))[1][0]==0.
    assert evolve(case,p,q,v,0.,np.array([7.]))[1][0]>0.
    assert evolve(case,p,q,v,0.,np.array([-7.]))[1][0]<0.
    _,slow=evolve(case,p,q,np.array([.005]),0.,np.array([0.]))
    assert slow[0]==0.


def test_arm_internal_integrator_stays_finite_through_bounded_high_torque():
    case=draw("arm",17,4)
    q,v=np.asarray(case.q),np.asarray(case.v)
    for _ in range(80):
        q,v=evolve(case,case.physics,q,v,0.,np.array([52.,-52.]))
    assert np.isfinite(q).all() and np.isfinite(v).all()


def test_rejects_outcome_as_command_and_undeclared_outputs():
    c=draw("block",17,0)
    keys=symbols(c,"E")
    grammar=pattern(keys,"N",1)
    assert re.fullmatch(grammar,"u0 ADD grade_force - nominal_resistance0 + mass*target_a0")
    assert not re.fullmatch(grammar,"u0 SET target_a0")
    for bad in ("u0 SET target_a0","u1 ADD grade_force","u0 ADD ground_truth", "u0 SET __import__('os')"):
        with pytest.raises(PhysicsError):
            Compiler(bad,keys,"N",1)
    assert Compiler(identity(1),keys,"N",1)({"u0":7.}).tolist()==[7.]


def test_coupled_command_composition_and_conditional():
    c=draw("arm",17,0)
    keys=symbols(c,"E")
    p=Compiler("u0 IF v0 < goal0 THEN SET m00*target_a0 + m01*target_a1 + modeled_load0; "
               "u1 SET m01*target_a0 + m11*target_a1 + modeled_load1",keys,"N*m",2)
    values=dict(v0=0.,goal0=2.,u0=14.,m00=2.,m01=1.,m11=1.,target_a0=.5,target_a1=.2,
                modeled_load0=3.,modeled_load1=.5)
    np.testing.assert_allclose(p(values),[4.2,1.2])


def test_matched_observations_and_no_answer_in_grounded_payload():
    c=draw("block",17,4)
    q,v=np.asarray(c.q),np.asarray(c.v)
    a=describe(c,q,v,0.,[2.],"R",None)
    b=describe(c,q,v,0.,[2.],"E",None)
    s=describe(c,q,v,0.,[2.],"K",None)
    assert a["measured"]==b["measured"]==s["measured"]
    assert "executed_physics" not in a
    assert "ideal_action" not in str(b)
    assert b["executed_physics"]["predicted0"]["status"]=="APPROXIMATELY_ESTIMATED"
    assert s["blueprint_assigned_parameters"]["angle"]==0.
