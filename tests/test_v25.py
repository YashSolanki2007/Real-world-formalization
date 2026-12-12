import numpy as np
import pytest

from v25.blueprints import EDITS, TRAIN, build, evaluate
from v25.physics import PhysicsError, Program


def test_exact_approximate_and_unknown_are_different_execution_paths():
    law=Program("""INPUT mass[kg]
INPUT velocity[m/s]:2
EXACT momentum[kg*m/s]:2 = mass * velocity
EXACT energy[kg*m^2/s^2] = .5 * mass * norm(velocity)^2
APPROXIMATE corrected[m/s]:2 = velocity + ?
UNKNOWN slip[m/s] = ?
""")
    inputs={"mass":np.array([2.,4.]),"velocity":np.array([[3.,4.],[0.,2.]])}
    r=law(inputs,{"momentum":100*np.ones((2,2)),"corrected":np.ones((2,2)),"slip":np.array([.2,.6])})
    np.testing.assert_equal(r["momentum"],[[6.,8.],[0.,8.]])
    np.testing.assert_equal(r["energy"],[25.,8.])
    np.testing.assert_equal(r["corrected"],[[4.,5.],[1.,3.]])
    np.testing.assert_equal(r["slip"],[.2,.6])


def test_dependency_order_units_matrix_and_comparison():
    law=Program("""INPUT x[m]:2
INPUT transform[1]:2x2
EXACT after[m] = select(norm(x) > norm(rotated), x[0], rotated[0])
EXACT rotated[m]:2 = matvec(transform,x)
""")
    assert law.dependencies["after"]==["rotated","x"]
    x={"x":np.array([[1.,4.]]),"transform":np.array([[[0.,1.],[1.,0.]]])}
    np.testing.assert_equal(law(x)["after"],[4.])


@pytest.mark.parametrize("tail",("EXACT bad[s] = x+1","EXACT bad[m] = other\nEXACT other[m] = bad",
                                "APPROXIMATE bad[m] = x","EXACT bad[m] = __import__(x)",
                                "UNKNOWN bad[m] = x","EXACT bad[m] = x**2"))
def test_rejects_invalid_or_unsafe_expressions(tail):
    with pytest.raises(PhysicsError):
        Program("INPUT x[m]\n"+tail)


def test_edits_are_independent_and_only_familiar_slots_enter_network():
    recipes=build()
    raw=np.ones((2,19),np.float32)
    act=np.zeros((2,7,12),np.float32)
    base=evaluate(recipes["base"],raw,act)
    assert base.shape==(2,7,7,4)
    assert set(TRAIN).isdisjoint(EDITS)
    assert np.all(evaluate(recipes["removed"],raw,act)[...,4,1]==0)
    assert not np.array_equal(base,evaluate(recipes["structural"],raw,act))
    np.testing.assert_allclose(base,evaluate(recipes["unfamiliar"],raw,act))
    assert np.all(raw==1) and np.all(act==0)


def test_jax_compilation_and_differentiation():
    jax=pytest.importorskip("jax")
    import jax.numpy as jnp
    model=Program("INPUT x[m/s]\nEXACT sum[m/s] = x * 2\n")
    f=jax.jit(lambda x:model({"x":x},lib=jnp)["sum"].sum())
    np.testing.assert_equal(np.asarray(jax.grad(f)(jnp.ones(3))),[2.,2.,2.])
