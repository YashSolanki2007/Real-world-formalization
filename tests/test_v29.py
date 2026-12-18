from collections import Counter
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from v28.plant import Motor,draw
from v29.design import cases,SEEDS,SINGLE,probes,ATOMS,feature
from v29.requests import parse,context
from v29.control import roll,motor
from v29.evaluate import Library,step
from v29.runtime import check
from v29.subsets import best

def test_balance_and_independence():
    book=[]
    for seed in SEEDS:
        stream=list(cases(seed,"stream"))
        for k in range(50):
            assert sorted(c.names[0] for c in stream[k*10:k*10+10])==sorted(SINGLE)
        for phase in ("stream","offline","retention","novel","damage","audit"):
            book.extend(cases(seed,phase))
    assert len(book)==len({c.key for c in book})==2322
    assert len({c.initial for c in book})==len(book)

def test_motor_equivalence():
    original=Motor(Path("results/v28_h200/motors.npz"))
    for seed in SEEDS:
        for name in ("spring","impact"):
            c=draw(name,seed,2)
            x,y=c.q[0],c.v[0]
            expected=original.command(c,np.array(c.q),np.array(c.v))[0]
            assert motor(name,seed)(x,y,c.goal[0])==pytest.approx(expected,abs=1.e-10)

def test_grammar():
    assert parse("V1 + NV0")==("V1","NV0")
    for raw in ["V1 + V1","__import__('os')","V-1","V1+V2+V3+V4","V1\nX1","X7","3*V1"]:
        assert not parse(raw)

def test_measurement_and_control_separation():
    c=next(x for x in cases(17,"pilot") if x.names==("damping",))
    before=probes(c)
    assert check(c,("V1",)) and not check(c,("X1",))
    assert not check(c,("V1",),(-1.,))
    assert roll(c,check(c,("V1",)))["success"]
    np.testing.assert_array_equal(probes(c)[1],before[1])
    other=replace(c,initial=(1.5,.7,.1,.4,1.,.6))
    assert context(c)==context(other)
    assert str(c.gains[0]) not in context(c)

def test_library_stays_frozen_without_teacher():
    lib=Library()
    for c in cases(17,"offline"):
        r=step(c,"J",lib,dict(memory={},local={c.key:("X1",)}))
        assert not r["teacher"] and not lib.events

def test_escalation_then_reuse():
    lib=Library()
    for i,c in enumerate(x for x in cases(17,"stream") if x.names==("damping",)):
        r=step(c,"J",lib,dict(memory={},local={c.key:()},teacher={c.key:("V1",)}))
        assert r["teacher"]==(i==0)
    assert len(lib.events)==1

def test_no_cross_unit_reuse():
    lib=Library()
    lib.atoms["Nm","V1"]=1
    c=next(x for x in cases(17,"pilot") if x.names==("damping",))
    assert not lib.retrieve(c,"J",{})

def test_oracle_and_limits():
    for c in cases(17,"pilot"):
        assert roll(c,oracle=True)["success"]
        assert roll(c,(("V4",22.),))["peak"]<=32
        assert roll(c,())==roll(c)

def test_exhaustive_compose():
    c=next(x for x in cases(29,"offline") if x.names==("spring","damping"))
    fit=best(c,("V1","X1","V2"))
    assert set(dict(fit))=={"V1","X1"}
    assert roll(c,fit)["success"]
