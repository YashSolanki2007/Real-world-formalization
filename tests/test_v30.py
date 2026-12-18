import math
import numpy as np
import pytest

from v29.control import motor as old
from v30.world import motor, Trial, schedule, SEEDS, forces, evidence, load, ROOT, rollout
from v30.program import BASIC, compile_term, parse, controller, fit, residual, rmse
from v30.experiment import apply, freeze, propose, run, read, satisfactory
from v30.prompts import build
from v30.online import Live

@pytest.mark.parametrize("text",["x.__class__","__import__('os')","v**v","v**10","(1+2j)","x[0]",
                                 "w if v else x","cos(v,z)","1e1000","(1,2)","2*1; v","max(v)","f(x)"])
def test_grammar(text):
    assert not parse(text)

def test_domain_errors_and_valid_shape():
    with pytest.raises(ArithmeticError): compile_term("1/(v-z)")(0.,1.,1.,0.)
    assert compile_term("abs(x)*v")(-.25,2.,0.,1.)==.5
    assert compile_term("v*abs(v)/(1+x**2)")(-1.,-2.,0.,0.)==-2.

def test_matched():
    for s in SEEDS:
        rows=list(schedule(s,"stream"))
        assert len(rows)==len(set(r.key for r in rows))==72
        assert all(len(set(r.names for r in rows if r.index==i))==12 for i in range(6))
        for i in range(10):
            f=(.05*i,-.1*i,1.)
            assert motor(s)(*f)==pytest.approx(old("spring",s)(*f),abs=1.e-10)
        c=Trial(s,("pressure",),0)
        assert forces(c)==forces(Trial(s,c.names,2))
        assert forces(c)!=forces(Trial(s,c.names,3))
        assert forces(Trial(s,c.names,4))==forces(Trial(s,c.names,0,"retained"))

def test_separation_and_measurements():
    c=Trial(29,("belt",),0)
    early=evidence(c,1)
    late=evidence(c,2)
    for a,b in zip(early,late):
        np.testing.assert_array_equal(a,b[:len(a)])
    assert len(set(tuple(row) for row in np.concatenate(late)))==48
    p=fit(("v-z",),early[0])
    assert rmse(residual(p,early[2]))<.1
    assert not propose(c,1,"basic")[0]
    assert run(c,p)["success"]
    prompt=build(c,1)["messages"][-1]["content"]
    assert "v-z" not in prompt and str(forces(c)[0][1]) not in prompt
    assert all(" ".join(f"{v:.3f}" for v in row) not in prompt for row in early[2])

def test_no_future_and_no_offline_update(monkeypatch):
    import v30.experiment as exp
    c=Trial(17,("viscous",),0)
    book={}
    r=apply(c,"F",book)
    assert r["committed"] and r["size"]==1
    saved=book.copy()
    def forbidden(*a): raise AssertionError("Unexpected data or inference")
    monkeypatch.setattr(exp,"read",forbidden)
    monkeypatch.setattr(exp,"evidence",forbidden)
    assert len(list(freeze(17,"F",book,"retained")))==96
    assert book==saved
    assert not apply(Trial(17,c.names,1),"F",book)["history"]

def test_fallback_never_overwrites():
    c=Trial(17,("belt",),0)
    book={"belt":(("x",.1),)}
    copy=book.copy()
    result=apply(c,"B",book)
    assert not result["committed"] and book==copy

def test_history_window():
    sim=Live(Trial(43,("lag",),0),())
    sim.advance(12)
    assert sim.seen[11][3]==sim.seen[7][1]
    before=sim.seen[:]
    sim.advance(15)
    assert sim.seen[:12]==before

def test_reference_is_reachable():
    for seed in SEEDS:
        for c in schedule(seed,"pilot"):
            assert satisfactory(run(c,(),True))

def test_all_ten_missing_shapes_outside_initial_span():
    # A disagreement on a finite witness set disproves equality everywhere.
    from v30.program import design
    from v30.world import NAMES
    pts=np.random.default_rng(91).uniform(-1.6,1.6,(120,4))
    matrix=design(BASIC,pts)
    for n in NAMES:
        y=np.array([load(n,*r) for r in pts])
        err=rmse(y-matrix@np.linalg.lstsq(matrix,y,rcond=None)[0])
        if n in NAMES[:2]: assert err<1e-9
        else: assert err>.1

def test_survivor_reuse():
    c=Trial(17,("position",),0)
    p=fit(("abs(x)*v",),evidence(c,1)[0])
    assert satisfactory(run(c,p))
    assert not apply(Trial(17,c.names,1),"K",{"position":p})["history"]
