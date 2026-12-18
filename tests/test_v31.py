import numpy as np
import pytest
from v31.program import Evidence,GRID,series,parse,feature
from v31.world import N,SEEDS,schedule,prefix,observe,advance,Case
from v31.experiment import choose,MODES
from v31.control import aggregate,rollout

@pytest.mark.parametrize("s",SEEDS)
def test_heldout(s):
    rows=list(schedule(s))
    assert len(set(c.key for c in rows))==len(rows)==100
    pairs=lambda rs:{tuple(n for n,g in c.plant) for c in rs if len(c.plant)==2}
    assert len(pairs(rows[80:]))==10
    assert not pairs(rows[:80])&pairs(rows[80:])
    assert sorted(c.plant for c in rows[:10])==sorted(c.plant for c in rows[70:80])
    assert sorted(c.plant for c in rows[:10])==sorted(c.plant for c in rows[80:] if len(c.plant)==1)

def test_only_training_data():
    c=next(schedule(29))
    a,_=prefix(c)
    base=observe(a)
    a[56:]=9999
    assert observe(a)==base and c.key not in str(base)
    for n,k in c.plant:assert n not in str(base) and str(k) not in str(base)

@pytest.mark.parametrize("t",["eval(x)","x.__class__","u","u-a","h=v;h*u","x**8","exp(99)",
        "h=u+1;v","h=h;h;h","h","h=__import__('os');h","max(0, x, 2)"])
def test_parser(t):assert parse(t)==()

def test_memory():
    t="h=0.5*h+0.5*x;h*v"
    assert parse(t)==(t,)
    a,h=series(t,[[1,2,0,4],[2,3,0,5],[4,2,1,6]])
    np.testing.assert_allclose(a,[0,1.5,2.5])
    assert h==2.625
    assert all(feature(g) for g in GRID)

def test_fit_and_veto():
    a=np.random.default_rng(94).normal(size=(N,5))
    a[:,4]=2*a[:,0]+.7*a[:,1]
    first=Evidence(a).best(("x","v"))
    assert first["passed"]
    a[76:,4]+=5
    second=Evidence(a).best(("x","v"))
    assert first["program"]==second["program"] and not second["passed"]

def test_no_locked_query():
    ev=Evidence(prefix(next(schedule(17)))[0])
    p=(("x",1.),)
    book=[p]
    def fail(s):raise AssertionError(s)
    for mode in MODES:
        choose(mode,ev,book,fail,True)
        assert book==[p]
    assert aggregate([p,(("x",3.),)])==(("x",2.),)

def test_no_blind_leakage():
    c=next(schedule(43))
    d,z=prefix(c)
    prior=(("h=.8*h+.2*x;h",2.),)
    before=rollout(c,(d,z),prior,True)
    assert before==rollout(c,(np.full_like(d,99),(42.,2.,-19.,None)),prior,True)

def test_payload_inverse():
    c=Case(17,0,"first",(("payload",1.2),))
    packet=prefix(c)
    p=Evidence(packet[0]).best(("a",))
    assert p["passed"] and p["program"][0][1]==pytest.approx(1.2,abs=.03)
    assert rollout(c,packet,p["program"])["ok"]

def test_heat_has_history():
    c=Case(17,0,"first",(("heat",3.),))
    _,fast,state=advance(c,0.,0.,(0.,0.,0.),10.)
    _,slow,_=advance(c,0.,0.,state,10.)
    assert slow<fast

def test_observer_and_watch():
    from v31.feedback import follow
    c=next(schedule(43))
    packet=prefix(c)
    p=(("v",18.),)
    assert follow(c,packet,p,True,True)["blocked"] is not None
    assert follow(c,packet,(),False,False)["windows"]==rollout(c,packet,())["windows"]
    assert follow(c,packet,(),True,False)["windows"]!=follow(c,packet,(),True,False,delay=3)["windows"]

def test_explicit_and_output_normalization():
    from v31.world import explicit
    c=next(schedule(43))
    data=prefix(c)[0]
    base=explicit(data)
    data[56:]=777
    assert explicit(data)==base
    assert parse("h=v;OUTPUT=h\ny=x\ny=u-a")==("h=v;h","x")
