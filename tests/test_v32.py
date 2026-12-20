from pathlib import Path
import json
import numpy as np
import pytest
from v31.feedback import follow,fresh
from v31.world import advance,SEEDS,prefix,schedule
from v32.control import run,oracle
from v32.probes import setup,intervene
from v32.model import dyn,forecast,Fit,GRID
from v32.diagnose import PROBES,diagnostics,decode,ROOT,prompts
from v32.study import prediction,challenge,choose,select

@pytest.mark.parametrize("seed",SEEDS)
def test_no_shift(seed):
    c=next(schedule(seed))
    packet,_=setup(c)
    for name in PROBES:
        p,cost=intervene(c,packet,name)
        np.testing.assert_array_equal(packet[0][:48],p[0][:48])
        assert cost["work"]>=0.
        if name=="PASSIVE":
            np.testing.assert_array_equal(packet[0],p[0])
            assert packet[1]==p[1]

def test_prompt():
    a=prefix(next(schedule(43)))[0]
    before=diagnostics(a)
    a[48:]=999
    assert diagnostics(a)==before
    assert len(GRID)==70

@pytest.mark.parametrize("bad",["a+v","abs(a)","u-a","__import__('os')","a**2","h=.8*h+a;h","h=x;h*u","u"])
def test_no_future_acceleration_or_command(bad):
    assert decode("SHAKE\nhypothesis\n"+bad)==("SHAKE",())

def test_state_and_proposal():
    assert decode("REST\nload\nh=.9*h+.1*u;h*tanh(u)\na")==("REST",("h=.9*h+.1*u;h*tanh(u)","a"))
    assert dyn((("h=.9*h+.1*u;h*tanh(u)",1.),)).state([[1,2,3,4]])==(.4,)

@pytest.mark.parametrize("seed",SEEDS)
def test_oracle_forecasts(seed):
    for c in fresh(seed):
        p=prefix(c)
        assert max(prediction(p,challenge(c,p),oracle(c)))<1.e-8

@pytest.mark.parametrize("delay",[0,1,3,7])
def test_reference(delay):
    for c in list(fresh(29))[::7]:
        p=prefix(c)
        a=follow(c,p,(),True,False,delay=delay)
        b=run(c,p,force=delay)
        np.testing.assert_allclose(a["windows"],b["windows"],atol=1.e-12)
        assert a["ok"]==b["ok"]

def test_sensor_causality():
    c=next(fresh(17))
    base=prefix(c)
    def surprise(c,x,v,h,u):
        a,b,h1=advance(c,x,v,h,u)
        return a,b+.08,h1
    p=oracle(c)
    one=run(c,base,p,sensor=3,trace=True)
    two=run(c,base,p,sensor=3,trace=True,physics=surprise)
    u,v=[list(np.array(r["trace"])[:,0]) for r in (one,two)]
    assert u[:4]==v[:4] and u[4]!=v[4]

def test_actuation_causality():
    c=next(fresh(17))
    y=run(c,prefix(c),oracle(c),act=3,trace=True)
    assert all(z[0]==0 for z in y["trace"][:3])
    assert y["trace"][3][0]!=0.

def test_wait():
    c=next(fresh(29))
    p=prefix(c)
    a=run(c,p,oracle(c),wait=7,force=3,trace=True)
    b=run(c,p,force=3,trace=True)
    assert a["trace"][:7]==b["trace"][:7] and a["trace"][7]!=b["trace"][7]

def test_locked_no_llm():
    def fail(*args):raise AssertionError
    assert choose("teacher",[],None,{},fail,True)==("PASSIVE",(),[])

def test_holdout_veto():
    c=next(schedule(17))
    a=prefix(c)[0]
    p=Fit(a,72).rank(("a",))
    a[72:,4]+=4
    q=Fit(a,72).rank(("a",))
    assert p[0][1]==q[0][1] and select(p) and not select(q)

def test_blind():
    c=next(schedule(29))
    a,(x,v,g,s)=prefix(c)
    p=oracle(c)
    y=run(c,(a,(x,v,g,s)),p,blind=True,feedback=False)
    a[1:]=999
    assert y==run(c,(a,(999.,-14.,g,None)),p,blind=True,feedback=False)
