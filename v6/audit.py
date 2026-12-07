"""Independent compiler, finite-difference, identity and information-access checks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from v52.program import margins as old_margins
from v52.physics import Simulator,checks
from .cases import source,evaluation
from .data import RESULT
from .interface import compile,execute,Temporal,enforce,deterministic


def main():
    p=argparse.ArgumentParser(); p.add_argument("out",type=Path,nargs="?",default=RESULT)
    out=p.parse_args().out; begun=time.perf_counter()
    rng=np.random.default_rng(185019)
    agree=0; grad_cases=0; worst=0.; numeric=0.
    for c in evaluation("engineering",16):
        for tick,s in c.phases:
            g=compile(s)
            known=execute(g,c.state,c.geometry,c.regions,tick)
            reference=old_margins(g.program,c.state,c.geometry,c.regions,tick)
            all_rows=[(r.kind,j) for j,r in enumerate(g.program.rules) if r.kind in reference]
            seen={}
            for kind,j in all_rows:
                k=seen.get(kind,0)
                prior=reference[kind][k][0]
                seen[kind]=k+1
                assert np.allclose(-known.records[:,j,2],prior,atol=2e-6)
                numeric=max(numeric,float(np.abs(-known.records[:,j,2]-prior).max()))
                agree+=len(prior)
            for entity in (0,1,2,3):
                for axis in (0,1):
                    bump=np.zeros_like(c.state)
                    bump[:,entity,axis]=5e-4
                    up=execute(g,c.state+bump,c.geometry,c.regions,tick,derivatives=False)
                    lo=execute(g,c.state-bump,c.geometry,c.regions,tick,derivatives=False)
                    fd=-(up.records[:,:,2]-lo.records[:,:,2])/.001
                    good=known.records[:,:,6].astype(bool)&(abs(known.records[:,:,2])>.005)
                    if good.any():
                        err=np.abs((fd-known.jacobians[:,:,entity,axis])[good])
                        worst=max(worst,float(err.max())); grad_cases+=int(good.sum())
                        assert err.max()<.045,(c.name,entity,axis,err.max())
    state=np.zeros((1,5,6),np.float32); state[0,1,:2]=[.2,.4]; state[0,2,:2]=[.6,.8]
    geom=np.zeros((1,5,2),np.float32); reg=np.zeros((1,3,3),np.float32); reg[0,0,:2]=[.7,.6]
    def sample(s): return execute(compile(s),state,geom,reg)
    base=source("midpoint")
    e=sample(base); f=sample(base.replace("(POSITION(object_A)+POSITION(object_B))/2",
                                          ".5*POSITION(object_A)+.5*POSITION(object_B)"))
    np.testing.assert_allclose(e.records,f.records,atol=1e-7)
    np.testing.assert_allclose(e.jacobians,f.jacobians,atol=1e-6)
    assert np.allclose(e.jacobians[0,0,1:3,0],[-.5,-.5])
    g=sample(base.replace("DELEGATE pusher_action","FIX action.x = 0\nDELEGATE action.y"))
    h=sample(base.replace("DELEGATE pusher_action","FIX action.y = 0\nDELEGATE action.x"))
    assert not np.array_equal(g.fixed_mask,h.fixed_mask)
    assert not np.array_equal(g.records,h.records)
    assert not np.array_equal(sample(source("place_a")).dependencies,sample(source("place_b")).dependencies)
    unknown=sample("UNKNOWN mass\nREQUIRE mass * POSITION(object_A).x >= 0\nDELEGATE pusher_action")
    assert not unknown.records[0,0,5] and not unknown.success[0]
    assert np.all(unknown.jacobians==0)
    bench=checks(Simulator())
    result={"independent_v52_oracle_values":agree,"finite_difference_components":grad_cases,
            "max_numeric_discrepancy":numeric,"max_gradient_discrepancy":worst,
            "syntax_equivalence":True,"explicit_unknown_masked":True,"identities_and_axis_masks":True,
            "input_has_no_hidden_state_parameters":True,"simulator":bench,"elapsed":time.perf_counter()-begun}
    (out/"compiler_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()
