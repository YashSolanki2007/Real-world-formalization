"""A held-out structural intervention with independently simulated drag."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from v25.physics import Program


HEADER="""INPUT v[m/s]
INPUT a[m/s^2]
INPUT linear[1/s]
INPUT quadratic[1/m]
INPUT dt[s]
"""


def toy(seed):
    rng=np.random.default_rng(seed)
    def data(n,wet):
        v=rng.uniform(-2.,2.,n)
        a=rng.uniform(-2.,2.,n)
        batch=dict(v=v,a=a,linear=np.full(n,.38),dt=np.full(n,.08),quadratic=np.full(n,.0))
        outcome=v+.08*(a-.38*v)
        if wet:
            batch["quadratic"][:]=.31
            outcome-=.08*.31*v*abs(v)
        return batch,outcome
    base=Program(HEADER+"APPROXIMATE next[m/s] = v + dt * (a - linear*v) + ?")
    weaker=Program(HEADER+"APPROXIMATE next[m/s] = v + dt * a + ?")
    edit=Program(HEADER+"APPROXIMATE next[m/s] = v + dt * (a - linear*v - quadratic*v*abs(v)) + ?")
    batch,y=data(2400,False)
    roots=np.concatenate([p(batch)["next"] for p in (base,weaker)])
    velocities=np.tile(batch["v"],2)
    variant=np.repeat([0.,1.],len(y))
    features=np.stack([velocities,roots,variant*velocities],axis=1)
    # Compact linear residual fitted across both approximation qualities.
    weights=np.linalg.solve(features.T@features+.05*np.eye(3),features.T@(np.tile(y,2)-roots))
    weights.setflags(write=False)
    before=hashlib.sha256(weights.tobytes()).hexdigest()
    test,actual=data(1200,True)
    result={}
    for name,law in (("original",base),("unseen_drag",edit),("wrong_drag",edit)):
        current={**test,"quadratic":-test["quadratic"] if name=="wrong_drag" else test["quadratic"]}
        known=law(current)["next"]
        residual=np.stack([test["v"],known,np.zeros(len(actual))],axis=1)@weights
        value=law(current,{"next":residual})["next"]
        result[name]=float(np.abs(value-actual).mean())
    return {"seed":seed,"mae_mps":result,"hash_before":before,"hash_after":hashlib.sha256(weights.tobytes()).hexdigest()}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps([toy(seed) for seed in (17,29,43)],indent=2)+"\n")
