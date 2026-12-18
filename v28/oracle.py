"""Offline Go1 action-authority diagnostic over coordinated multileg corrections."""

import argparse
from pathlib import Path

import numpy as np

from v25.data import REFERENCE
from v25.deploy import digest
from v25.world import Arena
from v26.audit import branch,motor_fn
from v26.physical import Physics,Sensors
from v28.study import read,write


def bank(ctx):
    state=ctx["state"]
    original=np.asarray(state["target"])-state["q"]
    jac=np.asarray(state["vertical_jacobian"]).reshape(4,4,3)
    jac=np.asarray([jac[leg,leg] for leg in range(4)])
    flags=np.asarray(state["stance"])>.5
    jac/=np.linalg.norm(jac,axis=1,keepdims=True)+.03
    diag=np.asarray([1.,-1.,-1.,1.])
    lateral=np.asarray([1.,-1.,1.,-1.])
    fore=np.asarray([1.,1.,-1.,-1.])
    swing=np.where(flags,-.4,1.)
    offsets=[np.zeros((4,3))]
    for axis in (diag,lateral,fore,swing):
        for sign in (-1,1):
            for amplitude in (.03,.06):
                offsets.append(jac*(sign*amplitude*axis)[:,None])
    for sign in (-1,1):
        offsets.append(sign*.045*np.asarray([[0,1,-1],[0,-1,1],[0,-1,1],[0,1,-1]]))
    return [original+n.ravel() for n in offsets]


def merit(y):
    return (1.8*float(y["fall"])+.5*y["tilt"]+.20*y["slip"]+.5*y["velocity_error"]
            +.015*y["distance_to_local_goal"])


def audit(source,reference):
    before=digest([reference])
    actor=motor_fn(reference)
    math=Physics()
    seen={}
    rows=[]
    for context in source["contexts"]:
        terrain=context["terrain"]
        if terrain not in seen:
            sim=Arena(terrain)
            seen[terrain]=sim,Sensors(sim)
        sim,sensors=seen[terrain]
        baseline=np.asarray(context["state"]["target"])-context["state"]["q"]
        outcomes=[]
        for i,action in enumerate(bank(context)):
            horizons,_,delta=branch(sim,sensors,actor,context,action,math)
            outcomes.append(dict(option=i,changed_joints=int(np.sum(abs(delta-baseline)>1e-7)),
                                 correction=float(np.mean(abs(delta-baseline))),state=horizons["500"]))
        best=min(outcomes,key=lambda x:merit(x["state"]))
        rows.append(dict(id=context["id"],terrain=terrain,stratum=context["case"],original=outcomes[0],oracle=best,
                         all=outcomes))
    assert before==digest([reference])
    return dict(motor_hashes=before,rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference",type=Path,default=REFERENCE)
    cli.add_argument("--states",type=Path,default=Path("results/v26_h200/test-states.json"))
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    write(args.out,audit(read(args.states),args.reference))
