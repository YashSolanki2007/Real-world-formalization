"""Fixed development and evaluation splits for V10."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from v5.artifacts import Artifacts
from v6.cases import ACTION,OBS,SAFETY,SEEDS,SWITCH,generate,scene_hash,source
from v6.interface import compile,execute
from v52.physics import ARENA


RESULT=Path("results/object_motion_planning_v10")
SPLITS={"development":9182371,"locked":11982307,"response_train":12705123,"response_calibration":13147869}
KINDS=("formation","anchor_b","center_and_separation","two_links")
FORM="""DEFINE ab: DISTANCE(object_A, object_B)
DEFINE bc: DISTANCE(object_B, object_C)
REQUIRE ABS(ab-bc) <= .035
REQUIRE ab >= .20"""


def behavioral(kind):
    if kind=="formation": return source("formation")
    if kind=="anchor_b": body=FORM+"\nREQUIRE INSIDE(object_B, region_2)"
    elif kind=="center_and_separation":
        body="""DEFINE weighted: .70*POSITION(object_A)+.30*POSITION(object_C)
REQUIRE DISTANCE(weighted, CENTER(region_1)) <= .037
REQUIRE DISTANCE(object_A, object_B) >= .30
REQUIRE INSIDE(object_C, region_3)"""
    elif kind=="two_links":
        body="""REQUIRE DISTANCE(object_A, object_B) >= .39
REQUIRE DISTANCE(object_B, object_C) >= .34
REQUIRE INSIDE(object_B, region_2)"""
    else: raise ValueError(kind)
    return "\n".join((OBS,body,SAFETY,ACTION))


def scenes(split,kind,n,disturbance=False,edit=False):
    SEEDS.update({"v10_"+key:value for key,value in SPLITS.items()})
    subtype=KINDS.index(kind)
    seed="v10_"+split
    needed=n*4
    name="formation"
    c=generate(seed,name,needed,"structural",physics="disturbance" if disturbance else "familiar",
               repeat=1+subtype+(4 if disturbance else 0)+(8 if edit else 0))
    reg=c.regions.copy(); witness=c.state.copy()
    a,b,d=(c.state[:,i,:2] for i in (1,2,3))
    def direction(delta): return delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-7)
    axis=direction(d-a)
    if kind in ("formation","anchor_b"):
        reg[:,1,:2]=b;reg[:,1,2]=.048
        witness[:,1,:2]=b-axis*.24
        witness[:,3,:2]=b+axis*.24
    elif kind=="two_links":
        reg[:,1,:2]=b;reg[:,1,2]=.048
        witness[:,1,:2]=b-axis*.403
        witness[:,3,:2]=b+axis*.353
    elif kind=="center_and_separation":
        witness[:,1,:2]=a+np.stack((-.10*axis[:,1],.10*axis[:,0]),axis=1)
        witness[:,3,:2]=d-.075*axis
        reg[:,0,:2]=.70*witness[:,1,:2]+.30*witness[:,3,:2]
        reg[:,2,:2]=witness[:,3,:2];reg[:,2,2]=.052
    source2=behavioral(kind)
    valid=execute(compile(source2),witness,c.geometry,reg).success
    valid &= (np.abs(witness[:,1:4,:2])+c.geometry[:,1:4,:].sum(-1)[...,None]<ARENA).all((1,2))
    selected=np.flatnonzero(valid)[:n]
    if len(selected)!=n: raise ValueError(f"Insufficient admissible fixtures for {split}/{kind}")
    first=source("place_a") if edit else source2
    phases=((0,first),(SWITCH,source2)) if edit else ((0,first),)
    label="coupled_edit" if edit else "disturbance" if disturbance else "coordination"
    return replace(c,name=kind,suite=label,regions=reg,phases=phases).choose(selected)


def make(out=RESULT):
    groups={
        "development":[scenes("development",k,18) for k in KINDS],
        "coordination":[scenes("locked",k,50) for k in KINDS],
        "disturbance":[scenes("locked",k,50,disturbance=True) for k in KINDS],
        "edits":[scenes("locked",k,24,edit=True) for k in KINDS if k!="formation"],
    }
    hashes={k:[scene_hash(c,i) for c in fixtures for i in range(len(c.ids))] for k,fixtures in groups.items()}
    assert len(set(sum(hashes.values(),[])))==sum(map(len,hashes.values()))
    protocol={"physical_scene_hashes":hashes,"seeds":SPLITS,"counts":{k:len(v) for k,v in hashes.items()},
        "admission":"independent geometric endpoint witness; no constructive motion trajectory supplied to planner",
        "beam_width":4,"maximum_candidate_predictions_per_event":32,"max_horizon":2,"tick_limit":104}
    lock=out/"protocol/scene_lock.json"
    if lock.is_file():
        if json.loads(lock.read_text())!=protocol: raise ValueError("Locked scenes or protocol changed")
    else: Artifacts(out).json("protocol/scene_lock.json",protocol)
    return groups


if __name__=="__main__":
    print({k:sum(len(c.ids) for c in v) for k,v in make().items()})
