"""Simulate preconstructed exact contradictions and close-but-feasible controls."""
from dataclasses import replace

import numpy as np

from v5.artifacts import Artifacts
from v52.physics import Simulator
from v6.cases import ACTION,OBS,SEEDS,generate,scene_hash
from v6.rollout import play
from .fixtures import RESULT
from .planner import Planner


def run():
    SEEDS["v10_blocked"]=13948105
    c=generate("v10_blocked","place_a",48)
    regions=c.regions.copy()
    regions[:,1]=regions[:,0]
    regions[:32,1,0]+=.16
    regions[32:,1,0]+=.012
    req="\n".join((OBS,"REQUIRE INSIDE(object_A, region_1)","REQUIRE INSIDE(object_A, region_2)",ACTION))
    trial=replace(c,name="same_body_disjoint_regions",suite="blocked",regions=regions,phases=((0,req),))
    p=Planner(2)
    rows,_,data=play(Simulator(),trial,"checked",p)
    found=p.machine.infeasible
    expected=np.arange(48)<32
    assert np.array_equal(found,expected)
    assert np.max(np.abs(data["action"][expected]))==0.
    details=[{**r,"geometric_certificate_expected":bool(a),"certified_infeasible":bool(b)} for r,a,b in zip(rows,expected,found)]
    Artifacts(RESULT).json("evaluation/blocked.json",{"rows":details,"certified_infeasible":int(found.sum()),
             "false_certificates_on_overlapping_regions":int((found&~expected).sum()),"scene_hashes":[scene_hash(trial,i) for i in range(48)]})


if __name__=="__main__": run()
