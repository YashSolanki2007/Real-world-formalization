"""Oracle cross-checks, structural split audit and information-access fixtures."""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from v5.dsl import parse, calculate
from v5.physics import arrays, generate

from .cases import suites
from .data import Demonstrations, RESULT, V5, audit
from .graph import OP, ProgramBank,compile_graph
from .runtime import Execution, differentiable, force_assign

FORMS=(
    "velocity.x + a*velocity.y",
    "velocity.x*velocity.x + velocity.y*velocity.y",
    "abs(velocity.x - velocity.y)",
    "dot(velocity, vec(a,b))",
    "clamp(sin(velocity.x)+a*velocity.y,-4,4)",
    "velocity.x if (velocity.y >= 0 and velocity.x < 1) else velocity.y",
    "(a*velocity.x + b) / (1 + abs(velocity.y))",
    "norm(velocity) + max(a, position.y)",
    "combine(velocity.x,velocity.y)",
)
def fixture(i,rng):
    a,b,target=rng.uniform(-1.4,1.4,3)
    a,b,target=[f"{x:.6f}" for x in (a,b,target)]
    expr=FORMS[i%len(FORMS)]
    source=f"OBSERVE position, velocity, time\nPARAMETER a = {a}\nPARAMETER b = {b}\n"
    source+=f"DEFINE combine(p,q): p - a*q + b\nLET h = {expr}\nREQUIRE TRACK(h, {target}, .13)\nPREDICT force.x, force.y"
    return source

def compare(out,count=4096):
    start=time.perf_counter()
    rng=np.random.default_rng(457812)
    sources=[fixture(i,rng) for i in range(count)]
    states=rng.uniform(-2.,2.,(count,4)).astype(np.float32)
    timestep=rng.uniform(0.,6.,count).astype(np.float32)
    engine=Execution()
    rows=[]
    double_checks=0
    for st in range(0,count,128):
        end=min(st+128,count)
        batch=ProgramBank(sources[st:end])
        code,literal,_,rules=batch.batch(np.arange(end-st))
        dynamic=engine(code,literal,states[st:end],timestep[st:end])
        for i,g in enumerate(batch.graphs):
            k=st+i
            s=states[k]
            p=parse(g.normalized)
            env,defs=p.env({"position":s[:2].astype(np.float64),"velocity":s[2:].astype(np.float64),"time":float(timestep[k])})
            q=p.values("REQUIRE",{"position":s[:2].astype(np.float64),"velocity":s[2:].astype(np.float64),"time":float(timestep[k])})
            actual,target,tol=q[0][1]
            info=dynamic[i,rules[i,0]]
            err=max(abs(actual-info[0]),abs(target-info[8]),abs(target-actual-info[9]),
                    abs(max(0,abs(target-actual)-tol)-info[10]))
            assert err<6e-6,(k,err,actual,info)
            derivative=None
            if k%9!=5 and k%3==0:
                owned=torch.as_tensor(s[None]).double().requires_grad_(True)
                result=differentiable(g,owned,torch.as_tensor([timestep[k]],dtype=torch.float64))
                derivative=float((torch.autograd.grad(result[g.rules[0]].sum(),owned)[0][0,2:]-torch.as_tensor(info[4:6])).abs().max())
                assert derivative<4e-6,(k,derivative)
                double_checks+=1
            # In addition to output equivalence, the variable binding itself has the interpreter's value.
            declared=next(j for j,n in enumerate(g.nodes) if n.op=="LET")
            assert abs(dynamic[i,declared,0]-env["h"])<6e-6
            rows.append({"case":k,"form":FORMS[k%len(FORMS)],"max_error":err,"gradient_error":derivative,
                         "axis_identity":None,"unknown_masked":None,"passed":1})
    x="OBSERVE velocity\nUNKNOWN resistance\nLET hidden_term = resistance * velocity.x\nREQUIRE TRACK(hidden_term, .5, .1)\nFIX force.x = .5\nPREDICT force.y"
    y=x.replace("force.x =","force.z =").replace("force.y","force.x").replace("force.z","force.y")
    p=ProgramBank([x,y])
    code,literal,fixed,rules=p.batch(np.arange(2))
    sampled=engine(code,literal,np.array([[0,0,1.2,2.]]*2,np.float32),np.zeros(2,np.float32))
    assert not np.any(sampled[np.arange(2),rules[:,0],13])
    assert p.graphs[0].signature!=p.graphs[1].signature
    assert np.array_equal(force_assign(np.zeros((2,2)),sampled,fixed),[[.5,0],[0,.5]])
    for k in range(2):
        rows.append({"case":count+k,"form":"explicit_unknown_and_assignment","passed":1,"axis_identity":int(k+1),
                     "unknown_masked":1,"max_error":0,"gradient_error":None})
    with (out/"deterministic_execution_tests.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(rows[0])); w.writeheader(); w.writerows(rows)
    return {"programs":count,"velocity_gradient_autodiff_crosschecks":double_checks,
            "worst_numeric_error":max(x["max_error"] for x in rows),
            "worst_gradient_error":max(x["gradient_error"] or 0 for x in rows),
            "unknown_masks_verified":True,"axis_signatures_distinct":True,"elapsed_seconds":time.perf_counter()-start}

def main():
    out=RESULT
    out.mkdir(exist_ok=True)
    validated=compare(out)
    (out/"deterministic_execution_summary.json").write_text(json.dumps(validated,indent=2)+"\n")
    tr=Demonstrations("train",V5/"datasets/train.npz")
    va=Demonstrations("validation",V5/"datasets/validation.npz")
    m=audit(tr,va,suites(24))
    passed=0
    for split in (tr,va):
        position,actions,expert_labels,_=generate(split.tickets)
        assert np.array_equal(position,split.x) and np.array_equal(actions,split.u) and np.array_equal(expert_labels,split.y)
        passed+=len(position)
    m["archive_regenerated_exactly_trajectories"]=passed
    (out/"dataset_manifest.json").write_text(json.dumps(m,indent=2)+"\n")
    print(validated,flush=True)
    print("Dataset replay verified",passed,"trajectories.",flush=True)
if __name__=="__main__": main()
