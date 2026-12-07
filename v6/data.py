"""Feasibility reference, deterministic demonstrations and split manifests."""
import argparse
from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np

from v5.artifacts import Artifacts
from v52.physics import Simulator,checks
from .cases import FAMILIES,STEPS
from .cases import evaluation,generate,scene_hash
from .interface import compile
from .rollout import play,WINDOW

RESULT=Path("results/active_blueprint_manipulation_v6")


def portfolio(sim,case,explore=0.,capture=()):
    """Privileged offline selection. Learnable actions come only from the chosen real trajectory."""
    rows,traces,data=play(sim,case,"contact",capture=capture,explore=explore)
    failure=np.flatnonzero([not r["success"] for r in rows])
    baseline_fail=len(failure)
    budget=len(rows)*STEPS
    elapsed=data["elapsed"]
    counts={"contact_failures":baseline_fail,"rescued":0}
    if len(failure) and all(x is None for x in compile(case.phases[0][1]).program.fixed):
        local_capture=tuple(j for j,k in enumerate(failure) if k in capture)
        retry,views,tr=play(sim,case.choose(failure),"expert",capture=local_capture,explore=explore)
        budget+=len(failure)*STEPS+tr["planning_steps"]
        elapsed+=tr["elapsed"]
        for j,k in enumerate(failure):
            if (retry[j]["success"],-retry[j]["terminal_violation"]) <= (rows[k]["success"],-rows[k]["terminal_violation"]):
                continue
            rows[k]=retry[j]
            if j in views: traces[k]=views[j]
            for key in ("states","observation","action","target","latch","records","contact"):
                data[key][k]=tr[key][j]
            counts["rescued"]+=retry[j]["success"]
    return rows,traces,data,{**counts,"cpu_wall_seconds":elapsed,"simulator_transitions":budget}


def training_groups(split,n):
    groups=[generate(split,name,n,"familiar") for name in FAMILIES]
    groups.append(generate(split,"place_a",n,"training_edit"))
    seed=generate(split,"feasible",max(30,n//2),"axis_swap",repeat=1)
    start=replace(seed,name="fixed_x",suite="familiar",phases=(seed.phases[0],))
    s=start.state.copy(); s[...,0],s[...,1]=start.state[...,1],-start.state[...,0]
    s[:,:,4]-=np.pi/2
    reg=start.regions.copy(); reg[...,0],reg[...,1]=start.regions[...,1],-start.regions[...,0]
    mirrored=start.phases[0][1].replace("action.x =","action.z =").replace("action.y","action.x").replace("action.z","action.y")
    groups.extend((start,replace(start,name="fixed_y",state=s,regions=reg,phases=((0,mirrored),))))
    prefs=generate(split,"place_a",max(28,n//2),"preference_edit",repeat=2)
    groups.append(replace(prefs,name="parking",suite="familiar",phases=((0,prefs.phases[1][1]),)))
    return groups


def pack_sets(sim,split,n):
    out={"states":[],"actions":[],"labels":[],"geometry":[],"regions":[],"latch":[],"contact":[],"group":[]}
    groups=[]
    totals=[]
    train_ids=set()
    digests=[]
    for idx,c in enumerate(training_groups(split,n)):
        scale=.16 if split=="train" else 0.
        rows,_,d,account=portfolio(sim,c,explore=scale)
        keep=np.flatnonzero([r["success"] for r in rows])
        labelled=[scene_hash(c,int(i)) for i in keep]
        train_ids.update(labelled)
        for k,q in (("states",d["observation"]),("actions",d["action"]),("labels",d["target"]),
                    ("geometry",c.geometry),("regions",c.regions),("latch",d["latch"]),("contact",d["contact"])):
            out[k].append(q[keep])
        out["group"].append(np.full(len(keep),idx,np.int16))
        groups.append({"name":c.name,"suite":c.suite,"phases":c.phases})
        totals.append({"group":idx,"family":c.name,"test_group":c.suite,"attempts":len(rows),
                       "accepted":len(keep),"success":len(keep)/len(rows),
                       **account,"failed_scene_hashes":[r["scene"] for r in rows if not r["success"]]})
        print(f"{split} {c.name} accepted {len(keep)}/{len(rows)} in {account['cpu_wall_seconds']:.2f}s",flush=True)
    data={k:np.concatenate(v) for k,v in out.items()}
    history=np.ascontiguousarray(data["states"][:,:-1])
    commands=np.ascontiguousarray(data["actions"])
    # Count actual unique state/action pairs. Scene signatures keep nearly
    # identical rest frames in distinct episodes from leaking across pools.
    pairs=np.ascontiguousarray(np.concatenate((history.reshape(-1,30),commands.reshape(-1,2)),axis=1))
    counts=len(np.unique(pairs.view(f"V{pairs.shape[1]*4}").ravel()))
    return data,groups,totals,train_ids,counts


class Replay:
    def __init__(self,path):
        with np.load(path) as products:
            self.groups=json.loads(str(products["programs"]))
            z={k:products[k] for k in products if k!="programs"}
        self.states=z["states"]
        self.actions=z["actions"]
        self.labels=z["labels"]
        self.geometry=z["geometry"]
        self.regions=z["regions"]
        self.latch=z["latch"]
        self.contact=z["contact"]
        self.group=z["group"]
        self.n=len(self.states)

    def ids(self,rng,n):
        index=rng.integers(self.n,size=n)
        ticks=rng.integers(STEPS,size=n)
        # Retain active recovery and approaches rather than letting long,
        # successful terminal holds dominate the imitation objective.
        for j in range(n//2):
            stronger=np.flatnonzero(np.linalg.norm(self.labels[index[j]],axis=-1)>.07)
            if len(stronger): ticks[j]=rng.choice(stronger)
        return index,ticks

    def batch(self,batches):
        i,t=batches
        past=np.maximum(0,t[:,None]-np.arange(WINDOW-1,-1,-1))
        history=self.states[i[:,None],past]
        prior=self.actions[i[:,None],np.maximum(0,past-1)]*(past[:,:,None]>0)
        seen=(self.contact[i,np.maximum(0,t-1),3]>0)&(t>0)
        source=[]
        for group,tick in zip(self.group[i],t):
            p=self.groups[group]["phases"]
            source.append(next(s for start,s in reversed(p) if start<=tick))
        return history,prior,self.geometry[i],self.regions[i],source,t,self.latch[i,t],seen,self.labels[i,t]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--count",type=int,default=165)
    p.add_argument("--validation",type=int,default=20)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    art=Artifacts(a.out)
    sim=Simulator()
    start=time.perf_counter()
    sanity=checks(sim)
    collected=[]
    for kind in ("pilot","validation","test"):
        items=[]
        for c in evaluation(kind,24 if kind=="test" else 20):
            r,_,_,info=portfolio(sim,c)
            items.append({"suite":c.suite,"family":c.name,"physics":c.physics,"rows":r,"compute":info})
        collected.append((kind,items))
        art.json(f"expert-{kind}.json",{"groups":items})
    base=[g for g in dict(collected)["pilot"] if g["suite"]=="familiar"]
    rates={g["family"]:float(np.mean([r["success"] for r in g["rows"]])) for g in base}
    policy=json.loads((a.out/"configs"/"protocol.json").read_text())["expert_gate"]
    passed=np.mean(list(rates.values()))>=policy["pooled_familiar"] and min(rates.values())>=policy["every_familiar_family"]
    gate={"expert_gate_passed":bool(passed),"family_success":rates,"simulation_checks":sanity,
          "cpu_wall_seconds":time.perf_counter()-start,"classical_portfolio":True}
    art.json("expert-gate.json",gate)
    if not passed: raise SystemExit(f"Expert feasibility gate failed {rates}")
    manifest={"engine":sanity,"expert_gate":gate,"splits":{},"samples_per_trajectory":STEPS,
              "training_source_features":["positions","orientations","velocities","geometry","regions","past actions","temporal latches"],
              "action_label_is_teacher_only":True,"heldout_objective_training_used":False}
    test_hashes={r["scene"] for g in dict(collected)["test"] for r in g["rows"]}
    sets={}
    all_sources={}
    for tag,k in (("train",a.count),("validation",a.validation)):
        data,programs,accounts,scene_ids,unique=pack_sets(sim,tag,k)
        raw=art.arrays(f"datasets/{tag}.npz",**data,programs=json.dumps(programs))
        sets[tag]=scene_ids
        all_sources[tag]=programs
        manifest["splits"][tag]={"file":raw["file"],"sha256":raw["sha256"],"bytes":raw["bytes"],
            "accepted_trajectories":len(data["states"]),"unique_physical_states_and_actions":unique,
            "transitions":len(data["states"])*STEPS,"accounts":accounts,
            "contact_fraction":float(data["contact"].any(-1).mean()),
            "object_object_contact_fraction":float(data["contact"][:,:,[4,5,7]].any(-1).mean()),
            "object_obstacle_contact_fraction":float(data["contact"][:,:,[6,8,9]].any(-1).mean()),
            "pusher_object_contact_fraction":float(data["contact"][:,:,:3].any(-1).mean()),
            "distinct_physical_scene_hashes":len(scene_ids)}
    assert not (sets["train"]&sets["validation"] or sets["train"]&test_hashes)
    train_shapes={item for row in all_sources["train"] for _,s in row["phases"] for item in compile(s).shape}
    novel=[]
    for c in evaluation("test",24):
        seen=[any(s in train_shapes for s in compile(text).shape) for _,text in c.phases]
        new=[any(s not in train_shapes for s in compile(text).shape) for _,text in c.phases]
        novel.append({"suite":c.suite,"family":c.name,"physics":c.physics,
                      "known_terminal_component":seen,"contains_novel_ast":new,
                      "signature":[compile(s).signature for _,s in c.phases]})
    manifest.update({"exact_scene_split_overlap":0,"heldout_signatures":novel,"train_rule_shapes":len(train_shapes),
                     "cpu_wall_seconds":time.perf_counter()-start})
    art.json("dataset_manifest.json",manifest)
    art.json("programs/training.json",all_sources)
    art.json("programs/test.json",[{"suite":g.suite,"family":g.name,"physics":g.physics,"phases":g.phases}
                                 for g in evaluation("test",24)])
    print("DATASET COMPLETE",flush=True)
if __name__=="__main__": main()
