"""Matched frozen assessment, latencies and physical/semantic interventions."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v52.physics import Simulator
from .cases import evaluation,generate
from .data import RESULT,portfolio
from .interface import compile,execute,Temporal
from .model import Policy,Batch,Frozen,count
from .rollout import play,observation_history

INTERVENTIONS=("missing","shuffled","incorrect","bad_gradient","no_gradient","swapped_dependencies",
               "no_identity","no_priority","irrelevant","no_history","no_interactions","no_dependency","final_only")


def load(path):
    f=torch.load(path,map_location="cpu",weights_only=True)
    c=f["config"]
    if c["architecture"]=="F":
        from .refine import Refiner
        model=Refiner(c["base_width"],c["width"])
    else:
        model=Policy(c["architecture"],c["width"])
    model.load_state_dict(f["state_dict"],strict=True)
    if frozen_hash(model)!=f["weight_hash"]: raise ValueError(f"Frozen checksum failed {path}")
    return model.eval(),c,f["step"],f["weight_hash"]


@torch.inference_mode()
def latency(model,case):
    a=case.choose(np.array([0]))
    source=a.phases[0][1]
    h=np.repeat(a.state[:,None],4,axis=1)
    start=time.perf_counter()
    compile.cache_clear()
    compile(source)
    cold=(time.perf_counter()-start)*1e3
    b=Batch(h,np.zeros((1,4,2),np.float32),a.geometry,a.regions,source,0,Temporal.empty(1),None)
    measurement=[]
    for step in range(70):
        start=time.perf_counter()
        result,infos=model(b,profile=True)
        actual=result.float().cpu().numpy()
        if step>9:
            measurement.append([model.profile["execution_seconds"]*1e3,model.profile["forward_seconds"]*1e3,
                                (time.perf_counter()-start)*1e3])
    series=np.asarray(measurement)
    med=np.median(series,axis=0)
    return {"cold_compile_ms":cold,"execution_ms":float(med[0]),"neural_marshalling_ms":float(med[1]),
            "total_ms":float(med[2]),"p95_ms":float(np.percentile(series[:,2],95)),"batch":1}


def equality(base,other,policy=None):
    a,ar=base; b,br=other
    ga=compile(a.phases[0][1]);gb=compile(b.phases[0][1])
    frame=np.concatenate((ar["states"][:,::14],br["states"][:,::14]),axis=1)
    shared=np.repeat(a.geometry,frame.shape[1],axis=0)
    r=np.repeat(a.regions,frame.shape[1],axis=0)
    points=frame.reshape(-1,5,6)
    A=execute(ga,points,shared,r)
    B=execute(gb,points,shared,r)
    shape=(len(a.state),frame.shape[1],-1,16)
    av=np.sort(A.records.reshape(shape),axis=2)
    bv=np.sort(B.records.reshape(shape),axis=2)
    error=np.abs(av-bv).max(axis=(1,2,3))
    aligned=[]
    if policy is not None:
        for tick in range(0,ar["action"].shape[1],13):
            h,u=observation_history(ar["observation"],ar["action"],tick)
            x,_=policy(h,u,a.geometry,a.regions,ga,tick,Temporal.empty(len(a.ids)),None,"normal")
            y,_=policy(h,u,a.geometry,a.regions,gb,tick,Temporal.empty(len(a.ids)),None,"normal")
            aligned.append(np.abs(x-y).mean(-1))
    matched=np.mean(aligned,axis=0) if aligned else [None]*len(a.ids)
    return [{"id":int(a.ids[i]),"rewrite":b.name,"max_deterministic_discrepancy":float(error[i]),
             "action_mae":float(np.abs(ar["action"][i]-br["action"][i]).mean()),
             "same_state_action_mae":None if matched[i] is None else float(matched[i]),
             "object_position_mae":float(np.abs(ar["states"][i,:,1:4,:2]-br["states"][i,:,1:4,:2]).mean())}
            for i in range(len(a.ids))]


def lensed(rows,trace,kind,config,step):
    return {"rows":rows,"traces":trace,"controller":kind,"config":config,"step":step}


def main(load_controller=load,make_frozen=Frozen,measure_latency=latency):
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--split",default="test")
    p.add_argument("--cases",type=int,default=24)
    p.add_argument("--label",default="full")
    p.add_argument("--only",default="")
    p.add_argument("--familiar",action="store_true")
    p.add_argument("--causal",action="store_true")
    p.add_argument("--capture",action="store_true")
    p.add_argument("--no-references",action="store_true")
    p.add_argument("--limit",default="")
    p.add_argument("--fresh",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    sim=Simulator()
    art=Artifacts(a.out)
    requested=evaluation(a.split,a.cases)
    if a.familiar: requested=[c for c in requested if c.suite=="familiar"]
    if a.limit: requested=[c for c in requested if c.suite in a.limit.split(",")]
    refs=() if a.no_references else ("expert","geometric","contact","gradient","analytical","random")
    if any((a.out/"checkpoints").glob("F-*.pt")) and not a.no_references and a.split=="test":refs+=("G",)
    model_paths=[p for p in sorted((a.out/"checkpoints").glob("*.pt")) if not a.only or p.stem in a.only.split(",")]
    settings={"split":a.split,"cases":a.cases,"limit":a.limit,"familiar":a.familiar,"causal":a.causal,"capture":a.capture}
    for task in (*refs,*model_paths):
        label=task.stem if isinstance(task,Path) else task
        destination=f"evaluation/{a.label}-{label}.json"
        saved_path=a.out/destination
        if a.label=="full" and not a.fresh and saved_path.is_file():
            observed=json.loads(saved_path.read_text())
            if observed.get("settings")==settings:
                if not isinstance(task,Path):
                    print(f"{a.label} {label} verified settings, resumed",flush=True)
                    continue
                ck=torch.load(task,map_location="cpu",weights_only=True)
                if ck["weight_hash"]==observed["frozen_weight_hash"]:
                    print(f"{a.label} {label} verified frozen weights, resumed",flush=True)
                    continue
        start=time.perf_counter()
        digest=None
        if isinstance(task,Path):
            model,config,step,digest=load_controller(task); name=task.stem
        else:
            name=task
            model=None
            config={"architecture":name,"seed":0,"parameters":0}
            step=None
            if name=="random":
                torch.manual_seed(81803)
                model=Policy("D")
                config["parameters"]=count(model)
            elif name=="G":
                model,budget,step,digest=load(next((a.out/"checkpoints").glob("F-*.pt")))
                config["parameters"]=count(model.base)+count(model.world)
        if name=="G":
            from .refine import LearnedMPC
            policy=LearnedMPC(model)
        else: policy=make_frozen(model) if model else None
        if model and name not in ("random","G"): timing=measure_latency(model,requested[0])
        elif name=="G":
            example=requested[0].choose(np.array([0]))
            h=np.repeat(example.state[:,None],4,axis=1)
            a0=np.zeros((1,4,2),np.float32)
            measured=[]
            for at in range(44):
                mark=time.perf_counter()
                policy(h,a0,example.geometry,example.regions,example.phases[0][1],0,Temporal.empty(1),None,"normal")
                if at>=5:measured.append((time.perf_counter()-mark)*1e3)
            timing={"total_ms":float(np.median(measured)),"p95_ms":float(np.percentile(measured,95)),
                    "batch":1,"candidates":7,"forecast_horizon":3}
            policy.planned=0
        else: timing={}
        records=[]; saved={}; eq=[]; eq_base=None
        simulated=0; computed=0.
        modes=["normal"]
        if a.causal and model is not None and config["architecture"]=="D":
            # The whole intervention panel is a diagnostic at the first seed.
            if config["seed"]==1741: modes.extend(INTERVENTIONS)
            else: modes.extend(("missing","no_gradient","incorrect"))
        if model is not None and config["architecture"]=="F":
            modes.extend(("initial","current","physical_only","shuffled_forecast"))
        for mode in modes:
            for c in requested:
                if mode!="normal" and c.suite not in ("familiar","structural","structural_edit"): continue
                take=a.capture and (config["seed"] in (0,1741)) and (
                     (mode=="normal" and ((c.suite=="familiar" and c.name=="place_a") or
                      (c.suite=="structural" and c.name=="midpoint") or c.suite in ("structural_edit","axis_swap","robustness","dependency_edit"))) or
                     (mode in ("incorrect","initial","no_gradient") and c.suite=="structural" and c.name=="midpoint"))
                ix=(0,) if take else ()
                if name=="expert":
                    rows,items,data,receipt=portfolio(sim,c,capture=ix)
                    simulated+=receipt["simulator_transitions"]
                else:
                    rows,items,data=play(sim,c,name,policy,mode,capture=ix)
                    simulated+=len(c.ids)*data["target"].shape[1]+data["planning_steps"]
                computed+=data["elapsed"]
                records.extend({**r,"model":name,"mode":mode,"architecture":config["architecture"],"seed":config["seed"],
                                "parameters":config["parameters"]} for r in rows)
                if items:
                    slug=f"{c.suite}/{c.name}/{c.physics}/{mode}"
                    saved[slug]=items[0]
                    if "recovery_actual" not in saved and any(r["recovered"] for r in rows):
                        j=next(j for j,r in enumerate(rows) if r["recovered"])
                        saved["recovery_actual"]={key:data[key][j].tolist() for key in
                                                  ("states","action","raw","records","contact")}
                        saved["recovery_actual"].update({"geometry":c.geometry[j].tolist(),"row":rows[j],
                            "dt":.08,"jac":data["jacobians"][j].tolist() if data["jacobians"] is not None else [],
                            "phases":[{"start":tick,"source":s,"regions":c.phase(tick)[2][j].tolist()} for tick,s in c.phases]})
                if name.startswith("D-") and config["seed"]==1741 and take and c.suite=="structural_edit":
                    from dataclasses import replace
                    _,items,_=play(sim,replace(c.choose(np.array([0])),phases=(c.phases[0],)),
                                      name,policy,capture=(0,))
                    saved["unmodified"]=items[0]
                if name.startswith("D-") and config["seed"]==1741 and take and c.suite=="axis_swap" and c.name=="feasible":
                    from dataclasses import replace
                    _,items,_=play(sim,replace(c.choose(np.array([0])),phases=(c.phases[0],)),
                                      name,policy,capture=(0,))
                    saved["unchanged_delegation"]=items[0]
                if c.suite=="equivalence" and mode=="normal":
                    if c.name=="original": eq_base=(c,data)
                    else: eq.extend({**r,"model":name,"architecture":config["architecture"],"seed":config["seed"]}
                                    for r in equality(eq_base,(c,data),policy))
        if digest and frozen_hash(model)!=digest: raise ValueError("Neural weights changed during evaluation")
        if name=="G": computed+=0; budget=policy.planned
        else: budget=0
        art.json(destination,
                 {**lensed(records,saved,name,config,step),"equivalence":eq,"latency":timing,
                  "settings":settings,
                  "accounting":{"elapsed_seconds":time.perf_counter()-start,"trajectory_wall_seconds":computed,
                                "simulator_steps":simulated,"learned_candidate_transitions":budget},"frozen_weight_hash":digest})
        print(f"{a.label} {name} episodes={len(records)} wall={time.perf_counter()-start:.1f}s",flush=True)
    art.json(f"evaluation/completion-{a.label}.json",{"split":a.split,"episodes_per_group":a.cases,
                                                      "controllers":[str(t) for t in (*refs,*model_paths)]})
if __name__=="__main__": main()
