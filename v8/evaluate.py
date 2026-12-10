"""Frozen full benchmark, bounded Qwen subset and observation-only diagnostics."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from v5.archive import checksum
from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v52.physics import Simulator
from v6.cases import evaluation, scene_hash
from v6.interface import Temporal, compile, enforce, execute
from v6.model import Batch
from v6.report import mean, paired, read, write_csv
from v6.rollout import observation_history, play
from v7.formal import dot
from .classical import motor as classical_motor
from .interpreter import DX,DY,OBJECT,OP,OP_ID
from .language import OPERATIONS, decode
from .model import Frozen, RESULT, load
from .qwen import SCENES,fixtures


SEEDS=(1741,2647,3571)
INTERVENTIONS=("instruction_mask","bad_object","bad_operation")
CAPTURE={("familiar","place_a"),("structural","midpoint"),("structural","weighted"),("structural_edit","midpoint")}
CAUSAL={("familiar","place_a"),("structural","midpoint"),("structural","weighted"),("structural_edit","midpoint")}


def stage_metrics(policy,data):
    trace=np.stack(policy.trace,axis=1)
    body=trace[...,OBJECT].astype(int)
    present=body>0
    hit=np.take_along_axis(data["contact"][...,:3],np.maximum(0,body-1)[...,None],axis=-1)[...,0].astype(bool)&present
    observations=data["observation"][:,1:]
    at=np.take_along_axis(observations,body[...,None,None],axis=2)[...,0,2:4]
    productive=hit&(dot(at,trace[...,DX:DY+1])>.025)
    sustained=(productive[:,2:]&productive[:,1:-1]&productive[:,:-2]&
               (body[:,2:]==body[:,1:-1])&(body[:,1:-1]==body[:,:-2]))
    fields=("started","completions","timeouts","unproductive","executed")
    stats={field:sum(getattr(m,field) for m in policy.transitions) for field in fields}
    rows=[]
    for j in range(len(body)):
        q={f"{name.lower()}_{field}":int(stats[field][j,i]) for i,name in enumerate(OPERATIONS) for field in fields}
        q.update(target_contact=int(hit[j].any()),productive_contact=int(productive[j].any()),
                 sustained_push=int(sustained[j].any()),target_contact_steps=int(hit[j].sum()),
                 productive_steps=int(productive[j].sum()))
        rows.append(q)
    return trace,rows


def profile(policy,fixture):
    trial=fixture.choose(np.array([0]))
    _,source,region=trial.phase(0)
    spec=compile(source)
    policy.start_phase(0)
    policy.profile=True
    state=np.repeat(trial.state[:,None],116,axis=1)
    actions=np.zeros((1,116,2),np.float32)
    latency=[]; monitor=Temporal.empty(1)
    fixed=np.array([0 if q is None else q for q in spec.program.fixed],np.float32)
    mask=np.array([q is not None for q in spec.program.fixed],bool)
    for tick in range(110):
        mark=time.perf_counter_ns()
        history,prior=observation_history(state,actions,tick)
        action,monitor=policy(history,prior,trial.geometry,region,spec,tick,monitor,None,"normal")
        enforce(action,fixed,mask)
        if tick>=10: latency.append((time.perf_counter_ns()-mark)*1e-6)
    policy.profile=False
    stages=np.asarray(policy.timings)[10:]
    return {"interpreter_ms":float(np.median(stages[:,0])),"physical_features_and_motor_ms":float(np.median(stages[:,1])),
            "motor_forward_ms":float(np.median(stages[:,3])) if policy.model is not None else None,
            "end_to_end_ms":float(np.median(latency)),"end_to_end_p95_ms":float(np.quantile(latency,.95)),
            "device":"local CPU", "batch":1,"samples":len(latency)}


def annotate_views(views,trace):
    for j,item in views.items(): item["instructions"]=trace[j].tolist()
    return views


def benchmark(out,available_only=False,classical_only=False):
    torch.set_num_threads(2)
    sim=Simulator()
    art=Artifacts(out)
    fixtures_full=evaluation("test",24)
    for seed in ((0,) if classical_only else (*SEEDS,0)):
        if seed:
            path=out/"checkpoints"/f"M-s{seed}-w132.pt"
            if not path.exists():
                if available_only: continue
                raise FileNotFoundError(path)
            model,cfg,step,sha=load(path)
            label=f"verified-{seed}"
            policy=Frozen(model)
        else:
            if available_only: continue
            model=None; cfg={"parameters":0,"seed":0}; step=None; sha=None
            label="matched-classical"
            policy=Frozen(executor=classical_motor)
        target=out/"evaluation"/f"{label}.json"
        if target.exists() and read(target)["frozen_hash"]==sha and (out/"instruction_traces"/f"{label}.npz").exists():
            print(f"{label}: verified frozen evaluation, resumed",flush=True)
            continue
        start=time.perf_counter()
        rows=[]; clips={}; traces={}
        for c in fixtures_full:
            save=seed in (0,1741) and (c.suite,c.name) in CAPTURE
            result,views,data=play(sim,c,label,policy,capture=(0,) if save else ())
            trace,stats=stage_metrics(policy,data)
            tag=f"{c.suite}/{c.name}/{c.physics}"
            traces[tag]=trace.astype(np.float32)
            if views: clips[tag]=annotate_views(views,trace)[0]
            rows.extend({**r,**s,"seed":seed,"controller":label,"physical_execution":True} for r,s in zip(result,stats))
        assert len(rows)==744 and all(r["planned_steps"]==0 for r in rows)
        if model is not None: assert frozen_hash(model)==sha
        receipt=art.arrays(f"instruction_traces/{label}.npz",**traces)
        latency=profile(policy,fixtures_full[0])
        art.json(f"evaluation/{label}.json",{"config":cfg,"frozen_hash":sha,"step":step,"rows":rows,"clips":clips,
                 "receipt":receipt,"latency":latency,"seconds":time.perf_counter()-start})
        print(f"{label}: {len(rows)} frozen episodes in {time.perf_counter()-start:.1f}s",flush=True)


def qwen_trials(out,seeds=SEEDS):
    art=Artifacts(out)
    original=out/"qwen/generation_records.json"
    qwen=read(original)
    generation_digest=checksum(original)
    table=fixtures()
    sim=Simulator()
    for seed in seeds:
        model,cfg,step,digest=load(out/"checkpoints"/f"M-s{seed}-w132.pt")
        saved=out/"evaluation"/f"qwen-{seed}.json"
        if saved.is_file():
            prior=read(saved)
            trace=out/prior["receipt"]["file"]
            if prior.get("generation_hash")==generation_digest and prior["frozen_hash"]==digest and trace.is_file() and checksum(trace)==prior["receipt"]["sha256"]:
                print(f"qwen-{seed}: verified programs and frozen weights, resumed",flush=True)
                continue
        started=time.perf_counter()
        rows=[]; clips={}; traces={}
        for entry in qwen["records"]:
            tag=entry["id"]
            c=table[tag].choose(np.arange(SCENES))
            if "file" not in entry:
                rows.extend({"id":int(v),"scene":scene_hash(c,i),"suite":c.suite,"family":c.name,"physics":c.physics,
                             "success":0,"physical_execution":False,"seed":seed,"controller":"qwen",
                             "generation_valid":False,"task":tag} for i,v in enumerate(c.ids))
                continue
            program=decode((out/entry["file"]).read_text())
            policy=Frozen(model,program)
            save=seed==1741
            result,views,data=play(sim,c,"qwen",policy,capture=(0,) if save else ())
            trace,stats=stage_metrics(policy,data)
            traces[tag]=trace
            if views:
                clips[tag]=annotate_views(views,trace)[0]
                for phase in clips[tag]["phases"]: phase["source"]=program.behavior
            rows.extend({**r,**s,"seed":seed,"controller":"qwen","physical_execution":True,
                         "generation_valid":True,"task":tag} for r,s in zip(result,stats))
        assert frozen_hash(model)==digest and len(rows)==qwen["descriptions"]*SCENES
        receipt=art.arrays(f"instruction_traces/qwen-{seed}.npz",**traces)
        art.json(f"evaluation/qwen-{seed}.json",{"config":cfg,"step":step,"frozen_hash":digest,"generation_hash":generation_digest,"receipt":receipt,
                 "rows":rows,"clips":clips,"seconds":time.perf_counter()-started})
        print(f"qwen-{seed}: {len(rows)} requested episodes, {len(traces)} valid task programs",flush=True)


@torch.inference_mode()
def action_changes(model,c,data,trace):
    scores=defaultdict(list)
    for tick in range(0,trace.shape[1],13):
        phase,source,regions=c.phase(tick)
        start=c.phases[phase][0]
        monitor=Temporal.empty(len(c.ids)) if tick==start else Temporal(*(data["latch"][:,tick-1,i].astype(bool) for i in range(3)))
        witness=data["contact"][:,tick-1,3].astype(bool) if tick>start else None
        state,previous=observation_history(data["observation"],data["action"],tick)
        goal=execute(compile(source),state[:,-1],c.geometry,regions,tick,monitor,witness)
        batch=Batch(state,previous,c.geometry,regions,source,tick,monitor,witness,tick-start,trace[:,tick],goal)
        normal=model(batch)[0].cpu().numpy()
        assert np.allclose(data["raw"][:,tick],normal,atol=2e-6)
        for intervention in INTERVENTIONS:
            changed=model(batch,intervention)[0].cpu().numpy()
            scores[intervention].append(float(np.abs(normal-changed).mean()))
    return {mode:float(np.mean(values)) for mode,values in scores.items()}


@torch.inference_mode()
def edit_probe(model,fixture,data):
    tick=fixture.phases[1][0]
    n=len(fixture.ids)
    _,before,old_regions=fixture.phase(tick-1)
    _,after,new_regions=fixture.phase(tick)
    history,previous=observation_history(data["observation"],data["action"],tick)
    observed=[]
    for source,regions in ((before,old_regions),(after,new_regions)):
        controller=Frozen(model)
        controller.start_phase(tick)
        action,_=controller(history,previous,fixture.geometry,regions,compile(source),tick,Temporal.empty(n),None,"normal")
        observed.append((action,controller.trace[-1]))
    (u,a),(v,b)=observed
    result=[]
    for j in range(n):
        result.append({"id":int(fixture.ids[j]),"scene":scene_hash(fixture,j),"tick":tick,
                       "body_before":int(a[j,OBJECT]),"body_after":int(b[j,OBJECT]),
                       "operation_before":OPERATIONS[int(a[j,OP])],"operation_after":OPERATIONS[int(b[j,OP])],
                       "action_mae":float(np.abs(v[j]-u[j]).mean()),
                       "correction_delta_m":float(np.linalg.norm(a[j,4:6]-b[j,4:6]))})
    return result


def causal(out):
    sim=Simulator()
    model,*_=load(out/"checkpoints/M-s1741-w132.pt")
    reference=Frozen(model)
    by=defaultdict(list); deltas=defaultdict(list)
    edits=[]
    for case in evaluation("test",24):
        if (case.suite,case.name) not in CAUSAL: continue
        c=case.choose(np.arange(6))
        rows,_,data=play(sim,c,"verified",reference)
        trace,stats=stage_metrics(reference,data)
        if c.suite=="structural_edit": edits=edit_probe(model,c,data)
        by["normal"].extend({**r,**m,"seed":1741,"mode":"normal"} for r,m in zip(rows,stats))
        for mode,mean_error in action_changes(model,c,data,trace).items(): deltas[mode].append(mean_error)
        for mode in INTERVENTIONS:
            result,_,data=play(sim,c,"verified",reference,mode)
            _,stats=stage_metrics(reference,data)
            by[mode].extend({**r,**m,"seed":1741,"mode":mode} for r,m in zip(result,stats))
    summary=[{"mode":mode,"episodes":len(by[mode]),"baseline_success":mean(by["normal"],"success"),
              "success":mean(by[mode],"success"),"same_state_action_mae":float(np.mean(deltas[mode])),
              **paired(by["normal"],by[mode])} for mode in INTERVENTIONS]
    write_csv(out/"causal_effects.csv",summary)
    write_csv(out/"causal_episodes.csv",[r for rows in by.values() for r in rows])
    write_csv(out/"structural_edit_same_state.csv",edits)


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--available-only",action="store_true")
    p.add_argument("--classical-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    benchmark(a.out,a.available_only,a.classical_only)
    if not (a.available_only or a.classical_only):
        qwen_trials(a.out)
        causal(a.out)


if __name__=="__main__": main()
