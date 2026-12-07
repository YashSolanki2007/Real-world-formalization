"""Frozen policy evaluation on paired programs, layouts, and dynamics."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import time

import numpy as np
import torch

from ..train import write_json
from ..v2_protocol import simulation_scope
from .data import (DATA_SEED,PROGRAMS,TEST_SEED,TRAIN,VALID_SEED,dataset,encode_condition,observe,
                   scenarios,update_history)
from .language import COLORS,Condition,Machine,compile_program
from .model import select
from .runner import (PHYSICS,aggregate,compressed,evaluate,initial,load_checkpoint,load_json,
                     neural_fields,tables,to_gpu,validation)
from .world import BAD_DELIVERY,PROHIBITED,actual_metrics,violations


def measurements(rows):
    return {**aggregate(rows),"n":len(rows),
            "op_episodes":[sum(r["op_attempts"][i]>0 for r in rows) for i in range(1,5)],
            "op_episodes_completed":[sum(r["op_completion"][i]>0 for r in rows) for i in range(1,5)],
            "operation_attempts":[sum(r["op_attempts"][i] for r in rows) for i in range(1,5)],
            "operation_completions":[sum(r["op_completion"][i] for r in rows) for i in range(1,5)]}


def shortened(rows):
    return [{k:r[k] for k in ("hash","success","goal","violation","steps") } for r in rows]


def metrics(label,physics,rows,time_info,**settings):
    return {"suite":label,"noise":physics[0],"held_physics":physics[1],"independent_physics":physics[2],
            **settings,"metrics":measurements(rows),"timing":time_info,"cases":shortened(rows)}


def edit_stats(pairs,left,right,physics,seed=3741):
    uniforms=np.random.default_rng(seed).random((108,len(pairs),2))
    rows=[]
    for j,(case,original,edited) in enumerate(zip(pairs,left,right)):
        w=initial(case,physics)
        old,new=PROGRAMS[case["key"]],PROGRAMS[case["paired"]]
        w.program=new
        o=w.observe()
        with simulation_scope("execute"):
            for i,a in enumerate(original["actions"]):
                o,_=w.step(a,float(uniforms[i,j,0]))
        old_pass=actual_metrics(o,new)[0]
        common=tuple(rule for rule in old.rules if rule in new.rules)
        observation=replace(w.observe(),flags=edited["retained_flags"]&~BAD_DELIVERY&~PROHIBITED)
        keep=not violations(observation,replace(new,rules=common))
        if any("NO_"+c in common for c in COLORS):
            keep=keep and not bool(edited["retained_flags"]&PROHIBITED)
        rows.append({"label":case["label"],"hash":case["hash"],"original_success":original["success"],
              "edited_success":edited["success"],"edited_compliance":1-edited["violation"],
              "edited_goal":edited["goal"],"shared_constraints_retained":int(keep),
              "intended_change":int(edited["success"] and not old_pass and edited["actions"]!=original["actions"]),
              "any_change":int(edited["actions"]!=original["actions"]),
              "operation_outcomes":edited["op_completion"]})
    return {"noise":physics[0],"held_physics":physics[1],
            "cases":rows,"metrics":{k:float(np.mean([r[k] for r in rows]))
                                   for k in rows[0] if k not in ("label","hash","operation_outcomes")},
            "extra_demos":0,"gradient_updates":0}


@torch.inference_mode()
def latency(model,cases,enc,mode,level=3):
    output=[]
    for number in (1,min(32,len(cases))):
        current=cases[:number]
        worlds=[initial(case,(0.,False,False)) for case in current]
        obs=[w.observe() for w in worlds]
        keys=[case["key"] for case in current]
        sources=[PROGRAMS[k].source for k in keys]
        for _ in range(3):
            for raw in sources: compile_program(raw)
        start=time.perf_counter()
        for _ in range(10):
            for raw in sources: compile_program(raw)
        start_us=(time.perf_counter()-start)*1e5/number
        programs=[PROGRAMS[k] for k in keys]
        hist=[[(1,o.surface[o.agent]+1,1)] for o in obs]
        for _ in range(6):
            batch=neural_fields(obs,hist,[Machine(p).condition(o) for p,o in zip(programs,obs)],keys,enc,model.variant)
            with torch.autocast("cuda",dtype=torch.bfloat16): select(model(batch,level))
        torch.cuda.synchronize()
        n=36
        neural=interpreter=inputs=selection=0.0
        begin=time.perf_counter()
        for _ in range(n):
            t=time.perf_counter()
            cond=[Machine(p).condition(o) for p,o in zip(programs,obs)] if model.variant in "DNL" else [Condition(0)]*number
            interpreter+=time.perf_counter()-t
            t=time.perf_counter()
            batch=neural_fields(obs,hist,cond,keys,enc,model.variant)
            torch.cuda.synchronize()
            inputs+=time.perf_counter()-t
            t=time.perf_counter()
            with torch.autocast("cuda",dtype=torch.bfloat16): raw=model(batch,level)
            torch.cuda.synchronize()
            neural+=time.perf_counter()-t
            t=time.perf_counter()
            action,probs=select(raw)
            action.cpu()
            torch.cuda.synchronize()
            selection+=time.perf_counter()-t
        wall=time.perf_counter()-begin
        output.append({"batch":number,"warm_iterations":n,"parse_verify_us_per_program":start_us,
                  "interpreter_us":interpreter*1e6/(n*number),"tensor_us":inputs*1e6/(n*number),
                  "neural_us":neural*1e6/(n*number),"select_us":selection*1e6/(n*number),
                  "end_to_end_us_per_action":wall*1e6/(n*number),"decisions_per_second":n*number/wall,
                  "gpu_peak_mib":torch.cuda.max_memory_allocated()/2**20})
    return output


def teacher_cases(cases,physics):
    rng=np.random.default_rng(81541)
    rows=[]
    for case in cases:
        world=initial(case,physics)
        prog=PROGRAMS[case["key"]]
        machine=Machine(prog)
        history=[]
        obs=world.observe()
        cond=machine.condition(obs)
        for _ in range(78):
            if not cond.op: break
            with simulation_scope("data"):
                expert=world.teacher(cond,rng)
                nxt,event=world.step(expert,float(rng.random()))
            from .data import IDS
            grid,state,h=observe(obs,history)
            rows.append({"grid":grid,"state":state,"history":h,"condition":encode_condition(cond),
                         "program":IDS[case["key"]],"expert":expert})
            update_history(history,obs,expert,event)
            obs=nxt
            cond=machine.condition(obs)
    return to_gpu({k:np.stack([r[k] for r in rows]) for k in rows[0]})


@torch.inference_mode()
def paired_condition_sensitivity(model,cases,enc):
    keys=[r["key"] for r in cases]
    obs=[initial(r,(0.,False,False)).observe() for r in cases]
    cond=[Machine(PROGRAMS[k]).condition(o) for k,o in zip(keys,obs)]
    from .runner import intervention
    def infer(c):
        batch=neural_fields(obs,[[] for _ in obs],c,keys,enc,model.variant)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return model(batch).float().softmax(-1)
    normal=infer(cond)
    values={}
    for mode in ("null","shuffle","operation","argument","pc"):
        probs=infer(intervention(cond,obs,mode))
        values[mode]={"mean_total_variation":float((normal-probs).abs().sum(-1).mean()*.5),
                      "argmax_change_rate":float((normal.argmax(-1)!=probs.argmax(-1)).float().mean())}
    return values


def run(folder,mini):
    start=time.perf_counter()
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Run on one H200")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    records=load_json(folder/"checkpoint_manifest.json")["runs"]
    indexes=load_json(folder/"evaluation_cases.json.gz")
    sel=load_json(folder/"selection.json")
    suites=indexes["suites"]
    if not mini and "iid_selection" not in indexes:
        # The raw catalog is ordered by complexity. Balance simple and ordered task
        # families before any final evaluation rather than taking the first 48 keys.
        excluded=set(load_json(folder/"train_layouts.json.gz"))
        excluded.update(r["hash"] for rows in suites.values() for r in rows)
        excluded.update(r["hash"] for rows in indexes["edits"].values() for r in rows)
        for count,seed,is_primitive in ((400,VALID_SEED,False),(3000,DATA_SEED+17,True)):
            unused,hashes,_=dataset(count,seed,4,is_primitive)
            del unused
            excluded.update(hashes)
        rng=np.random.default_rng(TEST_SEED+231)
        simple=[k for k in TRAIN if len({color for color,_,_ in PROGRAMS[k].tasks})==1]
        ordered=[k for k in TRAIN if k not in simple]
        n=len(suites["iid"])
        choices=list(rng.choice(simple,n//2,replace=n//2>len(simple)))+list(
                    rng.choice(ordered,n-n//2,replace=n-n//2>len(ordered)))
        rng.shuffle(choices)
        indexes["iid_selection"]={"seed":TEST_SEED+232,"singleton_color":n//2,"ordered_multicolor":n-n//2,
                                  "validation":"initial predeclared pilot cases unchanged"}
        suites["iid"]=scenarios(n,TEST_SEED+232,choices,excluded)
        summary=load_json(folder/"dataset_manifest.json")
        summary["iid_selection"]=indexes["iid_selection"]
        write_json(folder/"dataset_manifest.json",summary)
        compressed(folder/"evaluation_cases.json.gz",indexes)
    enc=tables()
    teacher_iid=teacher_cases(suites["iid"][:24],(.0,False,False))
    teacher_ood=teacher_cases(suites["composition"][:24],(.3,True,False))
    edit_cases=[{**case,"label":label} for label,cases in indexes["edits"].items() for case in cases]
    chosen=100 if mini else 500
    media={}
    for r in records:
        cfg=r["configuration"]
        model_name=cfg["model"]
        phase=cfg["phase"]
        out=folder/f"eval-{r['name']}.json.gz"
        if out.exists():
            existing=load_json(out)
            media.update({k:v for k,v in existing["media"].items() if k not in media})
            continue
        begin=time.perf_counter()
        model=load_checkpoint(folder,r["final"],cfg)
        torch.cuda.reset_peak_memory_stats()
        primary=phase=="primary"
        small=cfg["size"]==chosen
        primary_medium=primary and small
        mode="numeric" if model_name=="N" else "standard"
        level=4 if model_name=="L" else 3
        items=[]
        edited=[]
        saved_media={}
        constraints={}
        clockwork=[]
        physics=((0.,False,False),(.3,True,False))
        if primary:
            physics=PHYSICS if (small or model_name in "AD") and not mini else physics
        elif not small:
            physics=physics[:1]
        for p in physics:
            for suite in ("iid","composition","arguments"):
                if suite=="arguments" and (not small or p not in ((0.,False,False),(.3,True,False))):
                    continue
                keep=primary_medium and cfg["seed"]==1741 and p in ((0.,False,False),(.3,True,False))
                rows,clock=evaluate(model,suites[suite],enc,p,mode=mode,retain=keep,level=level)
                items.append(metrics(suite,p,rows,clock,intervention="none",stage="final"))
                if keep and model_name in "AD":
                    for flag in (1,0):
                        tag=f"{model_name}-{'success' if flag else 'failure'}"
                        candidate=next((q for q in rows if q["success"]==flag),None)
                        if candidate and tag not in saved_media:
                            saved_media[tag]=candidate
                    if model_name=="D" and p[1] and "stochastic-recovery" not in saved_media:
                        candidate=next((q for q in rows if q["success"] and q["failed_pickups"]>0),None)
                        if candidate: saved_media["stochastic-recovery"]=candidate
        if primary_medium or phase in ("numeric","learned_hierarchy","extra_features","token_baseline","primitive"):
            for p in ((.1,False,False),(.3,True,False)):
                keep=primary_medium and model_name=="D" and cfg["seed"]==1741 and p[1]
                first,_=evaluate(model,edit_cases,enc,p,mode=mode,seed=3741,samples=True,retain=keep,level=level)
                second,_=evaluate(model,edit_cases,enc,p,mode=mode,seed=3741,samples=True,edited=True,retain=keep,level=level)
                row=edit_stats(edit_cases,first,second,p)
                edited.append(row)
                if keep:
                    idx=next((i for i,x in enumerate(row["cases"]) if x["intended_change"]),None)
                    if idx is not None:
                        saved_media["edit-original"]=first[idx]
                        saved_media["edit-modified"]=second[idx]
        if primary_medium and model_name=="D":
            for intervention in ("null","shuffle","operation","argument","pc","equivalent"):
                rows,clock=evaluate(model,suites["composition"],enc,(.3,True,False),mode=intervention)
                items.append(metrics("composition",(.3,True,False),rows,clock,intervention=intervention,stage="final"))
            rows,clock=evaluate(model,suites["composition"],enc,(0.,False,False),level=1)
            items.append(metrics("composition",(0.,False,False),rows,clock,intervention="no_runtime_condition",stage="final"))
            constraints=paired_condition_sensitivity(model,suites["composition"],enc)
        if primary:
            clockwork=latency(model,suites["iid"],enc,mode,level)
        forecast={"iid":validation(model,teacher_iid,enc),"composition_ood":validation(model,teacher_ood,enc)}
        mid=[]
        for saved in r["intermediate"]:
            old=load_checkpoint(folder,saved,cfg)
            for suite in ("iid","composition"):
                p=(0.,False,False)
                rows,clock=evaluate(old,suites[suite],enc,p)
                mid.append(metrics(suite,p,rows,clock,intervention="none",stage="intermediate",step=saved["step"]))
            del old
        payload={"name":r["name"],"configuration":cfg,"parameters":r["parameters"],"rows":items,
                 "edits":edited,"condition_sensitivity":constraints,"latency":clockwork,
                 "teacher":forecast,"intermediate":mid,"media":saved_media,"seconds":time.perf_counter()-begin}
        compressed(out,payload)
        media.update({k:v for k,v in saved_media.items() if k not in media})
        print(f"SCORED {r['name']} rows={len(items)} elapsed={payload['seconds']:.1f}",flush=True)
    oracle=[]
    for p in (PHYSICS if not mini else ((0.,False,False),(.3,True,False))):
        for suite in ("iid","composition"):
            rows,cl=evaluate(None,suites[suite],enc,p)
            oracle.append(metrics(suite,p,rows,cl,intervention="none",stage="oracle"))
    compressed(folder/"oracle.json.gz",oracle)
    compressed(folder/"representative_rollouts.json.gz",media)
    write_json(folder/"evaluation_complete.json",{"seconds":time.perf_counter()-start,
               "job":os.getenv("SLURM_JOB_ID"),"workload_count":len(records),"media":list(media),
               "gpu":torch.cuda.get_device_name(),"pilot":mini})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mini",action="store_true")
    args=parser.parse_args()
    run(args.output.resolve(),args.mini)
