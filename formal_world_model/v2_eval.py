"""Evaluate saved V2 models under paired uncertainty, guidance, and strategy edits."""
import argparse
from dataclasses import asdict,replace
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .train import on_quota_retry,write_json
from .v2_data import HOLD_NAMES,TRAIN_NAMES,edits,episodes
from .v2_forecast import diagnostics
from .v2_model import PhysicsModel,Policy
from .v2_rollout import (PolicyMode,Tables,edited_pair,execute,representative,summarize,trace_stats)
from .v2_train import file_digest


LEVELS=(0.,.1,.2,.3,.4)
LAMBDAS=(0.,.1,.25,.5,1.,2.,5.)
MAIN=(
    PolicyMode("uniform",guidance="uniform"),
    PolicyMode("E_lightweight",guidance="unranked"),
    PolicyMode("A_compact","A"),PolicyMode("B_natural","B"),
    PolicyMode("C_formal"),PolicyMode("D_action_kl","D"),PolicyMode("X_abstract_kl","X"),
    PolicyMode("R_reduced_imitation","R"),
    PolicyMode("F_goal",guidance="formal",level=0),
    PolicyMode("G_constraints",guidance="formal",level=1),
    PolicyMode("H_process_only",guidance="formal",level=2),
    PolicyMode("H_process_constraints",guidance="formal",level=3),
    PolicyMode("I_process_action_kl","D","formal"),
    PolicyMode("X_process_abstract_kl","X","formal"),
    PolicyMode("uniform_learned_dynamics",guidance="prediction-only"),
    PolicyMode("J_privileged_oracle",guidance="oracle"),
)
MAP={mode.name:mode for mode in MAIN}


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cases",type=int,default=48)
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--mini",action="store_true")
    args=p.parse_args()
    if args.mini: args.cases=6
    return args


def save(path,value):
    packed=gzip.compress(json.dumps(value,allow_nan=False,separators=(",",":")).encode(),
                         compresslevel=5,mtime=0)
    tmp=path.with_suffix(".new")
    def act():
        tmp.write_bytes(packed)
        tmp.replace(path)
    on_quota_retry(act)


def load_models(path,sha):
    if file_digest(path)!=sha:
        raise ValueError(f"Checkpoint checksum mismatch {path}")
    state=torch.load(path,map_location="cpu",weights_only=True)
    arch=state["configuration"]["architecture"]
    core=PhysicsModel(**arch).cuda()
    core.load_state_dict(state["core"],strict=True)
    core.eval().requires_grad_(False)
    heads=nn.ModuleDict()
    for name,weights in state["heads"].items():
        head=Policy(arch["width"]).cuda()
        head.load_state_dict(weights,strict=True)
        heads[name]=head
    heads.eval().requires_grad_(False)
    return core,heads,arch,state["step"]


def paired_timings(total,groups):
    return {key:total[key] if key=="us_per_action" else total[key]/groups for key in total}


def study(core,heads,cases,mode,cache,device,split,**kwargs):
    tr,times=execute(core,heads,cases,mode,cache,device=device,**kwargs)
    return {"split":split,"mode":asdict(mode),**summarize(tr,times)},tr


def validation_lambda(core,heads,cases,cache,device):
    candidate=[]
    for value in LAMBDAS:
        mode=PolicyMode("validation_guidance",guidance="formal",strength=value)
        row,_=study(core,heads,cases,mode,cache,device,"validation")
        candidate.append({"lambda":value,**row["statistics"]})
    selected=max((row for row in candidate if row["lambda"]>0),
                 key=lambda r:(r["success"],-r["violations"],r["goal"],-r["lambda"]))
    return selected["lambda"],candidate


def edit_study(core,heads,pairs,mode,cache,device):
    seeds=[p["original"] for p in pairs]
    edited=[p["edited"] for p in pairs]
    first,tm1=execute(core,heads,seeds,mode,cache,device=device,seed=1992,retain=True)
    second,tm2=execute(core,heads,edited,mode,cache,device=device,seed=1992,retain=True)
    draws=np.random.default_rng(1992).random((108,len(first),2))
    stats=[{"label":row["label"],"seed":o.case["seed"],**edited_pair(o,e,draws[:,i,0])}
           for i,(row,o,e) in enumerate(zip(pairs,first,second))]
    f={key:float(np.mean([r[key] for r in stats])) for key in stats[0] if key not in ("label","seed")}
    f["n"]=len(stats)
    return {"mode":asdict(mode),"statistics":f,"cases":stats,"timing":{"original":tm1,"edited":tm2}},(first,second)


def diversity(core,heads,cases,mode,cache,device,repeats=6,seed=8850):
    active=cases[:min(len(cases),12)]
    copies=[case for case in active for _ in range(repeats)]
    variant=replace(mode,sample=True)
    actual,timing=execute(core,heads,copies,variant,cache,device=device,seed=seed)
    results=[]
    for i,case in enumerate(active):
        simulations=actual[i*repeats:(i+1)*repeats]
        stats=[trace_stats(row) for row in simulations]
        successes=[row for row,metrics in zip(simulations,stats) if metrics["success"]]
        distinct=len({tuple(row.actions) for row in successes})
        paths=len({tuple(p.agent for p in row.observations) for row in successes})
        recoveries=len({tuple(row.actions[j+1:j+6]) for row in successes
                        for j,(a,event) in enumerate(zip(row.actions,row.events))
                        if a<4 and event<36 and event//4!=a+1})
        results.append({"seed":case["seed"],"successful_trials":len(successes),"distinct_successful_actions":distinct,
                        "distinct_successful_paths":paths,"distinct_successful_recoveries":recoveries,
                        "unique_given_success":distinct/len(successes) if successes else None,
                        "action_entropy":float(np.mean([s["entropy"] for s in stats]))})
    aggregate={}
    for key in results[0]:
        if key=="seed": continue
        valid=[r[key] for r in results if r[key] is not None]
        aggregate[key]=float(np.mean(valid)) if valid else None
    return {"mode":asdict(mode),"repeats":repeats,"layouts":len(active),"statistics":aggregate,
            "cases":results,"timing":timing}


def save_examples(bank,items,mode):
    for desc,condition in (("neural-only-failure",lambda x,s:mode=="C_formal" and not s["success"]),
                           ("symbolic-only-failure",lambda x,s:mode=="E_lightweight" and not s["success"]),
                           ("hybrid-recovery",lambda x,s:mode=="H_process_constraints" and s["success"]
                            and s["recovered_in_5"]>0 and x.case["noise"]>0),
                           ("process-success",lambda x,s:mode=="H_process_only" and s["success"]),
                           ("prediction-error-with-failure",lambda x,s:mode=="H_process_constraints"
                            and not s["success"] and x.first_prediction is not None
                            and int(np.argmax(x.first_prediction["predicted_future_distributions"][x.actions[0]]))!=x.events[0])):
        if desc in bank:
            continue
        for x in items:
            if condition(x,trace_stats(x)):
                bank[desc]=representative(x,mode,desc)
                break


def run(args):
    t0=time.perf_counter()
    folder=args.output.resolve()
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Evaluation uses exactly one H200")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    manifests=json.loads((folder/"checkpoint_manifest.json").read_text())["trained_checkpoints"]
    seeds=args.seeds or [row["seed"] for row in manifests]
    if not seeds or not set(seeds)<={r["seed"] for r in manifests}:
        raise RuntimeError("Missing requested trained checkpoints")
    excluded=set((folder/"train_layout_hashes.txt").read_text().splitlines())
    excluded.update((folder/"validation_layout_hashes.txt").read_text().splitlines())
    val=episodes(28 if not args.mini else 6,923211,TRAIN_NAMES,.2,excluded=excluded)
    excluded.update(x["signature"] for x in val)
    iid=episodes(args.cases,843027,TRAIN_NAMES,.0,excluded=excluded)
    excluded.update(x["signature"] for x in iid)
    comp=episodes(args.cases,810026,HOLD_NAMES,.0,excluded=excluded)
    excluded.update(x["signature"] for x in comp)
    edit_ood=edits(10 if not args.mini else 2,942016,.3,True,excluded)
    excluded.update(x["original"]["signature"] for x in edit_ood)
    edit_known=edits(10 if not args.mini else 2,924516,.1,False,excluded)
    excluded.update(x["original"]["signature"] for x in edit_known)
    forecast_cases=episodes(26 if not args.mini else 6,947126,HOLD_NAMES,.3,True,excluded=excluded)
    write_json(folder/"evaluation_cases.json",{"iid":iid,"composition":comp,"validation":val,
                                              "edits_unseen_physics":edit_ood,"edits_seen_physics":edit_known,
                                              "forecast_unseen":forecast_cases})
    device=torch.device("cuda")
    all_examples={}
    durations=[]
    for seed in seeds:
        started=time.perf_counter()
        result_path=folder/f"evaluation-{seed}.json.gz"
        if result_path.exists():
            with gzip.open(result_path,"rt") as stream:
                saved=json.load(stream)
            durations.append(saved["seconds"])
            all_examples.update({key:value for key,value in saved["media"].items() if key not in all_examples})
            print(f"EVAL_RESUME_SKIP {seed}",flush=True)
            continue
        record=next(r for r in manifests if r["seed"]==seed)
        core,heads,arch,steps=load_models(folder/record["final"]["file"],record["final"]["sha256"])
        torch.manual_seed(seed+891)
        random_core=PhysicsModel(**arch).cuda().eval().requires_grad_(False)
        cache=Tables()
        selected,val_rows=validation_lambda(core,heads,val,cache,device)
        raw=[]; examples={}; edit_results=[]; diverse=[]; forecasts={}
        for noise in LEVELS:
            grid=[{**c,"noise":noise} for c in (*iid,*comp)]
            for original in MAIN:
                mode=replace(original,strength=selected) if original.guidance in ("formal","prediction-only") else original
                keep=seed==seeds[0] and mode.name in ("C_formal","E_lightweight","H_process_constraints","H_process_only")
                tr,times=execute(core,heads,grid,mode,cache,device=device,retain=keep)
                for split,chunk in (("iid",tr[:len(iid)]),("composition",tr[len(iid):])):
                    result=summarize(chunk,paired_timings(times,2))
                    raw.append({"suite":split,"noise":noise,"physics":"seen_family","mode":asdict(mode),**result})
                    if keep and split=="composition": save_examples(examples,chunk,mode.name)
            exemplar=next(r for r in raw if r["suite"]=="composition" and r["noise"]==noise and r["mode"]["name"]=="H_process_constraints")
            print(f"EVAL_NOISE seed={seed} noise={noise:.1f} composition_hybrid={exemplar['statistics']['success']:.3f}",flush=True)
        unseen=[{**r,"noise":.3,"held":True} for r in comp]
        for variant in (*MAIN,PolicyMode("random_dynamics",guidance="random"),
                        PolicyMode("generic_reward",guidance="generic"),PolicyMode("numeric_rules",guidance="numeric"),
                        PolicyMode("matched_confidence",guidance="confidence"),PolicyMode("risk_sd",guidance="formal",risk=.65)):
            mode=replace(variant,strength=selected) if variant.guidance not in ("none","uniform","unranked","oracle") else variant
            row,tr=study(core,heads,unseen,mode,cache,device,"unseen_physics",random_core=random_core)
            raw.append({**row,"suite":"composition","noise":.3,"physics":"unseen_family"})
            if seed==seeds[0]: save_examples(examples,tr,mode.name)
        limited=unseen[:min(20,len(unseen))]
        for variant in (PolicyMode("matched_3step_confidence",guidance="confidence",horizon=3),
                        PolicyMode("learned_3step",guidance="formal",horizon=3),
                        PolicyMode("learned_1step_small",guidance="formal")):
            mode=replace(variant,strength=selected)
            row,_=study(core,heads,limited,mode,cache,device,"horizon_control")
            raw.append({**row,"suite":"horizon_control","noise":.3,"physics":"unseen_family"})
        if not args.mini:
            partial=[{**r,"radius":2} for r in unseen]
            for name in ("C_formal","G_constraints","H_process_constraints","I_process_action_kl"):
                variant=MAP[name]
                mode=replace(variant,strength=selected) if variant.guidance=="formal" else variant
                row,_=study(core,heads,partial,mode,cache,device,"partial_observable")
                raw.append({**row,"suite":"partial_observable","noise":.3,"physics":"unseen_family"})
        for h in ("C","D"):
            for strength in LAMBDAS:
                mode=PolicyMode(f"sweep_{h}",h,"formal",strength=strength)
                row,_=study(core,heads,unseen,mode,cache,device,"guidance_sweep")
                raw.append({**row,"suite":"guidance_sweep","noise":.3,"physics":"unseen_family"})
        for pair_suite,pairs,nois in (("seen_physics",edit_known,.1),("unseen_physics",edit_ood,.3)):
            for name in ("A_compact","B_natural","C_formal","D_action_kl","G_constraints","H_process_constraints",
                         "I_process_action_kl","X_process_abstract_kl","J_privileged_oracle"):
                variant=MAP[name]
                mode=replace(variant,sample=True,strength=selected if variant.guidance=="formal" else variant.strength)
                row,(before,after)=edit_study(core,heads,pairs,mode,cache,device)
                edit_results.append({**row,"suite":pair_suite,"noise":nois})
                if "frozen-edit-before" not in examples and name=="H_process_constraints" and pair_suite=="unseen_physics":
                    idx=next((i for i,x in enumerate(row["cases"]) if x["appropriate_change"]),None)
                    if idx is not None:
                        examples["frozen-edit-before"]=representative(before[idx],name,"frozen-edit-before")
                        examples["frozen-edit-after"]=representative(after[idx],name,"frozen-edit-after")
        for name in ("C_formal","D_action_kl","X_abstract_kl","G_constraints","H_process_constraints","I_process_action_kl",
                     "X_process_abstract_kl"):
            variant=MAP[name]
            mode=replace(variant,strength=selected if variant.guidance=="formal" else variant.strength)
            diverse.append(diversity(core,heads,unseen,mode,cache,device))
        for noise in LEVELS:
            cases=[{**row,"noise":noise,"held":False} for row in forecast_cases]
            forecasts[f"seen_{noise}"]=diagnostics(core,cases,device)
        forecasts["unseen_0.3"]=diagnostics(core,forecast_cases,device)
        cap=[]
        intermediate,inter_heads,_,early=load_models(folder/record["intermediate"]["file"],record["intermediate"]["sha256"])
        for label,core_now,heads_now,count in (("intermediate",intermediate,inter_heads,early),("final",core,heads,steps)):
            for name in ("C_formal","H_process_constraints"):
                variant=MAP[name]
                mode=replace(variant,strength=selected) if variant.guidance=="formal" else variant
                row,_=study(core_now,heads_now,unseen,mode,cache,device,"capacity")
                row["stage"]=label
                row["step"]=count
                cap.append(row)
                edits_row,_=edit_study(core_now,heads_now,edit_ood[:24],replace(mode,sample=True),cache,device)
                cap[-1]["edit_success"]=edits_row["statistics"]["edited_success"]
            score=diagnostics(core_now,forecast_cases[:min(12,len(forecast_cases))],device)
            for row in cap[-2:]:
                row["calibration"]=next(x for x in score["history"] if x["history"]=="32")
        del intermediate,inter_heads
        seconds=time.perf_counter()-started
        save(result_path,{"seed":seed,"selected_lambda":selected,"validation":val_rows,
                          "primary":raw,"edits":edit_results,"diversity":diverse,
                          "dynamics":forecasts,"capability":cap,"media":examples,"seconds":seconds})
        all_examples.update({key:value for key,value in examples.items() if key not in all_examples})
        durations.append(seconds)
        print(f"EVALUATED seed={seed} selected_lambda={selected} seconds={seconds:.1f}",flush=True)
    save(folder/"representative_rollouts.json.gz",all_examples)
    write_json(folder/"evaluation_complete.json",{"job":os.getenv("SLURM_JOB_ID"),"seeds":seeds,
        "seconds":time.perf_counter()-t0,"seed_seconds":durations,"gpu":torch.cuda.get_device_name(),
        "cases_per_split":args.cases,"representatives":list(all_examples)})


if __name__=="__main__":
    run(arguments())
