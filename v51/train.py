"""Stage V5.1 pilots and replicated semantic experiments."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from .data import SEEDS,SPLITS,TASKS,generate,edit_examples,signature_comparison
from .language import CODE,OPS,STRUCTURE
from .models import SCALE,build,count,loss,schedule,aligned

MATRIX={"A":("flat",False,False,False),"B":("flat",True,False,False),"C":("flat",True,False,True),
        "D":("ast",False,False,False),"E":("ast",True,False,False),"F":("ast",True,False,True),
        "G":("recursive",True,False,True),"H":("recursive",True,False,False),
        "I":("recursive",True,True,False),"J":("recursive",False,True,False),
        "K":("ast",True,True,False),"L":("ast",False,True,False),
        "R":("routed",True,False,False),"S":("routed",True,False,True),
        "T":("routed",False,True,False),"U":("routed",True,True,False),
        "V":("routed",False,False,False),"W":("routed",True,True,False)}
TRAIN_SEEDS=(1741,2647,3571)
STRUCTURAL=("operations","trees","composition","depth","bindings","condition","counterfactual","equivalence")
INPUT_FIELDS=("ids","numbers","ops","child","literal","depth","scope","task","roots","schedule")

def model_inputs(batch):
    return {name:batch[name] for name in INPUT_FIELDS if name in batch}

class BatchSource:
    def __init__(self,data,device):
        self.raw=data
        self.device=device
        self.tensor={k:torch.from_numpy(v).to(device) for k,v in data.items() if k not in ("hash","shape")}
        self.length=np.count_nonzero(data["ids"],axis=1)
        self.node=np.count_nonzero(data["ops"],axis=1)+1
    def sample(self,index,arch):
        ix=torch.from_numpy(np.asarray(index,dtype=np.int64)).to(self.device)
        max_nodes=int(self.node[index].max())
        max_tokens=int(self.length[index].max())
        data={}
        for k,v in self.tensor.items():
            if k in ("ids","numbers"): v=v[:,:max_tokens]
            elif k in ("ops","child","literal","depth","scope","kind","values","rank","branch"): v=v[:,:max_nodes]
            data[k]=v.index_select(0,ix)
        if arch in ("recursive","routed"):
            data["schedule"]=schedule(self.raw["depth"][index,:max_nodes],self.raw["ops"][index,:max_nodes],self.device)
        return data
    def __len__(self): return len(self.length)

def gpu_info(device):
    if device!="cuda": return {"device":device}
    result={"device":torch.cuda.get_device_name(),"peak_memory_mib":torch.cuda.max_memory_allocated()/2**20}
    try:
        ident=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0]
        output=subprocess.check_output(["nvidia-smi","-i",ident,"--query-gpu=utilization.gpu",
                   "--format=csv,noheader,nounits"],text=True,timeout=3)
        result["gpu_utilization_sample"]=int(output.strip())
    except (OSError,ValueError,subprocess.SubprocessError): pass
    return result

def digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def doubles(output,kind):
    return np.where(kind,output["answer_bool"]>0,SCALE*output["answer_num"])

def group_accuracy(data,guess):
    expected=data["answers"]
    valid=data["roots"]!=0
    mask=data["answer_kind"].astype(bool)
    err=np.abs(guess-expected)
    tolerance=np.maximum(.10,.05*np.abs(expected))
    binary=np.abs(guess-expected)<.01
    correct=np.where(mask,binary,err<=.10)
    relative=np.where(mask,binary,err<=tolerance)
    return (correct|~valid).all(1),(relative|~valid).all(1),err

@torch.inference_mode()
def evaluate(model,pool,arch,events=False,with_rows=False):
    model.eval()
    guesses=[]
    structure=[]
    details=[]
    for start in range(0,len(pool),128):
        ix=np.arange(start,min(start+128,len(pool)))
        b=pool.sample(ix,arch)
        out=model(model_inputs(b),events=events)
        predicted={k:out[k].float().cpu().numpy() for k in ("answer_num","answer_bool","structure")}
        guess=doubles(predicted,pool.raw["answer_kind"][ix].astype(bool))
        guesses.append(guess)
        structure.append(predicted["structure"]>0)
        if events:
            y=aligned(b,arch,out)
            vt=(y["rank"]>=0)&(y["ops"]!=CODE["CALL"])
            nb=torch.where(y["kind"].bool(),out["binary"]>0,out["number"].float()*SCALE)
            uv=(nb-y["values"]).abs()
            npred=out["operation"].argmax(-1)
            wrong=(npred!=y["ops"])&(y["rank"]>=0)
            branch_error=((out["branch"]>0)!=(y["branch"]==1))&(y["branch"]>=0)
            num_first=torch.where((uv>.10)&vt,y["rank"],10000).min(1).values
            op_first=torch.where(wrong,y["rank"],10000).min(1).values
            for k in range(len(ix)):
                n1=int(num_first[k]); n2=int(op_first[k])
                details.append({"first_wrong_value":n1 if n1<10000 else -1,
                  "first_wrong_operation":n2 if n2<10000 else -1,
                  "value_steps":int(vt[k].sum()),"semantic_step_mae":float((uv[k]*vt[k]).sum()/vt[k].sum().clamp_min(1)),
                  "operation_steps":int((y["rank"][k]>=0).sum()),
                  "operation_error_fraction":float(wrong[k].sum()/(y["rank"][k]>=0).sum().clamp_min(1)),
                  "branch_count":int((y["branch"][k]>=0).sum()),"incorrect_branch_count":int(branch_error[k].sum())})
    guess=np.concatenate(guesses)
    structural=np.concatenate(structure)
    expected=pool.raw["answers"]
    correct,relative,error=group_accuracy(pool.raw,guess)
    result={"accuracy":float(correct.mean()),"relative_accuracy":float(relative.mean()),
            "mae":float(error[pool.raw["roots"]!=0].mean()),"count":len(pool),
            "structure_accuracy":float(np.mean(structural==pool.raw["structure"]))}
    result["levels"]={str(k):float(correct[pool.raw["level"]==k].mean()) for k in np.unique(pool.raw["level"])}
    if not with_rows: return result,guess,structural
    rows=[]
    for i,ok in enumerate(correct):
        n=(pool.raw["roots"][i]!=0)
        vals=expected[i,n]
        row={"i":i,"task":TASKS[pool.raw["task"][i]],"task_id":int(pool.raw["task"][i]),
             "level":int(pool.raw["level"][i]),"correct":int(ok),"relative_correct":int(relative[i]),
             "answer":vals.tolist(),"prediction":guess[i,n].tolist(),
             "abs_error":float(error[i,n].mean()),
             "nonzero_relative_error":None if not np.any(np.abs(vals)>=.1) else
                    float(np.mean(error[i,n][np.abs(vals)>=.1]/np.abs(vals[np.abs(vals)>=.1]))),
             "bool_query":bool(pool.raw["answer_kind"][i,0]),"length":int(pool.length[i]),
             "depth":int(pool.raw["depth"][i].max()),"composition_depth":int(pool.raw["scope"][i].max()),
             "known_unknown_correct":int(np.array_equal(pool.raw["structure"][i,:4],structural[i,:4])),
                              "is_novel_ast":bool(pool.raw["novel"][i]) if "novel" in pool.raw else None,
                 "structure_expected":pool.raw["structure"][i].tolist(),"structure_predicted":structural[i].tolist(),
                 "structural_accuracy":float(np.mean(pool.raw["structure"][i]==structural[i]))}
        if details: row.update(details[i])
        rows.append(row)
    return result,guess,structural,rows

@torch.inference_mode()
def explain(model,pool,arch,sources,rows):
    failure=next((x["i"] for x in rows if not x["correct"]),0)
    success=next((x["i"] for x in rows if x["correct"] and x["depth"]>=3),0)
    ret={}
    for label,i in (("failure",failure),("success",success)):
        b=pool.sample(np.array([i]),arch)
        out=model(model_inputs(b),events=True)
        expect=aligned(b,arch,out)
        info=[]
        details=[t.cpu().numpy()[0] for t in (out["number"],out["binary"],out["operation"].argmax(-1))]
        for j in np.flatnonzero(expect["rank"].cpu().numpy()[0]>=0):
            k=int(expect["kind"][0,j])
            v=float(expect["values"][0,j])
            raw=float(details[1][j]>0) if k else float(details[0][j]*SCALE)
            info.append({"step":int(expect["rank"][0,j]),"operation":OPS[int(expect["ops"][0,j])],
                         "predicted_operation":OPS[int(details[2][j])],"expected":v,"predicted":raw,
                         "correct":abs(v-raw)<=.1,"node":int(j)})
        ret[label]={"program":sources[i],"row":rows[i],"trace":sorted(info,key=lambda k:k["step"])}
    return ret

def fit(style,seed,args,art,pool,gate,bench,edits):
    key=style.split(":")[0]
    arch,trace_on,structure,curr= MATRIX[key]
    scale=args.size
    numerics=style.split(":")[1] if ":" in style else args.numerics
    if arch=="routed": width={"small":240,"10m":600,"50m":1320}[scale]
    elif arch=="recursive": width={"small":208,"10m":512,"50m":1152}[scale]
    else: width={"small":160,"10m":448,"50m":960}[scale]
    layers=3 if arch in ("recursive","routed") else 4
    label=f"{key}-{scale}-{numerics}-s{seed}"
    torch.manual_seed(seed)
    model=build(arch,width,layers,numerics).to(args.device)
    if args.device=="cuda": torch.cuda.reset_peak_memory_stats()
    params=count(model)
    numeric_stats=None
    if numerics=="normalized":
        from v5.dsl import VOCAB
        entries=pool.raw["numbers"][pool.raw["ids"]==VOCAB["NUMBER"]]
        numeric_stats={"training_literal_mean":float(entries.mean()),"training_literal_std":float(entries.std())}
        encoder=model.number if hasattr(model,"number") else model.num
        encoder.center.fill_(numeric_stats["training_literal_mean"])
        encoder.spread.fill_(max(.001,numeric_stats["training_literal_std"]))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.008,fused=args.device=="cuda")
    rng=np.random.default_rng(seed+381723)
    levels=pool.raw["level"]
    active=1 if curr else 9
    duration=0.
    passed=[]
    logged=[]
    distinct=np.zeros(len(pool),bool)
    samples=0
    best_gate=-1.
    best=None
    wall=time.perf_counter()
    since=time.perf_counter()
    every=args.gate_every
    row={"id":label,"architecture":arch,"model":key,"width":width,"layers":layers,"size":scale,
         "seed":seed,"parameters":params,"numerics":numerics,"trace_supervision":trace_on,
         "structure_supervision":structure,"curriculum":curr,"training_examples":len(pool),
         "batch":args.batch,"steps":args.steps,"gate_threshold":.95,"gate_every":every,
         "train_profile":args.train_profile,
         "stage":args.stage,"learning_rate":args.lr,"gate_selection":"final checkpoint",
                           "operator_local_supervision":key=="W","numeric_training_statistics":numeric_stats,
         "precision":"BF16 autocast" if args.device=="cuda" else "FP32"}
    print(f"START {label} parameters={params} updates={args.steps}",flush=True)
    art.json(f"configs/{label}.json",row)
    interval=[]
    for step in range(args.steps+1):
        if step%every==0 or step==args.steps:
            if args.device=="cuda": torch.cuda.synchronize()
            duration+=time.perf_counter()-since
            valid,_,_=evaluate(model,gate,arch)
            level_accuracy=valid["levels"].get(str(active),0.)
            prior=[valid["levels"].get(str(k),0.) for k in range(1,active+1)]
            achieved=min(prior)>=.95
            history={"step":step,"available_level":active,"gate_level_accuracy":level_accuracy,
                     "validation":valid,"samples":samples,"distinct_examples":int(distinct.sum()),
                     "train_seconds":duration,"components":np.mean(np.array(interval),axis=0).tolist() if interval else None,
                     **gpu_info(args.device)}
            scored=valid["accuracy"]
            if scored>best_gate: best_gate=scored; best=step
            if curr and step and achieved and active<9:
                passed.append({"at_step":step,"from":active,"to":active+1,"all_prerequisites_exact":prior})
                active+=1
            print(f"{label} step={step} validation={scored:.3f} available={active} gate={level_accuracy:.3f} train_s={duration:.1f}",flush=True)
            logged.append(history)
            art.json(f"training/{label}.json",{"config":row,"history":logged,"progression":passed})
            since=time.perf_counter()
            interval=[]
        if step==args.steps: break
        model.train()
        opt.param_groups[0]["lr"]=args.lr*(.22+.78*.5*(1+np.cos(np.pi*step/args.steps)))
        if curr:
            if active==1: ix=rng.choice(np.flatnonzero(levels==1),args.batch)
            else:
                target=args.batch*3//4
                ix=np.r_[rng.choice(np.flatnonzero(levels==active),target),
                       rng.choice(np.flatnonzero(levels<active),args.batch-target)]
                rng.shuffle(ix)
        else: ix=rng.integers(0,len(pool),args.batch)
        distinct[ix]=True
        samples+=len(ix)
        b=pool.sample(ix,arch)
        opt.zero_grad(set_to_none=True)
        with (torch.autocast("cuda",dtype=torch.bfloat16) if args.device=="cuda" else nullcontext()):
            out=model(model_inputs(b),events=trace_on)
            metrics=loss(arch,out,b,trace_on,structure)
            if key=="W":
                extra=model.supervised_operator_loss(b)
                metrics=(metrics[0]+.55*extra,*metrics[1:],extra)
        metrics[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%10==0: interval.append([float(t.detach()) for t in metrics])
    before=digest(model)
    final_state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    checkpoint=art.tensor(f"checkpoints/{label}.pt",{"config":row,"state":final_state,
                   "weights_sha256":before,"steps":args.steps})
    results=[]
    summary={}
    for split,(suite,sources) in bench.items():
        info,_,_,rows=evaluate(model,suite,arch,events=trace_on,with_rows=True)
        results.extend({"split":split,**d} for d in rows)
        summary[split]=info
        if trace_on and split in ("composition","depth","condition"):
            examples=explain(model,suite,arch,sources,rows)
            art.json(f"trace_examples/{label}-{split}.json",examples)
    before_set,after_set,edit_types,edit_sources=edits
    _,p1,s1,r1=evaluate(model,before_set,arch,with_rows=True)
    _,p2,s2,r2=evaluate(model,after_set,arch,with_rows=True)
    edit_rows=[]
    for i,k in enumerate(edit_types):
        a=before_set.raw["answers"][i]
        b=after_set.raw["answers"][i]
        use=(before_set.raw["roots"][i]!=0)&(after_set.raw["roots"][i]!=0)
        expected=b-a
        pred=p2[i]-p1[i]
        changed=np.abs(expected)>.001
        delta=float(np.max(np.abs((pred-expected)[use])))
        preserved=np.logical_and(use,~changed)
        row_edit={"i":i,"edit_type":k,"target_before":a.tolist(),"target_after":b.tolist(),
                   "prediction_before":p1[i].tolist(),"prediction_after":p2[i].tolist(),
                   "before_correct":r1[i]["correct"],"after_correct":r2[i]["correct"],
                   "both_correct":r1[i]["correct"]*r2[i]["correct"],
                   "edit_response_correct":int(delta<=.10),"edit_delta_error":delta,
                   "unaffected_output_drift":float(np.max(np.abs(pred[preserved]))) if np.any(preserved) else None,
                   "correct_delegation_state":int(np.array_equal(s1[i,:4],before_set.raw["structure"][i,:4]) and 
                                                  np.array_equal(s2[i,:4],after_set.raw["structure"][i,:4]))}
        if i<12: row_edit.update({"before_source":edit_sources[0][i],"after_source":edit_sources[1][i]})
        edit_rows.append(row_edit)
    if digest(model)!=before: raise ValueError("Evaluation modified frozen weights")
    result={"config":row,"weights_hash":before,"frozen":True,"checkpoint":checkpoint,
            "summary":summary,"metrics":results,"edits":edit_rows,"training":logged,
            "curriculum_progression":passed,"best_validation_step":best,"train_seconds":duration,
            "wall_seconds":time.perf_counter()-wall,"gpu":gpu_info(args.device),"job":os.getenv("SLURM_JOB_ID")}
    art.json(f"runs/{label}.json",result)
    struct=float(np.mean([summary[k]["accuracy"] for k in STRUCTURAL if k in summary]))
    print(f"COMPLETE {label} heldout_structural={struct:.4f} seconds={result['wall_seconds']:.2f}",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--stage",default="pilot")
    p.add_argument("--label",default="pilot")
    p.add_argument("--models",default="A,B,C,D,E,F,G,H")
    p.add_argument("--seeds",default="1741")
    p.add_argument("--examples",type=int,default=65000)
    p.add_argument("--heldout-per-split",type=int,default=260)
    p.add_argument("--edit-count",type=int,default=120)
    p.add_argument("--steps",type=int,default=1100)
    p.add_argument("--batch",type=int,default=160)
    p.add_argument("--gate-every",type=int,default=250)
    p.add_argument("--lr",type=float,default=.0008)
    p.add_argument("--numerics",default="hybrid")
    p.add_argument("--size",choices=("small","10m","50m"),default="small")
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--dataset-export",type=int,default=0)
    p.add_argument("--train-profile",choices=("template","diverse"),default="template")
    p.add_argument("--step-plan",default="",
                   help="Optional comma-separated model:update limits for an explicit compute comparison")
    args=p.parse_args()
    plan={model:int(steps) for model,steps in (x.split(":") for x in args.step_plan.split(",") if x)}
    models=args.models.split(",")
    if plan and (set(plan)!=set(models) or min(plan.values())<1):
        p.error("--step-plan must give a positive update budget for each requested model")
    torch.set_num_threads(2)
    if args.output: art=Artifacts(args.output)
    else: 
        art=Artifacts(stream=sys.stdout.buffer); sys.stdout=sys.stderr
    started=time.perf_counter()
    if args.stage=="pilot":
        seeds={name:value+29372111 for name,value in SEEDS.items()}
    else:
        seeds=SEEDS
    training,_,manifest=generate(args.examples,seeds["train"],"iid",args.workers)
    gate,_,gate_m=generate(780,seeds["gate"],"iid",retain=True)
    suites={}
    suite_reports={}
    for i,split in enumerate(SPLITS):
        data,txt,note=generate(args.heldout_per_split,seeds["test"]+i*31217,split,retain=True)
        suites[split]=data,txt
        suite_reports[split]=note
    keys={k:d[0] for k,d in suites.items()}
    left,right,before,after,families=edit_examples(args.edit_count,seeds["edits"])
    texts=[x[1].source for x in before],[x[1].source for x in after]
    initial_audit=signature_comparison(training,keys)
    protected=np.unique(np.concatenate([gate["hash"],left["hash"],right["hash"],
                        *(d["hash"] for d in keys.values())]))
    allowed=~np.isin(training["hash"],protected)
    dropped=int((~allowed).sum())
    if dropped:
        training={k:v[allowed] for k,v in training.items()}
        manifest["rejected"]["exact overlap with locked validation, benchmark or edit pool"]=dropped
        manifest["accepted"]=len(training["hash"])
        print(f"Removed {dropped} exact protected-set duplicates before any optimizer step",flush=True)
    overlap_control=None
    if args.train_profile=="diverse":
        baseline_shapes=np.unique(training["shape"])
        suite_shapes=np.unique(np.concatenate([left["shape"],right["shape"],*(d["shape"] for d in keys.values())]))
        strict_shapes=np.setdiff1d(suite_shapes,baseline_shapes)
        budget=len(training["hash"])
        del training
        training,_,augmented=generate(args.examples+max(20,args.examples//20),seeds["train"]+583905,"diverse",args.workers)
        initial_audit=signature_comparison(training,keys)
        exact=np.isin(training["hash"],protected)
        novel_shapes=np.isin(training["shape"],strict_shapes)
        selection=np.flatnonzero(~(exact|novel_shapes))
        if len(selection)<budget:
            raise ValueError(f"Dataset supplied {len(selection)} eligible programs, expected {budget}")
        training={k:v[selection[:budget]] for k,v in training.items()}
        overlap_control={"reference_generation":manifest.copy(),"reference_shapes":len(baseline_shapes),
                         "protected_shape_count":len(strict_shapes),"exact_protected_candidates_removed":int(exact.sum()),
                         "strict_heldout_shape_candidates_removed":int(novel_shapes.sum()),
                         "size_matching_trims":len(selection)-budget}
        augmented["accepted"]=budget
        augmented["profile"]="diverse"
        augmented["reference_control"]=overlap_control
        manifest=augmented
    audit=signature_comparison(training,keys)
    seen=set(training["shape"])
    for data,_ in suites.values():
        data["novel"]=np.array([k not in seen for k in data["shape"]],np.uint8)
    if any(v["exact_overlap"] for v in audit.values()): raise ValueError(f"Exact train/test collision {audit}")
    manifest.update({"stage":args.stage,"training":manifest.copy(),"heldout":suite_reports,"gate":gate_m,
                     "split_seeds":seeds,"mode":args.label,
                     "task_counts":{name:int(np.sum(training["task"]==i)) for i,name in enumerate(TASKS)},
                     "program_length_percentiles":np.quantile(np.count_nonzero(training["ids"],axis=1),[0,.25,.5,.95,1]).tolist(),
                     "node_count_percentiles":np.quantile(np.count_nonzero(training["ops"],axis=1),[0,.25,.5,.95,1]).tolist(),
                     "training_unique_ast_shapes":int(len(np.unique(training["shape"]))),
                     "max_graph_depth":int(training["depth"].max()),"max_function_depth":int(training["scope"].max()),
                     "manifest_cpu_data_seconds":time.perf_counter()-started,"job":os.getenv("SLURM_JOB_ID")})
    if args.dataset_export:
        sample={k:r[:args.dataset_export] for k,r in training.items()}
        name="train-full" if args.dataset_export>=len(training["task"]) else "train-snapshot"
        manifest["training_snapshot"]=art.arrays(f"datasets/{name}.npz",**sample)
        manifest["training_snapshot"]["complete"]=args.dataset_export>=len(training["task"])
        art.arrays("datasets/gate-validation.npz",**gate)
        art.json("datasets/heldout_sources.json",{key:t[1] for key,t in suites.items()})
        for key,(d,_) in suites.items(): art.arrays(f"datasets/{key}.npz",**d)
        art.json("datasets/edit_sources.json",dict(before=texts[0],after=texts[1],type=families))
        art.arrays("datasets/edits_before.npz",**left)
        art.arrays("datasets/edits_after.npz",**right)
    art.json(f"manifests/dataset-{args.label}.json",manifest)
    art.json(f"manifests/split-{args.label}.json",
             {"before_locked_pool_filter":initial_audit,"exact_training_rows_removed":dropped,
              "after_locked_pool_filter":audit,"shape_protection":overlap_control})
    print(f"Dataset {args.label} accepted={len(training['task'])} CPU wall={manifest['manifest_cpu_data_seconds']:.2f}s",flush=True)
    if args.device=="cuda": torch.set_float32_matmul_precision("high")
    pool,validation=BatchSource(training,args.device),BatchSource(gate,args.device)
    edits=BatchSource(left,args.device),BatchSource(right,args.device),families,texts
    test={k:(BatchSource(d,args.device),src) for k,(d,src) in suites.items()}
    reference_steps=args.steps
    for seed in map(int,args.seeds.split(",")):
        for model in models:
            args.steps=plan.get(model,reference_steps)
            fit(model,seed,args,art,pool,validation,test,edits)
    art.json(f"completion-{args.label}.json",{"wall_seconds":time.perf_counter()-started,
                "job":os.getenv("SLURM_JOB_ID"),"models":args.models,"seeds":args.seeds,"stage":args.stage})

if __name__=="__main__":
    main()
