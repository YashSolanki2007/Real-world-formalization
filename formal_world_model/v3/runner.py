"""Training, frozen evaluation, checkpoint preservation, and matched run orchestration."""
import argparse
from dataclasses import asdict,replace
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..train import on_quota_retry,write_json
from ..v2_protocol import simulation_scope
from .data import (ARG,DATA_SEED,EDITS,IDS,KEYS,LEVELS,PROGRAMS,TEST_SEED,TRAIN,HOLD,VALID_SEED,
                   dataset,encode_condition,observe,pack_array,scenarios,signature,update_history)
from .language import Condition,Machine,compile_program
from .model import Executor,METHODS,SIZES,flop_estimate,select,trainable
from .world import World,actual_metrics,violations

SEEDS=(1741,2647,3571)
SAMPLES=(500,1000,2500,5000,10000,20000)
MARGIN=.02
PHYSICS=((0.,False,False),(.1,False,False),(.2,False,False),(.3,False,False),(.4,False,False),
         (.3,True,False),(.3,False,True))
ARCHS="ABCD"


def options():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--mini",action="store_true")
    parser.add_argument("--batch",type=int,default=256)
    parser.add_argument("--steps",type=int,default=2000)
    parser.add_argument("--pilot-steps",type=int,default=460)
    parser.add_argument("--test-cases",type=int,default=48)
    args=parser.parse_args()
    if args.mini:
        args.batch,args.steps,args.pilot_steps,args.test_cases=48,16,7,4
    return args


def compressed(path, obj):
    payload=gzip.compress(json.dumps(obj,allow_nan=False,separators=(",",":")).encode(),compresslevel=5,mtime=0)
    def write():
        draft=path.with_suffix(path.suffix+".new")
        draft.write_bytes(payload)
        draft.replace(path)
    on_quota_retry(write)


def load_json(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        sha=hashlib.sha256()
        for block in iter(lambda:stream.read(2**20),b""):
            sha.update(block)
        return sha.hexdigest()


def checkpoint(path,model,cfg,step):
    payload={"state":{k:v.detach().cpu() for k,v in model.state_dict().items()},"config":cfg,"steps":step}
    draft=path.with_suffix(".new")
    torch.save(payload,draft)
    copy=torch.load(draft,map_location="cpu",weights_only=True)
    checker=Executor(cfg["model"],cfg["size"],cfg["method"])
    checker.load_state_dict(copy["state"],strict=True)
    if copy["config"]!=cfg or copy["steps"]!=step:
        raise ValueError("Checkpoint metadata round trip failed")
    draft.replace(path)
    return {"file":path.name,"bytes":path.stat().st_size,"sha256":digest(path),"load_verified":True,"step":step}


def load_checkpoint(folder,record,configuration):
    path=folder/record["file"]
    if digest(path)!=record["sha256"]: raise ValueError("Stored checkpoint hash differs")
    c=configuration
    m=Executor(c["model"],c["size"],c["method"]).cuda()
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["config"]!=configuration: raise ValueError("Stored checkpoint config differs")
    m.load_state_dict(state["state"],strict=True)
    return m.eval().requires_grad_(False)


def to_gpu(a,keys=None):
    return {key:torch.as_tensor(a[key],device="cuda") for key in (keys or a.keys())}


def tables():
    return to_gpu(pack_array([PROGRAMS[k] for k in KEYS]))


def features(data,ids,enc):
    x={k:data[k][ids] for k in ("grid","state","history","condition")}
    p=data["program"][ids].long()
    x.update({k:entry[p] for k,entry in enc.items()})
    return x


def gpu_stats():
    try:
        device=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0]
        raw=subprocess.check_output(["nvidia-smi","-i",device,
               "--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],
               text=True,stderr=subprocess.DEVNULL,timeout=5)
        usage,memory=map(float,raw.strip().split(","))
        return {"gpu_utilization":usage,"gpu_device_mib":memory,
                "gpu_peak_torch_mib":torch.cuda.max_memory_allocated()/2**20}
    except (OSError,ValueError,subprocess.SubprocessError):
        return {"gpu_peak_torch_mib":torch.cuda.max_memory_allocated()/2**20}


def initial(case,state):
    first,second=case["key"],case.get("paired")
    with simulation_scope("execute"):
        w=World(case["seed"],state[0],PROGRAMS[first],state[1],state[2],
                observation=PROGRAMS[second] if second else None)
    if signature(w,w.observe())!=case["hash"]:
        raise RuntimeError("Evaluation layout changed when changing underlying physics")
    return w


def neural_fields(obs,hist,conditions,keys,enc,kind):
    packed=[observe(o,h) for o,h in zip(obs,hist)]
    x=to_gpu({name:np.stack(v) for name,v in zip(("grid","state","history"),zip(*packed))})
    x["condition"]=torch.as_tensor(np.stack([encode_condition(c) for c in conditions]),device="cuda")
    ids=torch.as_tensor([IDS[k] for k in keys],device="cuda")
    x["goals"]=enc["goals"][ids]
    if kind=="B": x["words"]=enc["words"][ids]
    elif kind=="C": x["ast"]=enc["ast"][ids]
    return x


def intervention(conditions,obs,how):
    if how=="null": return [Condition(0) for c in conditions]
    if how=="shuffle": return conditions[1:]+conditions[:1]
    if how=="operation": return [replace(c,op=(c.op+1)%4+1) for c in conditions]
    if how=="argument":
        output=[]
        for c,o in zip(conditions,obs):
            alternate=next((item[1] for item in o.items if item[1]>=0 and item[1]!=c.target),64)
            target=alternate if c.op in (1,2) else (o.bins[1] if c.destination==o.bins[0] else o.bins[0])
            output.append(replace(c,target=target,destination=target if c.op in (3,4) else c.destination))
        return output
    if how=="pc": return [replace(c,pc=(c.pc+17)%95,op=4 if c.op<3 else 1) for c in conditions]
    return conditions


def scheduler(obs,p,memory):
    """Conventional numeric subgoal control for the compiled delivery schedule."""
    for _ in range(len(p.tasks)+1):
        if memory["step"]>=len(p.tasks): return Condition(0)
        c,s,b=p.tasks[memory["step"]]
        from .language import BINS,choose
        d=BINS.index(b)
        destination=obs.bins[d]
        ident=memory["target"]
        if ident is None:
            selected=choose(obs,c,s,"NO_FRAGILE" in p.rules)
            if selected is None: return Condition(0)
            ident=memory["target"]=selected[0]
        item=next(x for x in obs.items if x[0]==ident)
        if item[1]==-2-d:
            memory["step"]+=1
            memory["target"]=None
            memory["ops"]+=1
            continue
        from .language import RULES
        rules=sum(1<<RULES.index(rule) for rule in p.rules)
        if obs.held not in (0,ident): return Condition(4,obs.agent,3,obs.agent,len(p.tasks)-memory["step"],obs.held,0,rules)
        if obs.held==ident:
            op=4 if obs.agent==destination else 3
            position=destination
        else:
            op=2 if obs.agent==item[1] else 1
            position=item[1] if item[1]>=0 else 64
        return Condition(op,position,item[2],destination if op>=3 else 64,len(p.tasks)-memory["step"],ident,0,rules)
    raise RuntimeError("Numeric scheduler exceeded its finite horizon")


@torch.inference_mode()
def evaluate(model,cases,enc,state=(0.,False,False),*,edited=False,mode="standard",seed=2972,
             samples=False,cap=108,retain=False,level=3):
    t0=time.perf_counter()
    worlds=[initial(case,state) for case in cases]
    keys=[case["paired"] if edited else case["key"] for case in cases]
    programs=[PROGRAMS[k] for k in keys]
    for w,p in zip(worlds,programs): w.program=p
    if mode=="equivalent":
        programs=[compile_program(p.source.replace(" x"," y")) for p in programs]
    machines=[Machine(p) for p in programs]
    clocks=[{"step":0,"target":None,"ops":0} for _ in cases]
    obs=[w.observe() for w in worlds]
    hist=[[] for _ in obs]
    reports=[{"hash":case["hash"],"seed":case["seed"],"key":key,"actions":[],"events":[],"conditions":[],
              "probabilities":[],"states":[asdict(o)] if retain else [],"entropy":0.,"invalid_mass":0.,
              "op_attempts":[0]*5,"op_completion":[0]*5} for o,case,key in zip(obs,cases,keys)]
    active=list(range(len(obs)))
    rand=np.random.default_rng(seed).random((cap,len(obs),2))
    neural,interp,fields,decisions,batches=0.,0.,0.,0,0
    for step in range(cap):
        if not active: break
        current=[obs[i] for i in active]
        used=[keys[i] for i in active]
        t=time.perf_counter()
        reference=[machines[i].condition(obs[i]) for i in active]
        use_interpreter=model is None or model.variant in "DNL" and level>=3
        if mode=="numeric":
            conditioned=[scheduler(obs[i],programs[i],clocks[i]) for i in active]
        else:
            conditioned=reference if use_interpreter else [Condition(0) for i in active]
        conditioned=intervention(conditioned,current,mode)
        elapsed=time.perf_counter()-t
        if use_interpreter: interp+=elapsed
        if model is None:
            with simulation_scope("oracle"):
                chosen=[worlds[i].teacher(c,np.random.default_rng(seed+step+i*17),oracle=True)
                        for i,c in zip(active,reference)]
            dist=np.eye(7)[chosen]
        else:
            t=time.perf_counter()
            x=neural_fields(current,[hist[i] for i in active],conditioned,used,enc,model.variant)
            torch.cuda.synchronize()
            fields+=time.perf_counter()-t
            t=time.perf_counter()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(x,level)
            torch.cuda.synchronize()
            neural+=time.perf_counter()-t
            randomness=torch.as_tensor(rand[step,active,1],dtype=torch.float32,device="cuda") if samples else None
            chosen,p=select(logits,randomness)
            chosen,dist=chosen.tolist(),p.cpu().numpy()
            batches+=1
        remaining=[]
        decisions+=len(active)
        for j,i in enumerate(active):
            before=obs[i]
            action=chosen[j]
            probs=dist[j]
            c=conditioned[j]
            a_ref=reference[j]
            with simulation_scope("execute"):
                following,event=worlds[i].step(action,float(rand[step,i,0]))
            update_history(hist[i],before,action,event)
            obs[i]=following
            r=reports[i]
            r["actions"].append(action)
            r["entropy"]+=float(-(probs*np.log(np.maximum(probs,1e-12))).sum())
            # Observable invalid-action candidates such as a drop with empty hands.
            invalid=(tuple(a for a in (4,5) if (a==4 and (before.held or not before.objects[before.agent]))
                      or (a==5 and not before.held)))
            r["invalid_mass"]+=float(probs[list(invalid)].sum()) if invalid else 0
            r["op_attempts"][min(a_ref.op,4)]+=1
            if (a_ref.op==1 and following.agent==a_ref.target or
                a_ref.op==2 and following.held==a_ref.identity or
                a_ref.op==3 and following.agent==a_ref.destination or
                a_ref.op==4 and following.counts!=before.counts):
                r["op_completion"][a_ref.op]+=1
            if retain:
                r["events"].append(event)
                r["conditions"].append(asdict(c))
                r["probabilities"].append(probs.tolist())
                r["states"].append(asdict(following))
            if not actual_metrics(following,programs[i])[1]:
                remaining.append(i)
        active=remaining
    for i,(r,o,p,w) in enumerate(zip(reports,obs,programs,worlds)):
        success,goal,flags=actual_metrics(o,p)
        r.update(success=int(success),goal=int(goal),violation=int(flags),
                 retained_flags=o.flags,failed_pickups=w.fails,counts=list(o.counts),
                 steps=len(r["actions"]),source=p.source)
        for key in ("entropy","invalid_mass"):
            r[key]/=max(r["steps"],1)
    return reports,{"seconds":time.perf_counter()-t0,"neural_seconds":neural,"interpreter_seconds":interp,
                    "condition_tensor_seconds":fields,"action_decisions":decisions,"forward_batches":batches,
                    "mean_batch":decisions/max(batches,1)}


def aggregate(rows):
    label=("success","goal","violation","failed_pickups","steps","entropy","invalid_mass")
    return {key:float(np.mean([r[key] for r in rows])) for key in label}


@torch.inference_mode()
def validation(model,data,enc,n=3200):
    ids=torch.arange(0,len(data["expert"]),max(1,len(data["expert"])//n),device="cuda")[:n]
    logits=[]
    for block in ids.split(256):
        inputs=features(data,block,enc)
        if model.variant=="N":
            inputs["condition"][:,6]=0
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits.append(model(inputs,level=4 if model.variant=="L" else 3).float())
    z=torch.cat(logits)
    target=data["expert"][ids].long()
    p=z.softmax(-1)
    confidence,act=p.max(-1)
    accuracy=act==target
    ece=0.
    for i in range(10):
        selected=(confidence*10).long().clamp(0,9)==i
        if selected.any():
            ece+=float(selected.float().mean()*(confidence[selected].mean()-accuracy[selected].float().mean()).abs())
    summary={"nll":float(F.cross_entropy(z,target)),"accuracy":float(accuracy.float().mean()),
             "entropy":float(-(p*p.clamp_min(1e-10).log()).sum(-1).mean()),"ece10":ece}
    ops=data["condition"][ids,0]
    for op in range(1,5):
        mask=ops==op
        if mask.any(): summary[f"op{op}_accuracy"]=float(accuracy[mask].float().mean())
    return summary


def cfgkey(cfg):
    return f"{cfg['phase']}-{cfg['model']}-{cfg['size']}-{cfg['method']}-{cfg['seed']}-{cfg['demos']}"


def input_budget(base,primitive,cfg):
    limit=int(torch.searchsorted(base["episode"],cfg["demos"]))
    if limit<1: raise ValueError("Empty training subset")
    return limit,len(primitive["expert"]) if primitive is not None else 0


def train(folder,cfg,base,primitive,val,enc,args,validation_cases,catalog):
    key=cfgkey(cfg)
    record=folder/f"run-{key}.json"
    if record.exists():
        saved=load_json(record)
        if saved["configuration"]!=cfg:
            raise ValueError("Resume configuration mismatch")
        if digest(folder/saved["final"]["file"])!=saved["final"]["sha256"]:
            raise ValueError("Resume checkpoint hash mismatch")
        catalog.append(saved)
        return saved
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    model=Executor(cfg["model"],cfg["size"],cfg["method"]).cuda()
    torch.cuda.reset_peak_memory_stats()
    pcount=trainable(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.015,fused=True)
    limit,primitives=input_budget(base,primitive,cfg)
    generator=torch.Generator(device="cuda").manual_seed(cfg["seed"]+7443)
    ids=torch.arange(min(limit,8),device="cuda")
    estimate=flop_estimate(model,features(base,ids,enc))
    logs=[]
    samples=0
    start=last=time.perf_counter()
    prev=0
    stages=[]
    for i in range(1,cfg["steps"]+1):
        use_primitive=cfg["phase"]=="primitive" and i%4==0
        ds,count=(primitive,primitives) if use_primitive else (base,limit)
        idx=torch.randint(count,(cfg["batch"],),device="cuda",generator=generator)
        batch=features(ds,idx,enc)
        opt.param_groups[0]["lr"]=.00045*min(1,i/max(5,min(90,cfg["steps"]//8)))*(
            .24+.76*.5*(1+math.cos(math.pi*(i-1)/cfg["steps"])))
        if cfg["model"]=="N":
            batch["condition"][:,6]=0
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits,aux=model(batch,level=4 if cfg["model"]=="L" else 3,return_aux=True)
        task=F.cross_entropy(logits.float(),ds["expert"][idx].long())
        loss=task
        if aux is not None:
            op,target=aux
            loss=task+.15*(F.cross_entropy(op.float(),batch["condition"][:,0].long().clamp(0,4))+
                           F.cross_entropy(target.float(),batch["condition"][:,1].long()))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        samples+=cfg["batch"]
        if i==1 or i==cfg["steps"] or i%250==0:
            torch.cuda.synchronize()
            t=time.perf_counter()
            logs.append({"step":i,"action_ce":float(task.detach()),"loss":float(loss.detach()),
                         "gradient_norm":float(norm),"lr":opt.param_groups[0]["lr"],
                         "transitions_per_second":(i-prev)*cfg["batch"]/(t-last),
                         "wall_seconds":t-start,**gpu_stats()})
            last,prev=t,i
        if cfg["phase"]=="primary" and cfg["model"] in "AD" and cfg["size"] in (100,1000) and i==cfg["steps"]//2:
            stages.append(checkpoint(folder/f"checkpoint-{key}-mid.pt",model,cfg,i))
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    model.eval()
    teacher=validation(model,val,enc)
    check,cost=evaluate(model,validation_cases,enc,cap=82,mode="numeric" if cfg["model"]=="N" else "standard",
                        level=4 if cfg["model"]=="L" else 3)
    result={"configuration":cfg,"name":key,"parameters":pcount,"flops_per_action_estimate":estimate,
            "training_flop_estimate":3*estimate*samples,"seen_training_transitions":limit,
            "primitive_pool_transitions":primitives if cfg["phase"]=="primitive" else 0,
            "optimizer_draws":samples,"training_seconds":elapsed,"training":logs,
            "validation":teacher,"validation_rollout":aggregate(check),
            "final":checkpoint(folder/f"checkpoint-{key}.pt",model,cfg,cfg["steps"]),"intermediate":stages}
    write_json(record,result)
    catalog.append(result)
    print(f"FIT {key} params={pcount:,} heldout={teacher['nll']:.3f} "
          f"validation={result['validation_rollout']['success']:.3f} sec={elapsed:.1f}",flush=True)
    return result


def manifest(folder,records):
    write_json(folder/"checkpoint_manifest.json",{"runs":[{k:r[k] for k in
        ("name","configuration","parameters","final","intermediate")} for r in records]})


def training(args):
    start=time.perf_counter()
    folder=args.output.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    free_fraction=os.statvfs(folder)
    free=free_fraction.f_bavail*free_fraction.f_frsize
    if free<((1 if args.mini else 850)*2**20):
        raise RuntimeError("Insufficient project storage for retained checkpoints")
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Run on a single NVIDIA H200")
    torch.set_num_threads(min(4,args.workers))
    torch.set_float32_matmul_precision("high")
    n=220 if args.mini else 20000
    base,seen,examples=dataset(n,DATA_SEED,args.workers)
    val,val_layouts,_=dataset(120 if args.mini else 400,VALID_SEED,args.workers)
    primitive,p_layouts,primitives=dataset(120 if args.mini else 3000,DATA_SEED+17,args.workers,True)
    if seen&val_layouts or seen&p_layouts or val_layouts&p_layouts:
        raise ValueError("Dataset overlap")
    excluded=seen|val_layouts|p_layouts
    tests={}
    for i,(suite,keys) in enumerate((("validation",tuple(TRAIN)),("iid",tuple(TRAIN)),
                                      ("composition",tuple(HOLD)),("arguments",tuple(k for k in ARG if k!="single_acquisition")))):
        tests[suite]=scenarios(4 if args.mini else (28 if suite=="validation" else args.test_cases),
                               TEST_SEED+i,keys,excluded)
        excluded.update(x["hash"] for x in tests[suite])
    paired={}
    for offset,(label,(older,newer)) in enumerate(EDITS.items()):
        paired[label]=scenarios(2 if args.mini else 12,TEST_SEED+101+offset,[older],excluded,[newer])
        excluded.update(x["hash"] for x in paired[label])
    invalid=(" (PROGRAM (ALWAYS NO_RED) (UNTIL (COLLECTED RED BIN_A 1)) (SEQ (APPROACH x)))",
             "(PROGRAM (ALWAYS) (UNTIL (COLLECTED RED BIN_A 1)) (ACQUIRE z))",
             "(PROGRAM (ALWAYS) (UNTIL (COLLECTED RED BIN_A 2)) (REPEAT 999 (ACQUIRE x)))",
             "(PROGRAM (ALWAYS) (UNTIL (COLLECTED RED BIN_A 1)) (SEQ (LET x (SELECT RED NEAR)) (RELEASE x BIN_A)))",
             "(PROGRAM (ALWAYS) (UNTIL (COLLECTED RED BIN_A 1)) (SEQ (LET x (SELECT RED NEAR)) (TRANSPORT x RED)))")
    rejected=[]
    for source in invalid:
        try: compile_program(source)
        except ValueError as err: rejected.append({"source":source,"reason":str(err)})
    if len(rejected)!=len(invalid):
        raise ValueError("Negative verifier controls failed")
    compressed(folder/"train_layouts.json.gz",sorted(seen))
    compressed(folder/"evaluation_cases.json.gz",{"suites":tests,"edits":paired})
    compressed(folder/"training_examples.json.gz",{"full_task":examples,"isolated":primitives})
    write_json(folder/"dataset_manifest.json",{"datasets":{"full":{"episodes":n,"transitions":len(base["expert"]),"seed":DATA_SEED},
              "validation":{"transitions":len(val["expert"]),"seed":VALID_SEED},
              "primitive":{"transitions":len(primitive["expert"]),"seed":DATA_SEED+17}},
              "heldout_layout_seed":TEST_SEED,"programs":{"train":TRAIN,"composition_holdout":HOLD,"argument_holdout":ARG},
              "edits":EDITS,"verifier_invalid_controls":rejected,"verifier_valid_catalog_count":len(PROGRAMS),
              "paired_cases":len(excluded)-n-len(val_layouts)-len(p_layouts),
              "noninferiority_margin":MARGIN,"free_bytes_before":free,"data_and_split_seconds":time.perf_counter()-start})
    keys=("grid","state","history","condition","program","expert","episode")
    base,primitive,val=to_gpu(base,keys),to_gpu(primitive,keys),to_gpu(val,keys)
    enc=tables()
    print(f"DATA trajectories={n} transitions={len(base['expert'])} primitive={len(primitive['expert'])} "
          f"sec={time.perf_counter()-start:.1f}",flush=True)
    sizes=(100,) if args.mini else tuple(SIZES)
    seeds=SEEDS[:1] if args.mini else SEEDS
    all_records=[]

    def run(phase,model,size,method,seed,steps,demos=n):
        settings=dict(phase=phase,model=model,size=size,method=method,seed=seed,steps=steps,demos=demos,batch=args.batch)
        result=train(folder,settings,base,primitive,val,enc,args,tests["validation"],all_records)
        manifest(folder,all_records)
        return result

    pilots=[run("conditioning_pilot","D",500 if not args.mini else 100,m,seeds[0],args.pilot_steps)
            for m in METHODS]
    ranked=sorted(pilots,key=lambda r:(-r["validation_rollout"]["success"],r["validation"]["nll"],
                                       r["parameters"]))
    best=ranked[0]["configuration"]["method"]
    write_json(folder/"selection.json",{"conditioning":best,"validation_pilot":[
        {"name":p["name"],"success":p["validation_rollout"]["success"],"nll":p["validation"]["nll"]} for p in ranked],
        "criterion":"highest held-out validation rollout success; tie by validation NLL and then parameter count",
        "predeclared_margin":MARGIN,"target_successes":[.2,.3,.4,.5,.6,.7]})
    for seed in seeds:
        for size in sizes:
            for architecture in ARCHS:
                run("primary",architecture,size,best if architecture=="D" else "structured",seed,args.steps)
        chosen_size=100 if args.mini else 500
        run("learned_hierarchy","H",chosen_size,"structured",seed,args.steps)
        run("numeric","N",chosen_size,best,seed,args.steps)
        run("extra_features","L",chosen_size,best,seed,args.steps)
        run("token_baseline","D",chosen_size,"token",seed,args.steps)
        run("primitive","D",chosen_size,best,seed,args.steps)
        for d in (() if args.mini else SAMPLES[:-1]):
            for architecture in "AD":
                run("data",architecture,chosen_size,best if architecture=="D" else "structured",seed,args.steps,d)
    write_json(folder/"training_complete.json",{"gpu":torch.cuda.get_device_name(),"seconds":time.perf_counter()-start,
               "job":os.getenv("SLURM_JOB_ID"),"steps":args.steps,"pilot_steps":args.pilot_steps,"batch":args.batch,
               "workload_count":len(all_records),"seeds":list(seeds),"mini":args.mini,"test_cases":args.test_cases})
    print(f"TRAINING_COMPLETE {len(all_records)} runs",flush=True)


if __name__=="__main__":
    training(options())
