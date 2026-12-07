"""Matched staged V5 training and frozen testing."""
import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from .artifacts import Artifacts
from .dsl import tokens
from .evaluate import device_array,run
from .models import FormalPolicy,NumericPolicy,parameter_count
from .physics import CASE_SEEDS,HISTORY,MAX_FORCE,SETTLE,STEPS,arrays,bank,compile_tokens,generate,numeric,ticket
from .semantics import BOOLEAN,NTASK,TASKS,from_teacher,generate as semantic_data

SEEDS=(1741,2647,3571)
EXPERIMENT="v5-semantic-blueprint-execution"
INTERVENTIONS=("null","shuffle","swap_program","number","remove_definition","no_history",
               "shuffle_obs","clause_mask","as_preference")
ALIQUOTS=("T1","T8","T9")

def numeric_equal(a,b,delta=.10):
    return np.abs(a-b)<=delta

def sem_group(model,group,device):
    with torch.inference_mode():
        pieces=[]
        model.eval()
        for j in range(0,len(group[0]),256):
            i,n,t,y,m=[device_array(a[j:j+256],device) for a in group]
            pieces.append(model.answer(i,n,t).float().cpu().numpy())
    pred=np.concatenate(pieces)
    _,_,task,ys,mask=group
    binary=np.isin(task,list(BOOLEAN))
    correct=np.where(binary[:,None],(pred>0)==(ys>0),
                    numeric_equal(4*np.sinh(pred),4*np.sinh(ys)))
    error=np.where(binary[:,None],abs((pred>0)-(ys>0).astype(np.int32)),
                   np.abs(4*np.sinh(pred)-4*np.sinh(ys)))
    result=[]
    for ix,name in enumerate(TASKS):
        use=task==ix
        if not use.any(): continue
        each=(correct[use]|(mask[use]==0)).all(1)
        result.append({"task":name,"count":int(np.sum(use)),"accuracy":float(each.mean()),
                       "numeric_mae":float((error[use]*mask[use]).sum()/mask[use].sum())})
    result.append({"task":"all","count":len(task),"accuracy":float((correct|(mask==0)).all(1).mean()),
                   "numeric_mae":float((error*mask).sum()/mask.sum())})
    return result

def optimizer(model,rate,device):
    return torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.007,fused=device=="cuda")

def amp(device):
    return torch.autocast("cuda",dtype=torch.bfloat16) if device=="cuda" else nullcontext()

def combine_teacher(union,extra):
    if extra is None: return union
    width=max(union[0].shape[1],extra[0].shape[1])
    return tuple(np.concatenate((np.pad(a,((0,0),(0,width-a.shape[1]))),np.pad(b,((0,0),(0,width-b.shape[1])))))
                 if i<2 else np.concatenate((a,b)) for i,(a,b) in enumerate(zip(union,extra)))

def sem_train(model,train,hold,seed,steps,batch,device,teacher_count):
    state=[device_array(a,device) for a in train]
    rng=torch.Generator(device=device).manual_seed(seed+91461)
    opt=optimizer(model,.00048,device)
    if device=="cuda": torch.cuda.synchronize()
    before=time.perf_counter()
    counts=len(state[0])
    progress=[]
    ticks={0,steps,steps//2,steps//4,steps*3//4}
    indexes=torch.randperm(counts,device=device,generator=rng)
    offset=0
    for step in range(steps+1):
        if step in ticks:
            for split,group in hold.items():
                progress.extend({"step":step,"split":split,**r} for r in sem_group(model,group,device))
            print(f"SEMANTIC step={step} accuracy={progress[-1]['accuracy']:.3f} teacher_examples={teacher_count}",flush=True)
        if step==steps: break
        model.train()
        if offset+batch>counts:
            indexes=torch.randperm(counts,device=device,generator=rng)
            offset=0
        sample=indexes[offset:offset+batch]
        offset+=batch
        i,n,t,y,m=[x[sample] for x in state]
        opt.zero_grad(set_to_none=True)
        with amp(device):
            pred=model.answer(i,n,t)
        loss=((pred.float()-y).square()*m).sum()/m.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    if device=="cuda": torch.cuda.synchronize()
    return progress,time.perf_counter()-before

class Data:
    def __init__(self,tickets,device):
        self.tickets=tickets
        x,u,y,elapsed=generate(tickets)
        _,i,v=compile_tokens(tickets)
        self.cpu=(x,u,y,i,v)
        self.x,self.u,self.y,self.ids,self.num=[device_array(a,device) for a in self.cpu]
        self.b=device_array(numeric(tickets,False),device)
        self.f=device_array(numeric(tickets,True),device)
        self.norm=device_array(np.array([6.,6.,3.,3.,MAX_FORCE,MAX_FORCE],np.float32),device)
        self.window=torch.arange(-HISTORY+1,1,device=device)
        self.elapsed=elapsed
        self.n=len(tickets)
    def batch(self,rng,device,size,arch):
        ix=torch.randint(self.n,(size,),generator=rng,device=device)
        t=torch.randint(STEPS,(size,),generator=rng,device=device)
        early=torch.randint(34,(size//2,),generator=rng,device=device)
        t[:len(early)]=early
        tick=(t[:,None]+self.window).clamp_min(0)
        old=self.u[ix[:,None],(tick-1).clamp_min(0)]
        old=old*(tick[:,:,None]>0)
        state=torch.cat((self.x[ix[:,None],tick],old),dim=-1)/self.norm
        obs=state.flatten(1)
        output=self.y[ix,t]/MAX_FORCE
        if arch in "CDE": return (obs,self.ids[ix],self.num[ix]),output
        return (obs,(self.f if arch=="F" else self.b)[ix]),output

def metadata(model,device):
    if device!="cuda": return {"device":device}
    info={"device":torch.cuda.get_device_name(),"gpu_peak_mib":torch.cuda.max_memory_allocated()/2**20}
    try:
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0]
        s=subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=utilization.gpu",
                                   "--format=csv,noheader,nounits"],text=True,timeout=3)
        info["gpu_utilization_sample"]=int(s.strip())
    except (ValueError,OSError,subprocess.SubprocessError):
        pass
    return info

def checkpoint(art,path,model,cfg,epoch):
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    result=art.tensor(path,{"config":cfg,"epoch":epoch,"state_dict":weights})
    with torch.random.fork_rng(devices=[]):
        check=make(cfg["architecture"],cfg["width"],cfg["layers"])
        check.load_state_dict(weights,strict=True)
    return {**result,"epoch":epoch,"strict_state_dict_check":True}

def make(arch,width,layers):
    if arch in "CDE": return FormalPolicy(width,layers)
    with torch.random.fork_rng(devices=[]):
        target=parameter_count(FormalPolicy(width,layers))
    return NumericPolicy(arch,target)

def frozen_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()

def average(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None

def render(art,root,traces,parameters,epoch):
    for suffix,item in traces.items():
        item["row"]["epoch"]=epoch
        item["row"]["parameters"]=parameters
        art.json(f"{root}/{suffix}.trace.json",item)

def fit(args,arch,seed,art,train,validation,progress,tests,sem,heldout,teacher):
    clock=time.perf_counter()
    torch.manual_seed(seed)
    model=make(arch,args.width,args.layers).to(args.device)
    if args.device=="cuda": torch.cuda.reset_peak_memory_stats()
    tag=f"{arch}/s{seed}"
    use_teacher=0 if arch!="E" or teacher is None else len(teacher[0])
    cfg={"architecture":arch,"seed":seed,"width":args.width,"layers":args.layers,
         "semantic_examples":len(sem[0]) if arch in "DE" else 0,
         "semantic_teacher_examples":use_teacher,"semantic_iterations":args.semantic_steps if arch in "DE" else 0,
         "semantic_batch":args.semantic_batch,"physical_episodes":train.n,"physical_transitions":train.n*STEPS,
         "epochs":args.epochs,"updates_per_epoch":args.updates,"batch":args.batch,
         "physical_learning_rate":.001,"semantic_learning_rate":.00048,
         "render_every_epochs":args.render_every_epochs,"loss":"action-only MSE"}
    params=parameter_count(model)
    art.json(f"configs/{arch}-s{seed}.json",{"parameters":params,**cfg,
            "sampler":"half early trajectory, half uniform; paired indices across variants"})
    pre_metrics=[]
    sem_seconds=0.
    pre_checkpoint=None
    if arch in "DE":
        if arch=="E" and use_teacher==0: raise RuntimeError("E requires actual verified teacher records")
        ds=sem if arch=="D" else combine_teacher(tuple(x[:-use_teacher] for x in sem),teacher)
        pre_metrics,sem_seconds=sem_train(model,ds,heldout,seed,args.semantic_steps,
                                          args.semantic_batch,args.device,use_teacher)
        pre_checkpoint=checkpoint(art,f"checkpoints/{tag}/semantic-final.pt",model,cfg,0)
    elif arch=="C":
        pre_metrics=[{"step":0,"split":split,**r} for split,group in heldout.items()
                     for r in sem_group(model,group,args.device)]
    opt=optimizer(model,.001,args.device)
    rng=torch.Generator(device=args.device).manual_seed(seed+421)
    valid_rng=torch.Generator(device=args.device).manual_seed(8248)
    valid_set=[validation.batch(valid_rng,args.device,384,arch) for _ in range(3)]
    epochs=[]
    checkpoints=[]
    best=-float("inf")
    best_epoch=0
    parameters=parameter_count(model)
    for ep in range(args.epochs+1):
        training_seconds=0.
        loss=None
        if ep:
            model.train()
            opt.param_groups[0]["lr"]=.001*(.3+.7*(1+np.cos(np.pi*(ep-1)/args.epochs))*.5)
            tick=time.perf_counter()
            total=torch.zeros((),device=args.device)
            for _ in range(args.updates):
                inputs,target=train.batch(rng,args.device,args.batch,arch)
                opt.zero_grad(set_to_none=True)
                with amp(args.device):
                    output=model(*inputs)
                objective=F.mse_loss(output.float(),target)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
                opt.step()
                total+=objective.detach()
            loss=float(total/args.updates)
            training_seconds=time.perf_counter()-tick
        t=time.perf_counter()
        model.eval()
        with torch.inference_mode():
            validation_loss=float(torch.mean(torch.stack([F.mse_loss(model(*x).float(),y) for x,y in valid_set])))
        roll,trace,_=run(progress,arch,model,args.device,capture=True)
        metric={k:average(roll,k) for k in ("mae","rmse","satisfaction","action_rms","success")}
        score=metric["satisfaction"]-.5*metric["mae"]
        improved=score>best
        if improved: best,best_epoch=score,ep
        validation_seconds=time.perf_counter()-t
        mandatory=ep in (0,1,5,args.epochs) or ep%args.render_every_epochs==0
        titles={}
        started=time.perf_counter()
        if mandatory or improved:
            for offset,k in enumerate(ALIQUOTS):
                j=next(ix for ix,v in enumerate(progress) if v.suite==k)
                titles[k]=trace[j]
            render(art,f"training_progress/{tag}/epoch_{ep:03d}",titles,parameters,ep)
        if mandatory:
            checkpoints.append(checkpoint(art,f"checkpoints/{tag}/epoch_{ep:03d}.pt",model,cfg,ep))
        if improved and not mandatory:
            checkpoints.append(checkpoint(art,f"checkpoints/{tag}/best-epoch_{ep:03d}.pt",model,cfg,ep))
        e={"epoch":ep,"optimizer_step":ep*args.updates,"loss":loss,"validation_loss":validation_loss,
           "validation_score":score,"best":improved,"rendered":list(titles),
           "validation_seconds":validation_seconds,"physics_optimizer_seconds":training_seconds,
           "artifact_capture_seconds":time.perf_counter()-started,**metric}
        epochs.append(e)
        art.json(f"logs/{arch}-s{seed}.json",{"config":cfg,"epochs":epochs,"semantic":pre_metrics})
        print(f"EPOCH {arch} {seed} {ep} loss={loss} val={validation_loss:.4f} satisfaction={metric['satisfaction']:.3f}",flush=True)
    after_hash=frozen_hash(model)
    post_metrics=[] if arch not in "CDE" else [{"step":args.epochs*args.updates,"split":name,**r}
                                for name,group in heldout.items() for r in sem_group(model,group,args.device)]
    rows,traces,base=run(tests,arch,model,args.device,capture=True)
    original={r["id"]:i for i,r in enumerate(rows) if r["test"]=="T6" and r["variant"]=="original"}
    for j,r in enumerate(rows):
        if r["test"]=="T6":
            ref=original[r["id"]]
            r["equivalent_action_l2"]=float(np.linalg.norm(base[j]-base[ref],axis=-1).mean())
            r["equivalent_velocity_l2"]=float(np.linalg.norm(
                np.array([r["achieved_x"],r["achieved_y"]])-np.array(
                    [rows[ref]["achieved_x"],rows[ref]["achieved_y"]])))
    cols=[r for i,r in enumerate(tests) if r.suite=="T5"]
    fixed,_,_=run(cols,arch,model,args.device,enforce=True)
    ablation=[]
    if not args.no_ablations:
        use=[j for j,r in enumerate(tests) if r.suite in ("T1","T3","T10") and r.variant in ("base","correct")][:24]
        pool=[tests[j] for j in use]
        raw_base=base[use]
        for condition in INTERVENTIONS:
            changed,replays,raw=run(pool,arch,model,args.device,intervention=condition,capture=condition=="null")
            for j,item in enumerate(changed):
                item["mean_action_change_l2"]=float(np.linalg.norm(raw[j]-raw_base[j],axis=-1).mean())
                item["fixed_initial_state_action_change_l2"]=float(np.linalg.norm(raw[j,0]-raw_base[j,0]))
            ablation.extend(changed)
            if condition=="null" and replays:
                render(art,f"media/{tag}",{"removed-blueprint":replays[0]},parameters,args.epochs)
    if frozen_hash(model)!=after_hash: raise RuntimeError("Frozen weights changed during evaluation")
    final_trace={}
    for j,v in traces.items():
        row=v["row"]
        key=row["test"]+"-"+row["variant"]
        if key not in final_trace: final_trace[key]=v
    from dataclasses import replace
    p9=next(t for t in tests if t.suite=="T9")
    _,plain,_=run([replace(p9,edits=())],arch,model,args.device,capture=True)
    final_trace["T9-no-edit"]=plain[0]
    fail=[v for v in traces.values() if not v["row"]["success"]]
    if fail: final_trace["representative-failure"]=min(fail,key=lambda v:v["row"]["satisfaction"])
    render(art,f"media/{tag}",final_trace,params,args.epochs)
    result={"config":cfg,"parameters":params,"epochs":epochs,"semantic_pre":pre_metrics,"semantic_post":post_metrics,
            "metrics":rows+fixed,"ablations":ablation,"checkpoints":checkpoints,"best_epoch":best_epoch,
            "pretrained_checkpoint":pre_checkpoint,"weights_sha256_before_and_after":after_hash,
            "freeze_verified":True,"semantic_wall_seconds":sem_seconds,"wall_seconds":time.perf_counter()-clock,
            "job":os.environ.get("SLURM_JOB_ID"),**metadata(model,args.device)}
    art.json(f"runs/{arch}-s{seed}.json",result)
    print(f"FINISHED {arch} {seed} episodes={len(rows)} seconds={result['wall_seconds']:.1f}",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    p.add_argument("--stream",action="store_true")
    p.add_argument("--teacher",type=Path)
    p.add_argument("--study",choices=("pilot","full"),default="pilot")
    p.add_argument("--device",default="cuda")
    p.add_argument("--architectures",default="ABCDEF")
    p.add_argument("--seeds",default="1741")
    p.add_argument("--width",type=int,default=96)
    p.add_argument("--layers",type=int,default=4)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--updates",type=int,default=36)
    p.add_argument("--batch",type=int,default=112)
    p.add_argument("--semantic-batch",type=int,default=128)
    p.add_argument("--semantic-steps",type=int,default=400)
    p.add_argument("--semantic-examples",type=int,default=10000)
    p.add_argument("--teacher-count",type=int,default=96)
    p.add_argument("--trajectories",type=int,default=420)
    p.add_argument("--test-count",type=int,default=10)
    p.add_argument("--render-every-epochs",type=int,default=5)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--skip-dataset-artifacts",action="store_true")
    p.add_argument("--no-ablations",action="store_true")
    p.add_argument("--no-references",action="store_true")
    args=p.parse_args()
    if args.stream:
        art=Artifacts(stream=sys.stdout.buffer)
        sys.stdout=sys.stderr
    else:
        art=Artifacts(args.output)
    torch.set_num_threads(1 if args.device=="cuda" else 3)
    if args.device=="cuda":
        torch.set_float32_matmul_precision("high")
        print(torch.cuda.get_device_name(),flush=True)
    start=time.perf_counter()
    sem,semantic_seconds=semantic_data(args.semantic_examples,103271,args.workers) if any(
        k in args.architectures for k in "DE") else (None,0.)
    heldout={name:semantic_data(n,seed,args.workers,novel)[0] for name,n,seed,novel in
             (("familiar",1040,880301,False),("structural",1430,881651,True))}
    teacher=from_teacher(args.teacher,args.teacher_count) if "E" in args.architectures else None
    if "E" in args.architectures and teacher is None: raise RuntimeError("Need actual verified teacher annotations")
    t0=time.perf_counter()
    train_cases,_=bank("train",args.trajectories)
    valid_cases,_=bank("validation",max(90,min(300,args.trajectories//6)))
    train=Data(train_cases,args.device)
    validation=Data(valid_cases,args.device)
    tests,_=bank("test",args.test_count)
    identical=[set(c.eid for c in s) for s in (train_cases,valid_cases,tests)]
    if any(identical[i]&identical[j] for i,j in ((0,1),(0,2),(1,2))):
        raise RuntimeError("Physical split seed collision")
    from dataclasses import replace
    prog_data=[]
    for j in range(3):
        for suite,variant in (("T1","base"),("T8","hidden"),("T9","base")):
            seed=974421+819*j+ord(suite[-1])
            item=ticket(np.random.default_rng(seed),j,suite,variant,seed,alternative=1 if suite=="T1" else 0)
            if suite=="T9":
                changes=[]
                for tick,target in ((40,1.35),(80,-.78)):
                    source=item.source.replace("TRACK(velocity.x, 0.6,",f"TRACK(velocity.x, {target},")
                    changes.append((tick,replace(item,source=source,goal=(target,item.goal[1]),
                                                  objective_values=(target,item.objective_values[1]))))
                item=replace(item,edits=tuple(changes))
            prog_data.append(item)
    if not args.skip_dataset_artifacts:
        manifest={"study":args.study,"semantic_examples":args.semantic_examples,
                  "interpreter_dataset_seconds":semantic_seconds,"physical_trajectory_count":train.n,
                  "physical_transitions":train.n*STEPS,"validation_trajectories":validation.n,
                  "validation_transition_count":validation.n*STEPS,"episode_steps":STEPS,"settle_steps":SETTLE,
                  "training_seed_families":CASE_SEEDS,"heldout_semantic_generation_seeds":[880301,881651],
                  "heldout_physics_programs":len(tests),"direct_control_force_bounds_n":[-MAX_FORCE,MAX_FORCE],
                  "scope":"V5 generated dataset with no neural use of hidden physics",
                  "physical_demo_wall_seconds":train.elapsed+validation.elapsed}
        for name,data in (("train",train),("validation",validation)):
            s,u,y,i,v=data.cpu
            manifest[name]=art.arrays(f"datasets/{name}.npz",states=s,executed=u,expert=y,
                tokens=i,numbers=v,physics=arrays(data.tickets)["physical"],
                evaluator_goal=arrays(data.tickets)["goal"])
            art.data(f"programs/{name}.json.gz",gzip.compress(json.dumps([c.source for c in data.tickets]).encode(),3))
        art.data("programs/test.json.gz",gzip.compress(json.dumps([c.source for c in tests]).encode(),3))
        if sem is not None:
            manifest["semantics"]=art.arrays("datasets/semantic_interpreter.npz",tokens=sem[0],numbers=sem[1],
                                             tasks=sem[2],labels=sem[3],mask=sem[4])
        art.json("dataset_manifest.json",manifest)
        art.json("configs/experiment.json",{"job":os.getenv("SLURM_JOB_ID"),"config":vars(args)|{
            "output":str(args.output),"teacher":str(args.teacher)},"torch":torch.__version__,
            "setup_seconds":time.perf_counter()-t0,"rng_protocol":"matched order and separate physical/semantic seeding"})
    if not args.no_references:
        for ref in ("expert","feedback","estimator"):
            rows,traces,_=run(tests,ref,device=args.device,capture=True)
            art.json(f"runs/reference-{ref}.json",{"metrics":rows,"parameters":0,"architecture":ref})
            selected={}
            for t in traces.values():
                label=t["row"]["test"]+"-"+t["row"]["variant"]
                if label not in selected and t["row"]["test"] in ALIQUOTS: selected[label]=t
            render(art,f"media/references/{ref}",selected,0,0)
    for seed in map(int,args.seeds.split(",")):
        for arch in args.architectures:
            fit(args,arch,seed,art,train,validation,prog_data,tests,sem,heldout,teacher)
    art.json(f"completion-{args.seeds.replace(',','-')}-{args.architectures}.json",
             {"elapsed_seconds":time.perf_counter()-start,"study":args.study,"device":args.device,
              "job":os.environ.get("SLURM_JOB_ID"),"architectures":args.architectures,"seeds":args.seeds})

if __name__=="__main__":
    main()
