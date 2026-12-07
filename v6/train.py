"""Shared demonstration training and length-framed, hashed checkpoint output."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.train import frozen_hash,metadata
from .data import Replay
from .model import Batch,Policy,count,Temporal


def read_file(stream):
    n=int(stream.readline())
    data=stream.read(n)
    if len(data)!=n: raise IOError("Truncated input archive")
    return BytesIO(data)


def model_batch(replay,index):
    h,a,g,r,s,t,m,w,y=replay.batch(index)
    return Batch(h,a,g,r,s,t,Temporal(*(m[:,i].astype(bool) for i in range(3))),w),y


def checkpoint(art,file,model,cfg,step):
    return art.tensor(file,{"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
       "weight_hash":frozen_hash(model),"config":cfg,"step":step})


def main(policy_factory=Policy,batch_factory=model_batch):
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--arches",default="ACD")
    p.add_argument("--seeds",default="1741")
    p.add_argument("--width",type=int,default=96)
    p.add_argument("--widths",type=int,nargs="+",help="One width per architecture, in --arches order")
    p.add_argument("--label",default="pilot")
    p.add_argument("--steps",type=int,default=5200)
    p.add_argument("--every",type=int,default=650)
    p.add_argument("--batch",type=int,default=384)
    p.add_argument("--progress",action="store_true")
    p.add_argument("--extend-steps",type=int,default=0,
                   help="Optional continuation at the matched schedule's terminal learning rate")
    a=p.parse_args()
    widths=a.widths if a.widths is not None else [a.width]*len(a.arches)
    if len(widths)!=len(a.arches) or any(w<=0 or w%4 for w in widths):
        p.error("Specify one positive width divisible by four per architecture")
    if a.extend_steps<0 or (a.extend_steps and (a.steps<2*a.every or a.steps%a.every)):
        p.error("Continuation requires a matched budget ending on a validation interval with two prior intervals")
    clock=time.perf_counter()
    torch.set_num_threads(2)
    if a.output:
        raw=[a.data/f"{k}.npz" for k in ("train","validation")]
        art=Artifacts(a.output)
    else:
        raw=[read_file(sys.stdin.buffer) for _ in range(2)]
        art=Artifacts(stream=sys.stdout.buffer)
        sys.stdout=sys.stderr
    tr,va=map(Replay,raw)
    if a.device=="cuda": torch.set_float32_matmul_precision("high")
    fixed_validation=[batch_factory(va,va.ids(np.random.default_rng(14819+i*7),480)) for i in range(4)]
    for seed in map(int,a.seeds.split(",")):
        for key,width in zip(a.arches,widths):
            torch.manual_seed(seed)
            model=policy_factory(key,width).to(a.device)
            model_id=f"{key}-s{seed}-w{width}"
            rng=np.random.default_rng(seed+144305)
            optim=torch.optim.AdamW(model.parameters(),lr=.00125,weight_decay=.01,fused=a.device=="cuda")
            job=os.getenv("SLURM_JOB_ID")
            cfg={"id":model_id,"architecture":key,"parameters":count(model),"seed":seed,"width":width,
                "steps":a.steps,"batch":a.batch,"available_trajectories":tr.n,"job":job,
                "stage":a.label,"lr":.00125,"training_loss":"mean squared error on normalized pusher command",
                "model_observations":"public observations, geometry, compiled blueprint and recent commands"}
            cfg.update(getattr(model,"experiment_config",{}))
            art.json(f"configs/{model_id}.json",cfg)
            history=[]
            pshots=[]
            mark=time.perf_counter()
            loss_window=[]
            elapsed=0.
            drawn=np.zeros(tr.labels.shape[:2],bool)
            print(f"START {model_id} train_n={tr.n} parameters={cfg['parameters']}",flush=True)
            end=a.steps+a.extend_steps
            for step in range(end+1):
                if step%a.every==0 or step in (a.steps,end):
                    if a.device=="cuda": torch.cuda.synchronize()
                    elapsed+=time.perf_counter()-mark
                    model.eval()
                    with torch.inference_mode():
                        value=float(torch.stack([F_MSE(model(b)[0],torch.as_tensor(y,device=a.device))
                                               for b,y in fixed_validation]).mean())
                    event={"step":step,"validation_mse":value,"train_mse":float(torch.stack(loss_window).mean()) if loss_window else None,
                           "optimizer_interval_seconds":elapsed,"unique_transition_indices_seen":int(drawn.sum()),
                           "draws":step*a.batch,**(metadata(model,a.device) if step in (0,a.steps,end) else {})}
                    loss_window=[]
                    history.append(event)
                    live_prefix="continuation/" if step>a.steps else ""
                    art.json(f"{live_prefix}training/{model_id}.json",{"config":cfg,"history":history})
                    if a.progress and (step in (0,a.every,2*a.every,4*a.every,a.steps)):
                        path=f"training_progress/{model_id}/step-{step:05d}.pt"
                        pshots.append(checkpoint(art,path,model,cfg,step))
                    print(f"{model_id} step={step} validation={value:.5f} time={elapsed:.1f}",flush=True)
                    mark=time.perf_counter()
                if step==a.steps:
                    content=checkpoint(art,f"checkpoints/{model_id}.pt",model,cfg,step)
                    run={"config":cfg,"history":history,"checkpoint":content,"training_progress":pshots,
                         "weight_hash":frozen_hash(model)}
                    if a.extend_steps:
                        earlier,prior,last=[item["validation_mse"] for item in history[-3:]]
                        relative_drop=(earlier-last)/max(earlier,1e-12)
                        most_recent_drop=(prior-last)/max(prior,1e-12)
                        qualifies=relative_drop>=.03 and most_recent_drop>=.01
                        run["continuation"]={"selected":qualifies,"relative_drop_two_intervals":relative_drop,
                                             "relative_drop_last_interval":most_recent_drop,"extra_steps":a.extend_steps}
                    art.json(f"runs/{model_id}.json",run)
                    print(f"MATCHED {model_id} train_seconds={elapsed:.2f}",flush=True)
                    if not a.extend_steps or not qualifies: break
                    print(f"CONTINUE {model_id} for {a.extend_steps} more updates",flush=True)
                    mark=time.perf_counter()
                if step==end:
                    extended={**cfg,"matched_steps":a.steps,"steps":end,"stage":"continuation"}
                    content=checkpoint(art,f"continuation/checkpoints/{model_id}.pt",model,extended,step)
                    art.json(f"continuation/runs/{model_id}.json",{"config":extended,"history":history,
                        "checkpoint":content,"training_progress":[],"weight_hash":frozen_hash(model)})
                    break
                model.train()
                p=tr.ids(rng,a.batch)
                drawn[p]=True
                batch,y=batch_factory(tr,p)
                target=torch.as_tensor(y,device=a.device)
                optim.param_groups[0]["lr"]=.00125*(.25+.75*.5*(1+np.cos(np.pi*min(step,a.steps)/a.steps)))
                optim.zero_grad(set_to_none=True)
                guess,_=model(batch)
                loss=F_MSE(guess,target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optim.step()
                if step%10==0: loss_window.append(loss.detach())
            print(f"COMPLETE {model_id} train_seconds={elapsed:.2f}",flush=True)
    art.json(f"completion-{a.label}.json",{"job":os.getenv("SLURM_JOB_ID"),"seconds":time.perf_counter()-clock,
                                         "architectures":a.arches,"seeds":a.seeds})
def F_MSE(a,b): return torch.square(a-b).mean()
if __name__=="__main__": main()
