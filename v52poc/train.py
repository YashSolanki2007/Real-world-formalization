"""Matched behavioral cloning. Only archived V5 actions provide supervision."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.physics import MAX_FORCE
from v5.train import frozen_hash,metadata

from .data import Demonstrations,V5
from .model import ActivePolicy,count


def exact(stream,n):
    out=stream.read(n)
    if len(out)!=n: raise IOError("Truncated demonstration stream")
    return BytesIO(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--alpha",type=float,default=.00105)
    p.add_argument("--steps",type=int,default=5000)
    p.add_argument("--every",type=int,default=500)
    p.add_argument("--batch",type=int,default=384)
    p.add_argument("--width",type=int,default=96)
    p.add_argument("--arches",default="BCDAE")
    p.add_argument("--seeds",default="1741")
    p.add_argument("--label",default="pilot")
    p.add_argument("--trajectories",type=int)
    args=p.parse_args()
    torch.set_num_threads(2)
    clock=time.perf_counter()
    if args.out is None:
        incoming=sys.stdin.buffer
        src=[exact(incoming,int(incoming.readline())) for _ in range(2)]
        artifacts=Artifacts(stream=sys.stdout.buffer)
        sys.stdout=sys.stderr
    else:
        src=[V5/"datasets"/f"{name}.npz" for name in ("train","validation")]
        artifacts=Artifacts(args.out)
    train=Demonstrations("train",src[0],args.trajectories)
    valid=Demonstrations("validation",src[1])
    if args.device=="cuda": torch.set_float32_matmul_precision("high")
    print(f"Loaded V5 trajectories {train.n}/{valid.n}. Compilation wall {train.load_seconds+valid.load_seconds:.2f}s.",flush=True)
    valid_batches=[valid.draw(np.random.default_rng(i+37190),450) for i in range(4)]
    for seed in map(int,args.seeds.split(",")):
        for arch in args.arches:
            torch.manual_seed(seed)
            model=ActivePolicy(arch,args.width).to(args.device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=args.alpha,weight_decay=.01,fused=args.device=="cuda")
            pay=np.random.default_rng(seed+42204)
            params=count(model)
            label=f"{arch}-s{seed}-w{args.width}"
            if args.trajectories: label+=f"-n{args.trajectories}"
            job=os.environ.get("SLURM_JOB_ID")
            run={"architecture":arch,"width":args.width,"seed":seed,"parameters":params,"batch":args.batch,
                 "total_updates":args.steps,"available_transitions":train.n*120,"job":job,"label":label,
                 "stage":args.label,"loss":"mean squared error on normalized V5 expert actions",
                 "selection":"final fixed-budget checkpoint","device":args.device}
            artifacts.json(f"configs/{label}.json",run)
            tr=[]
            elapsed=0.
            selection={}
            observed=np.zeros((train.n,120),bool)
            print(f"START {label} steps={args.steps} params={params}",flush=True)
            begin=time.perf_counter()
            interval=[]
            for step in range(args.steps+1):
                if step%args.every==0 or step==args.steps:
                    if args.device=="cuda": torch.cuda.synchronize()
                    elapsed+=time.perf_counter()-begin
                    model.eval()
                    with torch.inference_mode():
                        valid_mse=float(torch.stack([torch.square(model(b)-torch.as_tensor(y,device=args.device)).mean()
                                                   for b,y in valid_batches]).mean().cpu())
                    train_mse=float(torch.stack(interval).mean().cpu()) if interval else None
                    interval=[]
                    e={"step":step,"train_seconds":elapsed,"validation_mse_n2":valid_mse*MAX_FORCE**2,
                       "train_mse_n2":None if train_mse is None else train_mse*MAX_FORCE**2,
                       "training_transitions_drawn":step*args.batch,"unique_transitions_drawn":int(observed.sum()),
                       **metadata(model,args.device)}
                    tr.append(e)
                    artifacts.json(f"training/{label}.json",{"config":run,"history":tr})
                    print(f"{label} step={step} val_mse={e['validation_mse_n2']:.4f} train_s={elapsed:.1f}",flush=True)
                    begin=time.perf_counter()
                if step==args.steps: break
                model.train()
                ix=pay.integers(train.n,size=args.batch); ticks=pay.integers(120,size=args.batch)
                ticks[:args.batch//2]=pay.integers(34,size=args.batch//2)
                observed[ix,ticks]=True
                obs,y=train.take(ix,ticks)
                target=torch.as_tensor(y,device=args.device)
                optimizer.param_groups[0]["lr"]=args.alpha*(.18+.82*.5*(1+np.cos(np.pi*step/args.steps)))
                optimizer.zero_grad(set_to_none=True)
                prediction=model(obs)
                loss=torch.square(prediction-target).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                if step%8==0: interval.append(loss.detach())
            weights=frozen_hash(model)
            selection=artifacts.tensor(f"checkpoints/{label}.pt",
                      {"config":run,"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                       "weight_hash":weights})
            artifacts.json(f"runs/{label}.json",{"config":run,"history":tr,"checkpoint":selection,
                                                 "weight_hash":weights,"train_seconds":elapsed})
            print(f"COMPLETE {label} {elapsed:.1f}s",flush=True)
    artifacts.json(f"completion-{args.label}.json",{"wall_seconds":time.perf_counter()-clock,"job":os.environ.get("SLURM_JOB_ID"),
                                                    "dataset_compile_seconds":train.load_seconds+valid.load_seconds})
if __name__=="__main__": main()
