"""Triggered pilot extension. One learned one-step predictor and residual planner-free refinement."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.physics import MAX_FORCE
from v5.train import frozen_hash,metadata

from .data import Demonstrations, V5, RESULT
from .interleaved import Interleaved
from .model import count
from .train import exact

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--base",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--steps",type=int,default=10500)
    p.add_argument("--batch",type=int,default=384)
    p.add_argument("--seed",type=int,default=1741)
    args=p.parse_args()
    if args.out is None:
        wire=sys.stdin.buffer
        files=[exact(wire,int(wire.readline())) for _ in range(3)]
        art=Artifacts(stream=sys.stdout.buffer)
        sys.stdout=sys.stderr
    else:
        files=[V5/"datasets/train.npz",V5/"datasets/validation.npz",args.base]
        art=Artifacts(args.out)
    torch.set_num_threads(2)
    if args.device=="cuda": torch.set_float32_matmul_precision("high")
    t=time.perf_counter()
    train=Demonstrations("train",files[0])
    valid=Demonstrations("validation",files[1])
    base=torch.load(files[2],map_location="cpu",weights_only=True)
    cfg=base["config"]
    width=64
    torch.manual_seed(args.seed)
    model=Interleaved(cfg["architecture"],cfg["width"],width).to(args.device)
    model.base.load_state_dict(base["state_dict"],strict=True)
    if frozen_hash(model.base)!=base["weight_hash"]: raise ValueError("Base checkpoint does not match")
    par=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(par,lr=.001,weight_decay=.01,fused=args.device=="cuda")
    label=f"F-s{args.seed}-w{width}"
    config={"id":label,"architecture":"F","width":width,"seed":args.seed,"total_updates":args.steps,"batch":args.batch,
            "available_transitions":train.n*120,"parameters":sum(p.numel() for p in model.parameters()),
            "adapted_parameters":count(model),"base_architecture":cfg["architecture"],"base_width":cfg["width"],
            "base_checkpoint_hash":base["weight_hash"],"job":os.getenv("SLURM_JOB_ID"),"stage":"interleaved",
            "loss":"generic action MSE plus 0.35 generic normalized one-step transition MSE",
            "selection":"final checkpoint","device":args.device}
    art.json(f"configs/{label}.json",config)
    rng=np.random.default_rng(args.seed+42204)
    valid_rng=np.random.default_rng(68171)
    val_i=valid_rng.integers(valid.n,size=560); val_t=valid_rng.integers(120,size=560)
    obs0,y0=valid.take(val_i,val_t)
    test=torch.as_tensor(y0,device=args.device)
    history=[]
    distinct=np.zeros((train.n,120),bool)
    elapsed=0.
    clock=time.perf_counter()
    readings=[]
    print(f"START {label} steps={args.steps} total_params={config['parameters']}",flush=True)
    for step in range(args.steps+1):
        if step%750==0 or step==args.steps:
            if args.device=="cuda": torch.cuda.synchronize()
            elapsed+=time.perf_counter()-clock
            model.eval()
            with torch.inference_mode():
                y= model(obs0)
                initial=model.base(obs0)
                forecast=model.predict_state(obs0,valid.u[val_i,val_t])
                truth=torch.as_tensor(valid.x[val_i,val_t+1],device=args.device)
                values={"validation_mse_n2":float(torch.square(y-test).mean().item()*MAX_FORCE**2),
                        "initial_validation_mse_n2":float(torch.square(initial-test).mean().item()*MAX_FORCE**2),
                        "velocity_mae":float((forecast-truth)[:,2:].abs().mean()),
                        "position_mae":float((forecast-truth)[:,:2].abs().mean())}
            history.append({"step":step,"train_seconds":elapsed,
                            "train_mse_n2":float(torch.stack(readings).mean()*MAX_FORCE**2) if readings else None,
                            "unique_transitions_drawn":int(distinct.sum()),"training_transitions_drawn":step*args.batch,
                            **values,**metadata(model,args.device)})
            readings=[]
            art.json(f"training/{label}.json",{"config":config,"history":history})
            print(f"{label} step={step} val={values['validation_mse_n2']:.4f} initial={values['initial_validation_mse_n2']:.4f} velocity_mae={values['velocity_mae']:.4f} train_s={elapsed:.1f}",flush=True)
            clock=time.perf_counter()
        if step==args.steps: break
        model.train()
        ix=rng.integers(train.n,size=args.batch); k=rng.integers(120,size=args.batch)
        k[:args.batch//2]=rng.integers(34,size=args.batch//2)
        distinct[ix,k]=True
        ob,yy=train.take(ix,k)
        expected=torch.as_tensor((train.x[ix,k+1]-train.x[ix,k]),device=args.device)/model.scale
        applied=train.u[ix,k]/MAX_FORCE
        opt.param_groups[0]["lr"]=.001*(.2+.8*.5*(1+np.cos(np.pi*step/args.steps)))
        opt.zero_grad(set_to_none=True)
        est=model(ob)
        phys=(model.delta(ob.history,applied)-expected).square().mean()
        action=(est-torch.as_tensor(yy,device=args.device)).square().mean()
        (action+.35*phys).backward()
        torch.nn.utils.clip_grad_norm_(par,1.)
        opt.step()
        if step%10==0: readings.append(action.detach())
    assert frozen_hash(model.base)==base["weight_hash"]
    checkpoint=art.tensor(f"checkpoints/{label}.pt",{"config":config,"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                                                   "weight_hash":frozen_hash(model)})
    art.json(f"runs/{label}.json",{"config":config,"history":history,"checkpoint":checkpoint,
                                   "weight_hash":frozen_hash(model),"train_seconds":elapsed})
    art.json("completion-interleaved.json",{"wall_seconds":time.perf_counter()-t,"job":config["job"],"base_frozen":True})
if __name__=="__main__": main()
