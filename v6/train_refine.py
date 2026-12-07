"""Single-seed refinement fit using only demonstrated physical transitions."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.train import frozen_hash,metadata
from .data import Replay
from .model import count
from .refine import Refiner,HORIZON
from .train import checkpoint,read_file,model_batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path);p.add_argument("--data",type=Path);p.add_argument("--base",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--steps",type=int,default=7500)
    p.add_argument("--width",type=int,default=64);p.add_argument("--batch",type=int,default=320)
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.out:
        files=[args.data/"train.npz",args.data/"validation.npz",args.base]
        art=Artifacts(args.out)
    else:
        files=[read_file(sys.stdin.buffer) for _ in range(3)]
        art=Artifacts(stream=sys.stdout.buffer);sys.stdout=sys.stderr
    tr,va=map(Replay,files[:2])
    old=torch.load(files[2],map_location="cpu",weights_only=True)
    if args.device=="cuda": torch.set_float32_matmul_precision("high")
    torch.manual_seed(1741)
    model=Refiner(old["config"]["width"],args.width).to(args.device)
    model.base.load_state_dict(old["state_dict"],strict=True)
    assert frozen_hash(model.base)==old["weight_hash"]
    trainable=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=.001,weight_decay=.01,fused=args.device=="cuda")
    job=os.getenv("SLURM_JOB_ID")
    label=f"F-s1741-w{args.width}"
    cfg={"id":label,"seed":1741,"architecture":"F","width":args.width,"parameters":count(model),
         "adapted_parameters":sum(p.numel() for p in trainable),"base_width":old["config"]["width"],
         "base_hash":old["weight_hash"],"job":job,"steps":args.steps,"batch":args.batch,"stage":"refine",
         "training_loss":"generic action cloning + normalized one-/three-step state prediction",
         "available_trajectories":tr.n,"horizon":HORIZON}
    art.json(f"configs/{label}.json",cfg)
    rng=np.random.default_rng(288140)
    val=va.ids(np.random.default_rng(88135),480)
    vb,vy=model_batch(va,val)
    vt=torch.as_tensor(vy,device=args.device)
    hx=[]
    recorded=np.zeros(tr.labels.shape[:2],bool)
    wall=time.perf_counter(); mark=wall; elapsed=0.
    def state_loss(a,b):
        scale=model.world.scale
        residual=a-b
        angle=torch.atan2(torch.sin(residual[...,4:5]),torch.cos(residual[...,4:5]))
        err=torch.cat((residual[...,:4],angle,residual[...,5:6]),dim=-1)/scale
        return err[:,:4].square().mean()
    for k in range(args.steps+1):
        if k%1250==0 or k==args.steps:
            if args.device=="cuda":torch.cuda.synchronize()
            elapsed+=time.perf_counter()-mark
            model.eval()
            with torch.inference_mode():
                initial=model.base(vb)[0]
                refined=model(vb)[0]
                follow=model.world.predict(vb.history,vb.actions,vb.geometry,va.actions[val])
                actual=torch.as_tensor(va.states[val[0],val[1]+1],device=args.device)
                hx.append({"step":k,"train_mse":None,"validation_mse":float((refined-vt).square().mean()),
                       "initial_validation_mse":float((initial-vt).square().mean()),
                       "position_mae":float((follow[:,:4,:2]-actual[:,:4,:2]).abs().mean()),
                       "velocity_mae":float((follow[:,:4,2:4]-actual[:,:4,2:4]).abs().mean()),
                       "rotation_mae":float(torch.atan2(torch.sin(follow[:,1:4,4]-actual[:,1:4,4]),
                                            torch.cos(follow[:,1:4,4]-actual[:,1:4,4])).abs().mean()),
                       "unique_transition_indices_seen":int(recorded.sum()),"draws":k*args.batch,
                       "optimizer_interval_seconds":elapsed,**(metadata(model,args.device) if k in (0,args.steps) else {})})
            art.json(f"training/{label}.json",{"config":cfg,"history":hx})
            print(f"{label} step={k} validation={hx[-1]['validation_mse']:.5f} position_mae={hx[-1]['position_mae']:.5f} elapsed={elapsed:.1f}",flush=True)
            mark=time.perf_counter()
        if k==args.steps:break
        model.train()
        ids,ticks=tr.ids(rng,args.batch)
        ticks=np.minimum(ticks,tr.actions.shape[1]-HORIZON)
        recorded[ids,ticks]=True
        obs,y=model_batch(tr,(ids,ticks))
        targets=torch.as_tensor(y,device=args.device)
        x1=torch.as_tensor(tr.states[ids,ticks+1],device=args.device)
        x3=torch.as_tensor(tr.states[ids,ticks+HORIZON],device=args.device)
        provided=[tr.actions[ids,ticks+j] for j in range(HORIZON)]
        opt.param_groups[0]["lr"]=.001*(.25+.75*.5*(1+np.cos(np.pi*k/args.steps)))
        opt.zero_grad(set_to_none=True)
        u,_=model(obs)
        pred=model.world.predict(obs.history,obs.actions,obs.geometry,provided[0])
        predicted,_=model.world.rollout(obs.history,obs.actions,obs.geometry,provided)
        loss=(u-targets).square().mean()+.28*(state_loss(pred,x1)+.16*state_loss(predicted[:,-1],x3))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable,1.)
        opt.step()
    assert frozen_hash(model.base)==old["weight_hash"]
    c=checkpoint(art,f"checkpoints/{label}.pt",model,cfg,args.steps)
    art.json(f"runs/{label}.json",{"config":cfg,"history":hx,"checkpoint":c,"training_progress":[],"weight_hash":frozen_hash(model)})
    art.json("completion-refine.json",{"job":job,"seconds":time.perf_counter()-wall,"base_frozen":True})
if __name__=="__main__": main()
