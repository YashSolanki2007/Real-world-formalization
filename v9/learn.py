"""A compact object-frame push correction, with matched recovery data budgets."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v52.physics import Simulator
from v6.data import Replay,RESULT as V6,training_groups
from v6.interface import Temporal
from v6.rollout import observation_history,play
from v7.formal import dot
from v8.evaluate import SEEDS
from v8.interpreter import AGE,OP,OP_ID,Machine
from v8.language import compile_program
from v8.model import RESULT as V8,load as load_v8
from .control import Controller,PROCEDURE,RESULT,geometry,vector


FIELDS=51
CAP=.40
STEPS=2400
BATCH=256
AUXILIARY=6144


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(FIELDS,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x): return CAP*torch.tanh(self.net(x))

    def predict(self,features,normal):
        motion=self(torch.from_numpy(features)).numpy()
        tangent=np.stack((-normal[:,1],normal[:,0]),axis=-1)
        return normal*motion[:,:1]+tangent*motion[:,1:2]


class Collector:
    def __init__(self):
        self.inputs=[];self.outputs=[];self.hard=[]

    def __call__(self,features,contract,record,tick):
        selected=(record[:,OP]==OP_ID["PUSH"])&contract.valid
        if not selected.any(): return
        direction=contract.normal[selected]
        tangent=np.stack((-direction[:,1],direction[:,0]),axis=-1)
        delta=(contract.teacher-contract.base)[selected]
        self.inputs.append(features[selected])
        self.outputs.append(np.stack((dot(delta,direction),dot(delta,tangent)),axis=-1).clip(-CAP,CAP))
        # Target speed is the final frame's object-velocity projection (column 20).
        observed=features[selected,20]
        self.hard.append((record[selected,AGE]>=2)&((observed<.035)|(np.abs(features[selected,49])>.11)))

    def arrays(self): return tuple(np.concatenate(x,axis=0) for x in (self.inputs,self.outputs,self.hard))


def archived(path,limit,seed):
    replay=Replay(path)
    rng=np.random.default_rng(seed)
    notes=Collector()
    rows_sample=rng.permutation(replay.n)[:limit]
    for index,desc in enumerate(replay.groups):
        selection=rows_sample[replay.group[rows_sample]==index]
        if not len(selection): continue
        observations=replay.states[selection]
        commands=replay.actions[selection]
        shape=replay.geometry[selection]
        regions=replay.regions[selection]
        phases=desc["phases"]
        for phase,(start,source) in enumerate(phases):
            machine=Machine(compile_program(source,PROCEDURE),len(selection),strict_contact=True)
            monitor=Temporal.empty(len(selection))
            end=phases[phase+1][0] if phase+1<len(phases) else commands.shape[1]
            for tick in range(start,end):
                history,previous=observation_history(observations,commands,tick)
                witness=replay.contact[selection,tick-1,3].astype(bool) if tick>start else None
                record,goal=machine.step(history[:,-1],shape,regions,tick,monitor,witness)
                monitor=goal.temporal
                selected=record[:,OP]==OP_ID["PUSH"]
                if selected.any():
                    hr,pr,g,rec=(a[selected] for a in (history,previous,shape,record))
                    contract=geometry(hr[:,-1],g,rec,goal.fixed_mask)
                    notes(vector(hr,pr,g,rec,contract),contract,rec,tick)
    return notes.arrays()


def collect(out):
    torch.set_num_threads(2)
    start=time.perf_counter()
    dataset=V6/"main_data/datasets"
    base=archived(dataset/"train.npz",3000,64821)
    val=archived(dataset/"validation.npz",503,92567)
    notes=Collector()
    simulator=Simulator()
    existing,*_=load_v8(V8/"checkpoints/M-s1741-w132.pt")
    cases=training_groups("train",180)
    for group in cases:
        # Moderate publicly observed disturbances exercise approach-to-push recovery.
        from dataclasses import replace
        for disturbance in ("motor_noise","disturbance"):
            fixture=replace(group,physics=disturbance)
            controller=Controller(executor=existing,collector=notes)
            play(simulator,fixture,"v9_collection",controller)
    take=notes.arrays()
    rng=np.random.default_rng(58301)
    hard=np.flatnonzero(take[2]); easy=np.flatnonzero(~take[2]); n=min(AUXILIARY,len(take[0]),len(base[0])//2)
    rare=min(n*3//4,len(hard))
    common=min(n-rare,len(easy)); rare=n-common
    if rare>len(hard): raise ValueError("Recovery pool is too small")
    wet=np.concatenate((rng.permutation(hard)[:rare],rng.permutation(easy)[:common]))
    choice=rng.permutation(len(base[0])); use=choice[:n]; public=choice[n:]
    art=Artifacts(out)
    receipt=art.arrays("training/push_replay.npz",base_x=base[0][public],base_y=base[1][public],control_x=base[0][use],
                 control_y=base[1][use],recovery_x=take[0][wet],recovery_y=take[1][wet],val_x=val[0],val_y=val[1])
    art.json("training/pool.json",{"archived_trajectories_sampled":3000,"validation_trajectories":503,
             "base_frames":len(public),"additional_frames_each":n,"recovery_candidates":len(take[0]),"recovery_hard_selected":rare,
             "validation_frames":len(val[0]),"closed_loop_training_trajectories":2*sum(len(x.ids) for x in cases),
             "rollout_driver":"V8 seed 1741 on PUSH with V9 geometry and sequencing in other phases",
             "targets":"same publicly observed stabilizing teacher correction for both pools",
             "data":receipt,"cpu_seconds":time.perf_counter()-start})


def train(out):
    torch.set_num_threads(2)
    art=Artifacts(out)
    with np.load(out/"training/push_replay.npz") as replay:
        data={k:torch.from_numpy(replay[k]) for k in replay.files}
    common,n=len(data["base_x"]),len(data["control_x"])
    assert n==len(data["recovery_x"])
    for seed in SEEDS:
        for design in ("control","recovery"):
            mark=time.perf_counter()
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            net=Residual()
            adam=torch.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.01)
            history=[]
            for step in range(STEPS+1):
                if step%300==0 or step==STEPS:
                    with torch.inference_mode(): mse=float(torch.square(net(data["val_x"])-data["val_y"]).mean())
                    history.append({"step":step,"validation_mse":mse})
                if step==STEPS: break
                a,b=rng.integers(common,size=BATCH//2),rng.integers(n,size=BATCH//2)
                x=torch.cat((data["base_x"][a],data[design+"_x"][b]))
                y=torch.cat((data["base_y"][a],data[design+"_y"][b]))
                adam.param_groups[0]["lr"]=.00125*(.25+.75*.5*(1+np.cos(np.pi*step/STEPS)))
                adam.zero_grad(set_to_none=True)
                torch.square(net(x)-y).mean().backward()
                adam.step()
            config={"design":design,"seed":seed,"steps":STEPS,"batch":BATCH,"parameters":sum(p.numel() for p in net.parameters())}
            receipt=art.tensor(f"checkpoints/{design}-{seed}.pt",{"weights":net.state_dict(),"config":config,"hash":frozen_hash(net)})
            art.json(f"runs/{design}-{seed}.json",{"config":config,"checkpoint":receipt,"history":history,"seconds":time.perf_counter()-mark})
            print(design,seed,config["parameters"],history[-1],flush=True)


def load_residual(path):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    net=Residual().eval()
    net.load_state_dict(ck["weights"],strict=True)
    assert frozen_hash(net)==ck["hash"]
    return net


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("collect","train"));p.add_argument("--out",type=Path,default=RESULT)
    args=p.parse_args();{"collect":collect,"train":train}[args.command](args.out)
