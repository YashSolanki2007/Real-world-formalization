"""Learn short contact outcomes from actual simulator samples of proposed pushes."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v52.physics import Simulator,sample
from v7.formal import dot,length,normalize
from v8.interpreter import OP,OBJECT,DX,DY,TX,TY,ERROR,WIDTH,OP_ID
from v9.control import geometry
from .fixtures import RESULT,SPLITS


FEATURES=143
SEEDS=(1741,2647,3571)
STEPS=2500
BATCH=256


def features(h,u,g,body,delta,history=True):
    if not history:
        h=np.repeat(h[:,-1:],4,axis=1)
        u=np.zeros_like(u)
    h=h.copy()
    h[...,:2]-=h[:,-1:,0:1,:2]
    h[...,4]/=3.14159
    onehot=np.eye(3,dtype=np.float32)[body-1]
    return np.concatenate((h.reshape(len(h),-1),u.reshape(len(h),-1),g.reshape(len(h),-1)*8,onehot,delta*5),axis=1).astype(np.float32)


class Response(nn.Module):
    def __init__(self,history):
        super().__init__()
        self.history=history
        self.net=nn.Sequential(nn.Linear(FEATURES,112),nn.SiLU(),nn.Linear(112,112),nn.SiLU(),nn.Linear(112,8))

    def forward(self,x): return self.net(x)

    @torch.inference_mode()
    def predict(self,h,u,g,body,delta):
        result=self(torch.from_numpy(features(h,u,g,body,delta,self.history)))
        return (result[:,:6].numpy().reshape(-1,3,2)*.10,
               torch.sigmoid(result[:,6]).numpy(),F.softplus(result[:,7]).numpy()*.10)


def gather(split,n,stress=False):
    rng=np.random.default_rng(SPLITS[split]);sim=Simulator()
    fixture=sample(rng,n,"unfamiliar")
    state,shape,physical=fixture.state,fixture.geometry,fixture.hidden
    row=np.arange(n); body=rng.integers(1,4,n)
    direction=normalize(rng.normal(size=(n,2)).astype(np.float32))[0]
    tangent=np.stack((-direction[:,1],direction[:,0]),axis=-1)
    angle=state[row,body,4]
    longitudinal=np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    radius,span=shape[row,body].T
    rim=shape[:,0,0]
    reach=radius+span*np.abs(dot(direction,longitudinal))+rim
    state[:,0,:2]=state[row,body,:2]-direction*(reach+rng.uniform(.004,.071,n))[:,None]+tangent*rng.normal(0,.018,(n,1))
    hard=np.zeros(n,bool)
    if stress:
        hard=rng.random(n)<.48
        pusher_offset=rng.choice([-1.,1.],n)*rng.uniform(.085,.20,n)
        state[hard,0,:2]+=tangent[hard]*pusher_offset[hard,None]
        jam=hard&(rng.random(n)<.42)
        state[jam,4,:2]=state[jam,body[jam],:2]+direction[jam]*(radius[jam]+span[jam]+shape[jam,4,0]+.011)[:,None]
        state[:,:,:2]=np.clip(state[:,:,:2],[-.66,-.47],[.66,.47])
    history=[];commands=[]
    disturbance_group=(rng.random(n)<.37)|hard
    pre_noise=rng.uniform(.02,.13,(n,1))
    for _ in range(4):
        move=direction*rng.uniform(.03,.48,(n,1))+tangent*rng.normal(0,pre_noise)
        history.append(state)
        commands.append(move.astype(np.float32))
        state,_=sim(state,shape,physical,move)
    period=4
    history=history[1:]+[state]
    commands=commands[-period:]
    h=np.stack(history,axis=1).astype(np.float32)
    u=np.stack(commands,axis=1).astype(np.float32)
    goal_direction=normalize(direction+tangent*rng.normal(0,.24,(n,1)))[0]
    if stress:
        angle=rng.uniform(.59,1.20,n)*rng.choice([-1,1],n)
        goal_direction[hard]=direction[hard]*np.cos(angle[hard])[:,None]+tangent[hard]*np.sin(angle[hard])[:,None]
    size=rng.uniform(.026,.108,n).astype(np.float32)
    delta=goal_direction*size[:,None]
    record=np.zeros((n,WIDTH),np.float32)
    record[:,OP]=OP_ID["PUSH"]
    record[:,OBJECT]=body
    record[:,DX:DY+1]=goal_direction
    record[:,TX:TY+1]=delta
    record[:,ERROR]=size*.91+.026
    initial=state.copy()
    ended=np.zeros(n,bool); contact=np.zeros(n,bool)
    for tick in range(12):
        position=state[row,body,:2]-initial[row,body,:2]
        ended|=(dot(position,goal_direction)>size)
        action=geometry(state,shape,record,np.zeros(2,bool)).teacher
        action[ended]=0
        impulse=np.zeros_like(state[...,:2])
        if tick in (2,3,4):
            impulse[:,1:4]=rng.normal(0,1.75,(n,3,2))*disturbance_group[:,None,None]
            if stress: impulse[hard,body[hard]]-=goal_direction[hard]*1.8
        state,actual=sim(state,shape,physical,action,impulse)
        contact|=actual[row,body-1].astype(bool)
    all_movement=state[:,1:4,:2]-initial[:,1:4,:2]
    productive=contact&(dot(all_movement[row,body-1],goal_direction)>.46*size)
    return {"history":h,"commands":u,"geometry":shape,"body":body,"delta":delta,
            "displacement":all_movement.astype(np.float32),"productive":productive.astype(np.float32),
            "disturbed":disturbance_group}


def prepare(out,stress=False):
    torch.set_num_threads(2)
    art=Artifacts(out)
    start=time.perf_counter()
    tr=gather("response_train",12000,stress)
    va=gather("response_calibration",3000,stress)
    receipt=art.arrays("training/response_replay.npz",**{"train_"+k:v for k,v in tr.items()},**{"calibration_"+k:v for k,v in va.items()})
    art.json("training/data_manifest.json",{"data":receipt,"training_samples":len(tr["body"]),"calibration_samples":len(va["body"]),
             "train_disturbed":int(tr["disturbed"].sum()),"calibration_disturbed":int(va["disturbed"].sum()),
             "train_productive":int(tr["productive"].sum()),"calibration_productive":int(va["productive"].sum()),
             "contact_stress_protocol":stress,
             "labels":"real V9 feedback push outcomes at 12 ticks, including all three object movements and productive contact",
             "simulation_wall_seconds":time.perf_counter()-start})


def fit(out):
    torch.set_num_threads(2)
    art=Artifacts(out)
    with np.load(out/"training/response_replay.npz") as file:
        tr={k.removeprefix("train_"):file[k] for k in file.files if k.startswith("train_")}
        va={k.removeprefix("calibration_"):file[k] for k in file.files if k.startswith("calibration_")}
    def make(pool,keep_history):
        x=features(*(pool[k] for k in ("history","commands","geometry","body","delta")),keep_history)
        y=pool["displacement"].reshape(len(x),6)*10
        return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(pool["productive"])
    for seed in SEEDS:
        for history in (False,True):
            label="history" if history else "current"
            began=time.perf_counter()
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            model=Response(history)
            opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.01)
            x,y,b=make(tr,history);val_x,val_y,val_b=make(va,history)
            stages=[]
            for step in range(STEPS+1):
                if step%500==0:
                    with torch.inference_mode():
                        valid=model(val_x)
                        mae=torch.abs(valid[:,:6]-val_y).mean(1)*.10
                        predicted=F.softplus(valid[:,7])*.10
                        stages.append({"step":step,"calibration_displacement_mae_m":float(mae.mean()),
                                       "calibration_productive_brier":float((torch.sigmoid(valid[:,6])-val_b).square().mean()),
                                       "calibration_mean_predicted_error_m":float(predicted.mean())})
                if step==STEPS: break
                index=rng.integers(len(x),size=BATCH)
                result=model(x[index])
                expect=y[index]
                error=(expect-result[:,:6]).abs().mean(1)
                loss=F.smooth_l1_loss(result[:,:6],expect)+.12*F.binary_cross_entropy_with_logits(result[:,6],b[index])
                loss+=.25*F.smooth_l1_loss(F.softplus(result[:,7]),error.detach())
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            model.eval()
            settings={"seed":seed,"history":history,"parameters":sum(p.numel() for p in model.parameters()),"steps":STEPS,"batch":BATCH}
            receipt=art.tensor(f"checkpoints/{label}-{seed}.pt",{"config":settings,"weights":model.state_dict(),"hash":frozen_hash(model)})
            art.json(f"runs/{label}-{seed}.json",{"config":settings,"curves":stages,"checkpoint":receipt,
                     "fit_cpu_seconds":time.perf_counter()-began})
            print(label,seed,settings["parameters"],stages[-1],flush=True)


def load(path):
    f=torch.load(path,map_location="cpu",weights_only=True)
    model=Response(f["config"]["history"]).eval()
    model.load_state_dict(f["weights"],strict=True)
    assert frozen_hash(model)==f["hash"]
    return model


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("prepare","fit"));p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--stress",action="store_true")
    args=p.parse_args()
    if args.command=="prepare": prepare(args.out,args.stress)
    else: fit(args.out)
