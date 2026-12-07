"""Learned contact forecasts and one symbolic-neural refinement stage."""
from dataclasses import replace
import time

import numpy as np
import torch
from torch import nn

from .expert import contact_policy
from .interface import Temporal,compile,execute,enforce
from .model import Policy,Batch,dense,RULES,FEATURES

HORIZON=3


class World(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.encoder=dense(4*7+2+2,width,width)
        self.contact=dense(2*width+6,width,width)
        self.delta=dense(width*2,width,6)
        self.register_buffer("scale",torch.tensor([.055,.055,.23,.23,.17,1.3]))

    def predict(self,history,prior,geometry,action):
        device=self.scale.device
        hist=torch.as_tensor(history,dtype=torch.float32,device=device)
        g=torch.as_tensor(geometry,device=device)
        act=torch.as_tensor(action,device=device)
        current=hist[:,-1]
        expanded=torch.cat((hist[...,:4],torch.sin(hist[...,4:5]),torch.cos(hist[...,4:5]),
                            hist[...,5:6]*.3),dim=-1).transpose(1,2).flatten(2)
        state=self.encoder(torch.cat((expanded,g,act[:,None].expand(-1,5,-1)),dim=-1))
        relative=current[:,None,:,:4]-current[:,:,None,:4]
        d=torch.linalg.vector_norm(relative[...,:2],dim=-1)
        sum_rad=g[:,None,:,0]+g[:,:,None,0]
        edge=torch.cat((relative,d[...,None],sum_rad[...,None]),dim=-1)
        pair=self.contact(torch.cat((state[:,None].expand(-1,5,-1,-1),state[:,:,None].expand(-1,-1,5,-1),edge),dim=-1))
        gates=torch.sigmoid((sum_rad+.18-d)*14)*(~torch.eye(5,device=device,dtype=torch.bool))[None]
        move=self.scale*torch.tanh(self.delta(torch.cat((state,(pair*gates[...,None]).sum(2)),dim=-1)))
        active=(torch.arange(5,device=device)<4)[None,:,None]
        return current+move*active

    def rollout(self,history,prior,geometry,actions):
        device=self.scale.device
        hist=torch.as_tensor(history,dtype=torch.float32,device=device)
        old=torch.as_tensor(prior,dtype=torch.float32,device=device)
        for command in actions:
            a=torch.as_tensor(command,dtype=torch.float32,device=device)
            predicted=self.predict(hist,old,geometry,a)
            hist=torch.cat((hist[:,1:],predicted[:,None]),dim=1)
            old=torch.cat((old[:,1:],a[:,None]),dim=1)
        return hist,old


class Refiner(nn.Module):
    arch="F"
    def __init__(self,base_width=96,width=64):
        super().__init__()
        self.base=Policy("D",base_width).requires_grad_(False)
        self.world=World()
        self.tail=Policy("D",width)
        self.tail.semantic[0]=nn.Linear(2*FEATURES,width)
        self.tail.dependency[0]=nn.Linear(width+18,width)
        self.adjust=dense(6,32,2)
        nn.init.zeros_(self.tail.out[-1].weight)
        nn.init.zeros_(self.tail.out[-1].bias)
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)
        self.profile={}
        self.latest_initial=None
        self.latest_forecast=None

    def forward(self,batch,mode="normal",profile=False):
        self.base.eval()
        start=time.perf_counter()
        with torch.no_grad(): first,now=self.base(batch,profile=True)
        command=enforce(first.detach().cpu().numpy(),now[5],now[6])
        if mode=="initial":
            self.profile=self.base.profile.copy()
            return first,now
        history,actions=self.world.rollout(batch.history,batch.actions,batch.geometry,[command]*HORIZON)
        future_history=history.detach().float().cpu().numpy()
        future_actions=actions.detach().float().cpu().numpy()
        def body(history,actions):
            return replace(batch,history=history,actions=actions,time=np.asarray(batch.time)+HORIZON,
                           temporal=now[7],witness=None)
        fore=body(future_history,future_actions)
        opened=time.perf_counter()
        if mode in ("normal","shuffled_forecast"):
            semantic=self.base.features(fore)
        elif mode in ("current","physical_only"):
            semantic=now
            if mode=="current": fore=replace(batch,actions=batch.actions.copy())
        else: raise ValueError(f"Unexpected refinement intervention {mode}")
        compile_time=time.perf_counter()-opened+self.base.profile["execution_seconds"]
        if mode=="shuffled_forecast":
            target=np.roll(np.arange(len(batch.history)),max(1,len(batch.history)//2))
            semantic=tuple(v[target] if i in (0,1,2,4) else v for i,v in enumerate(semantic))
        merged=(np.concatenate((now[0],semantic[0]),-1),np.concatenate((now[1],semantic[1]),-1),
                now[2],now[3],now[4],now[5],now[6],now[7],None,None)
        fore.actions[:,-1]=command
        correction=self.tail.neural(fore,merged)
        dev=correction.device
        delta=torch.as_tensor(fore.history[:,-1,0,:2]-batch.history[:,-1,0,:2],device=dev)
        more=self.adjust(torch.cat((first,correction,delta),dim=1))
        action=torch.clamp(first+.4*correction+.14*more,-1,1)
        self.latest_initial=first.detach().float().cpu().numpy() if profile else None
        self.latest_forecast=fore.history[:,-1] if profile else None
        if profile:
            if action.is_cuda:torch.cuda.synchronize()
            self.profile={"execution_seconds":compile_time,"forward_seconds":max(0,time.perf_counter()-start-compile_time)}
        return action,now


class LearnedMPC:
    """Explicit reference with a fixed candidate budget and a learned simulator."""
    def __init__(self,refinement):
        self.model=refinement.eval()
        self.planned=0
    @torch.inference_mode()
    def __call__(self,h,a,g,r,s,t,monitor,witness,mode):
        if not isinstance(s,str):s=s.program.source
        batch=Batch(h,a,g,r,s,t,monitor,witness)
        first,records=self.model.base(batch)
        spec=compile(s)
        real=execute(spec,h[:,-1],g,r,t,monitor,witness)
        guide=contact_policy(h[:,-1],g,real)
        u=first.float().cpu().numpy()
        candidates=np.stack((u,u*.55,guide,guide*.5,guide+np.array([0,.30],np.float32),
                             guide-np.array([0,.30],np.float32),np.zeros_like(u)),axis=1)
        n,k=candidates.shape[:2]
        use=enforce(candidates,records[5][:,None],records[6][:,None]).reshape(n*k,2)
        predicted,_=self.model.world.rollout(np.repeat(h,k,axis=0),np.repeat(a,k,axis=0),
                                             np.repeat(g,k,axis=0),[use]*HORIZON)
        # All candidate trajectories above come from World. The caller's true
        # simulator executes the selected action outside this method.
        evaluate=execute(spec,predicted[:,-1].float().cpu().numpy(),np.repeat(g,k,axis=0),
                         np.repeat(r,k,axis=0),t+HORIZON,real.temporal.repeat(k),derivatives=False)
        cost=evaluate.terminal_cost+evaluate.safety.astype(float)*2.
        norm=np.linalg.norm(use,axis=1)
        score=(cost+.012*norm).reshape(n,k)
        score[:,0]-=.012
        pick=use.reshape(n,k,2)[np.arange(n),score.argmin(1)]
        self.planned+=n*k*HORIZON
        return pick,real.temporal
