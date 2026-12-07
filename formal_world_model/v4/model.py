"""Identical physical-history inputs and purely supervised neural action policies."""
import numpy as np
import torch
from torch import nn

from .data import CONDITION,PARAMS,SHAPE

WIDTHS=(16,32,64,128,256)
DIMS={"A":1,"B":PARAMS,"C":CONDITION,"D":CONDITION,"F":CONDITION,"L1":3,"L2":PARAMS+2,"L3":16}


def format_input(architecture,x,params,c):
    if architecture=="A": selected=params[...,0:1]
    elif architecture=="B": selected=params
    elif architecture in ("C","D","F"): selected=c
    elif architecture=="L1": selected=c[...,:3]
    elif architecture=="L2":
        selected=join((params,c[...,1:3]),x)
    elif architecture=="L3": selected=join((c[...,:3],c[...,4:17]),x)
    else: raise ValueError(architecture)
    return join((x,selected),x)


def join(items,like):
    return torch.cat(items,dim=-1) if isinstance(like,torch.Tensor) else np.concatenate(items,axis=-1)


class Policy(nn.Module):
    def __init__(self,architecture,width,mechanism="concat"):
        super().__init__()
        self.architecture,self.width,self.mechanism=architecture,width,mechanism
        n=SHAPE+DIMS[architecture]
        self.register_buffer("center",torch.zeros(n))
        self.register_buffer("scale",torch.ones(n))
        if mechanism=="concat":
            self.first=nn.Linear(n,width)
        elif mechanism=="film":
            self.first=nn.Linear(SHAPE,width)
            self.project=nn.Sequential(nn.Linear(DIMS[architecture],max(8,width//2)),nn.Tanh(),
                                       nn.Linear(max(8,width//2),2*width))
        elif mechanism=="structured":
            self.first=nn.Linear(SHAPE,width)
            self.project=nn.Sequential(nn.Linear(DIMS[architecture],max(8,width//2)),nn.Tanh(),
                                       nn.Linear(max(8,width//2),width))
        else: raise ValueError(mechanism)
        self.second=nn.Linear(width,width)
        self.last=nn.Linear(width,6)
        if architecture=="D":
            nn.init.normal_(self.last.weight,std=.015)
            nn.init.zeros_(self.last.bias)

    def forward(self,x):
        x=((x-self.center)/self.scale).clamp(-10,10)
        if self.mechanism=="concat":
            z=self.first(x)
        else:
            state,condition=x[...,:SHAPE],x[...,SHAPE:]
            z=self.first(state)
            modulation=self.project(condition)
            if self.mechanism=="film":
                gain,bias=modulation.chunk(2,dim=-1)
                z=z*(1+.5*gain.tanh())+bias
            else:
                z=z+modulation
        return self.last(torch.tanh(self.second(torch.tanh(z)))).tanh()

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward_flops(self):
        return sum(2*m.in_features*m.out_features for m in self.modules() if isinstance(m,nn.Linear))


class Frozen:
    """An immutable CPU snapshot with NumPy inference for closed-loop recording."""
    def __init__(self,model):
        self.architecture=model.architecture
        self.mechanism=model.mechanism
        x={k:v.detach().float().cpu().numpy().copy() for k,v in model.state_dict().items()}
        for item in x.values(): item.flags.writeable=False
        self.x=x
        self.parameters=model.parameter_count()
        self.flops=model.forward_flops()

    def __call__(self,x):
        cfg=self.x
        x=np.clip((x-cfg["center"])/cfg["scale"],-10,10)
        def linear(vector,key):
            return cfg[key+".weight"] @ vector + cfg[key+".bias"]
        if self.mechanism=="concat":
            z=linear(x,"first")
        else:
            z=linear(x[:SHAPE],"first")
            cond=linear(np.tanh(linear(x[SHAPE:],"project.0")),"project.2")
            if self.mechanism=="film":
                gain,bias=np.split(cond,2)
                z=z*(1+.5*np.tanh(gain))+bias
            else:
                z=z+cond
        return np.tanh(linear(np.tanh(linear(np.tanh(z),"second")),"last"))


def actual_action(architecture,raw,base=None):
    if architecture=="D":
        if base is None: raise ValueError("Residual controller needs its declared nominal actuator command")
        return np.clip(base+raw,-1,1)
    return np.clip(raw,-1,1)
