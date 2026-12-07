"""Compact direct policies with the deterministic evaluator inside forward()."""
from dataclasses import dataclass
import time

import numpy as np
import torch
from torch import nn

from .graph import OP, OPS
from .runtime import Execution

ARCHITECTURES="ABCDE"
# Public parameter slots, requirements and other evaluated top-level definitions.
RELATIONAL_ROWS=12


@dataclass
class Observation:
    history: np.ndarray
    state: np.ndarray
    time: np.ndarray
    program: tuple


def intervention_values(values,code,mode,donor=None):
    if mode in ("normal","no_edges","no_identity","irrelevant"): return values
    copy=values.copy()
    if mode=="final_only":
        copy[code[:,:,7]==0]=0
    elif mode=="no_sensitivity":
        copy[:,:,4:8]=0
    elif mode in ("incorrect","shuffled"):
        selected=~np.isin(code[:,:,0],[OP[k] for k in ("PAD","PARAM","CONST","POSITION","VELOCITY","TIME","FIX","DELEGATE")])
        if mode=="shuffled":
            other=np.roll(values,len(values)//2+1,axis=0) if donor is None else donor
            copy[selected]=other[selected]
        else:
            active=selected & (copy[:,:,2]>0)
            copy[:,:,0][active]=-.70*copy[:,:,0][active]+.41
            track=active & np.isin(code[:,:,0],[OP["REQUIRE"],OP["PREFERENCE"]]) & (copy[:,:,13]>0)
            error=copy[:,:,8]-copy[:,:,0]
            copy[:,:,9][track]=error[track]
            copy[:,:,10][track]=np.maximum(0,np.abs(error)-copy[:,:,12])[track]
            copy[:,:,11][track]=(copy[:,:,10][track]<=1e-6)
    else: raise ValueError("Unknown intervention "+mode)
    return copy


def numerical(code,values,fixed):
    """Conventional ordered relation rows with exact targets, errors and sensitivities."""
    n=len(code)
    out=np.zeros((n,RELATIONAL_ROWS,21),np.float32)
    selected=np.isin(code[:,:,0],[OP[nm] for nm in
                     ("REQUIRE","PREFERENCE","DESCRIBE","PARAM","LET","FIX","DELEGATE","MINIMIZE")])
    ordinal=np.cumsum(selected,axis=1)-1
    i,k=np.nonzero(selected & (ordinal<RELATIONAL_ROWS))
    j=ordinal[i,k]
    info=code[i,k]
    out[i,j,:14]=values[i,k]
    out[i,j,14:]=np.stack((np.ones(len(i)),info[:,8]//9==2,info[:,8]//9==3,info[:,8]//9==1,
                         info[:,2]==1,info[:,2]==2,info[:,0]==OP["FIX"]),axis=1)
    return out.reshape(n,-1)


class ActivePolicy(nn.Module):
    def __init__(self,arch,width=96):
        super().__init__()
        self.arch=arch
        self.width=width
        self.executor=Execution()
        self.history=nn.Sequential(nn.Linear(48,width),nn.SiLU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.perf={}
        if arch=="A":
            self.numeric=nn.Sequential(nn.Linear(RELATIONAL_ROWS*21,width*2),nn.SiLU(),
                                      nn.Linear(width*2,width*2),nn.SiLU(),nn.Linear(width*2,width))
            self.predict=nn.Sequential(nn.Linear(width*2,width*2),nn.SiLU(),nn.Linear(width*2,width),
                                       nn.SiLU(),nn.Linear(width,2))
        else:
            self.kind=nn.Embedding(len(OPS),32,padding_idx=0)
            self.unit=nn.Embedding(9*6,12)
            self.identity=nn.Embedding(96,16)
            self.axis=nn.Embedding(3,8)
            self.input=nn.Linear(32+12+16+8+14+3,width)
            self.local=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,width))
            self.incoming=nn.Linear(width,width,bias=False)
            self.outgoing=nn.Linear(width,width,bias=False)
            self.cross=nn.MultiheadAttention(width,4,batch_first=True)
            self.predict=nn.Sequential(nn.Linear(width*2,width*2),nn.SiLU(),nn.Linear(width*2,width),
                                       nn.SiLU(),nn.Linear(width,2))

    def forward(self,obs,intervention="normal",collect=False):
        code,literals,fixed,_=obs.program
        dev=self.predict[0].weight.device
        if collect and dev.type=="cuda": torch.cuda.synchronize()
        started=time.perf_counter()
        if self.arch!="B" or collect:
            clean=self.executor(code,literals,obs.state,obs.time)
        else: clean=None
        if self.arch=="B":
            dynamic=np.zeros((*code.shape[:2],14),np.float32)
        else:
            dynamic=intervention_values(clean,code,intervention)
            if self.arch in "CD":
                dynamic=dynamic.copy()
                dynamic[:,:,4:8]=0
        after=time.perf_counter()
        out=self.neural(obs,dynamic,intervention)
        if collect:
            if dev.type=="cuda": torch.cuda.synchronize()
            self.perf={"exec_ms":(after-started)*1e3,"neural_ms":(time.perf_counter()-after)*1e3}
            return out,clean
        return out

    def neural(self,obs,dynamic,intervention="normal",additional_values=None,additional_history=None):
        code,literals,fixed,_=obs.program
        dev=self.predict[0].weight.device
        native=torch.as_tensor(obs.history,device=dev)
        if additional_history is not None: native=torch.cat((native,additional_history),dim=-1)
        h=self.history(native)
        if self.arch=="A":
            z=self.numeric(torch.asinh(torch.as_tensor(numerical(code,dynamic,fixed),device=dev)))
        else:
            c=torch.as_tensor(code,device=dev,dtype=torch.long)
            d=torch.as_tensor(dynamic,device=dev)
            if additional_values is not None:
                d=torch.cat((d,torch.as_tensor(additional_values,device=dev)),dim=-1)
            number=torch.as_tensor(literals,device=dev)
            known_structure=torch.cat((torch.nn.functional.one_hot(c[:,:,1],3)[:,:,:2],number.unsqueeze(-1)),dim=-1)
            indices=c[:,:,3] if intervention!="no_identity" else torch.zeros_like(c[:,:,3])
            axes=c[:,:,2] if intervention!="no_identity" else torch.zeros_like(c[:,:,2])
            z=self.input(torch.cat((self.kind(c[:,:,0]),self.unit(c[:,:,8]),self.identity(indices),
                                    self.axis(axes),torch.asinh(d),torch.asinh(known_structure)),dim=-1))
            valid=c[:,:,0]>0
            if self.arch=="C": valid=valid & (c[:,:,7]>0)
            z=z*valid.unsqueeze(-1)
            n,w,_=z.shape
            edges=c[:,:,4:7] if self.arch!="C" and intervention!="no_edges" else torch.zeros_like(c[:,:,4:7])
            ids=edges.reshape(n,-1).unsqueeze(-1).expand(n,w*3,self.width)
            use=(edges>0).reshape(n,w*3,1)
            parents=z.gather(1,ids).reshape(n,w,3,self.width).sum(2)
            children=torch.zeros_like(z).scatter_add(1,ids,z.repeat_interleave(3,dim=1)*use)
            z=z+self.local(z+self.incoming(parents)+self.outgoing(children))
            z,_=self.cross(h[:,None],z,z,key_padding_mask=~valid,need_weights=False)
            z=z[:,0]
        return torch.tanh(self.predict(torch.cat((h,z),dim=-1)))


def count(model):
    return sum(p.numel() for p in model.parameters())
