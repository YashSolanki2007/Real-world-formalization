"""No-parameter deterministic executor with forward-mode velocity sensitivities."""
import ctypes
import hashlib
import os
from pathlib import Path
import pkgutil
import subprocess

import numpy as np
import torch
from torch import nn

from .graph import MAX_NODES, OP


def build():
    path=Path(__file__).parent/"execute.cpp"
    body=path.read_bytes() if path.exists() else pkgutil.get_data("v52poc","execute.cpp")
    root=Path(os.environ.get("V52POC_BUILD","results/active_blueprint_execution_v5_2_poc/.runtime")).resolve()
    root.mkdir(parents=True,exist_ok=True)
    label="execute-"+hashlib.sha256(body).hexdigest()[:16]
    lib=root/(label+".so")
    if not lib.exists():
        cpp=root/(label+".cpp")
        cpp.write_bytes(body)
        staged=root/(f"{label}-{os.getpid()}.so")
        subprocess.run(["c++","-O3","-std=c++17","-shared","-fPIC",str(cpp),"-o",str(staged)],
                       env=dict(os.environ,TMPDIR=str(root)),check=True)
        staged.replace(lib)
    return lib


class Execution(nn.Module):
    def __init__(self):
        super().__init__()
        self.lib=ctypes.CDLL(str(build()))
        self.evaluator=self.lib.execute_batch
        fp=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        ii=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
        self.evaluator.argtypes=[ctypes.c_int,ctypes.c_int,ii,fp,fp,fp,fp]
        self.evaluator.restype=None

    def forward(self,code,literals,state,time):
        n,w=code.shape[:2]
        if not 0<w<=MAX_NODES: raise ValueError("Program width exceeds evaluator capacity")
        features=np.zeros((n,w,14),np.float32)
        self.evaluator(n,w,np.ascontiguousarray(code,dtype=np.int32),
                       np.ascontiguousarray(literals,dtype=np.float32),np.ascontiguousarray(state,dtype=np.float32),
                       np.ascontiguousarray(time,dtype=np.float32),features)
        return features


def force_assign(raw,features,fixed,limit=6.):
    action=np.clip(raw,-limit,limit)
    for j in range(2):
        rows=np.flatnonzero((fixed[:,j]>0)&(features[np.arange(len(raw)),fixed[:,j],2]>0))
        action[rows,j]=np.clip(features[rows,fixed[rows,j],0],-limit,limit)
    return action


# This optional differentiable route is useful for checking scalar sensitivities or
# experiments that would backpropagate through a learned observation prediction.
def differentiable(graph,state,time):
    result=[None]
    named={"POSITION":state[...,:2],"VELOCITY":state[...,2:4],"TIME":time}
    repeat=lambda value: torch.full_like(state[...,0],value)
    unary={"NEG":torch.neg,"POS":lambda x:x,"ABS":torch.abs,"SIGN":torch.sign,
           "SQUARE":torch.square,"SQRT":torch.sqrt,"SIN":torch.sin,"COS":torch.cos,"NOT":torch.logical_not}
    binary={"ADD":torch.add,"SUB":torch.sub,"MUL":torch.mul,"DIV":torch.div,"MIN":torch.minimum,
            "MAX":torch.maximum,"GT":torch.gt,"GE":torch.ge,"LT":torch.lt,"LE":torch.le,
            "EQ":torch.eq,"NE":torch.ne,"AND":torch.logical_and,"OR":torch.logical_or}
    for n in graph.nodes[1:]:
        a=[result[j] for j in n.parents]
        if n.op in named: value=named[n.op]
        elif n.op in ("UNKNOWN","FORCE","DELEGATE"): value=None
        elif n.op=="CONST": value=repeat(n.literal)
        elif n.op=="IF" and all(v is not None for v in a):
            predicate=a[0].bool()
            value=torch.where(predicate[...,None] if n.typ=="vector" else predicate,a[1],a[2])
        elif any(x is None for x in a): value=None
        elif n.op in ("X","Y"): value=a[0][...,n.axis-1]
        elif n.op in unary: value=unary[n.op](a[0])
        elif n.op in binary:
            if n.typ=="vector":
                a=[v if graph.nodes[j].typ=="vector" else v[...,None] for v,j in zip(a,n.parents)]
            value=binary[n.op](*a)
        elif n.op=="NORM": value=torch.linalg.vector_norm(a[0],dim=-1)
        elif n.op=="DOT": value=(a[0]*a[1]).sum(-1)
        elif n.op=="VEC": value=torch.stack(a,dim=-1)
        elif n.op=="CLAMP": value=torch.clamp(*a)
        else: value=a[0]
        result.append(value)
    return result
