"""A fixed-budget object-centric action network with an active compilation front end."""
from collections import defaultdict
from dataclasses import dataclass
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .interface import (Temporal,compile,execute,enforce,FEATURES,RULES,NODES,
                        OP_ID,OPS)

TYPE={"scalar":1,"vector":2,"bool":3,"entity":4,"region":5}


@dataclass
class Batch:
    history: np.ndarray
    actions: np.ndarray
    geometry: np.ndarray
    regions: np.ndarray
    sources: object
    time: object
    temporal: Temporal
    witness: np.ndarray
    phase_age: object = None
    instruction: object = None
    goal_snapshot: object = None


def dynamic(batch,arch,mode="normal"):
    n=len(batch.history)
    r=np.zeros((n,RULES,FEATURES),np.float32)
    gradient=np.zeros((n,RULES,5,6),np.float32)
    deps=np.zeros_like(gradient)
    masks=np.zeros((n,RULES),bool)
    regions=np.zeros((n,RULES,12),np.float32)
    fixed=np.zeros((n,2),np.float32)
    assigned=np.zeros((n,2),bool)
    new=Temporal.empty(n)
    traces=np.zeros((n,NODES,7),np.float32) if arch in "BE" else None
    tree=np.zeros((n,NODES,6),np.int64) if traces is not None else None
    groups=defaultdict(list)
    src=[batch.sources]*n if isinstance(batch.sources,str) else batch.sources
    for i,source in enumerate(src): groups[source].append(i)
    t=np.broadcast_to(batch.time,(n,))
    for s,rows in groups.items():
        ix=np.asarray(rows,np.int64)
        spec=compile(s)
        x=execute(spec,batch.history[ix,-1],batch.geometry[ix],batch.regions[ix],t[ix],
                  batch.temporal.select(ix),batch.witness[ix] if batch.witness is not None else None,
                  derivatives=arch in "ADEHY")
        r[ix],gradient[ix],deps[ix],masks[ix],regions[ix]=x.records,x.jacobians,x.dependencies,x.mask,x.places.reshape(len(ix),RULES,12)
        fixed[ix]=x.fixed; assigned[ix]=x.fixed_mask
        new.seen[ix],new.guard[ix],new.failures[ix]=x.temporal.seen,x.temporal.guard,x.temporal.failures
        if traces is not None:
            if len(spec.program.nodes)>=NODES: raise ValueError("AST exceeds diagnostic context")
            for j,node in enumerate(spec.program.nodes,1):
                code=[OP_ID[node.op],TYPE[node.typ],node.identity+1,*([k+1 for k in node.args]+[0,0,0])[:3]]
                tree[ix,j]=code
                traces[ix,j,0]=node.value if node.op=="CONST" else 0
                traces[ix,j,1]=int(bool(spec.roles[j-1]))
                if arch=="E":
                    val=x.values[j-1]
                    vf=val.x[:,None] if val.x.ndim==1 else val.x
                    traces[ix,j,2:2+vf.shape[1]]=np.where(val.known[:,None],vf,0)
                    traces[ix,j,4]=val.known
                    traces[ix,j,5]=val.valid
    if arch=="B":
        r[:,:,:7]=0
        gradient[:]=0; deps[:]=0
    if arch=="Z": r[:,:,2:4]=0
    if arch=="Y": deps[:]=0
    if mode=="missing":
        r[:]=0; gradient[:]=0; deps[:]=0; regions[:]=0
    if mode=="shuffled":
        shift=max(1,n//2); id_=np.roll(np.arange(n),shift)
        # Supply another episode's mathematical values, preserving the row,
        # priority, object/delegation interface and observed geometry.
        r[:,:,:7]=r[id_,:,:7]
    if mode=="incorrect":
        r[:,:,0]=np.where(masks,1.9*r[:,:,0]+.18,0)
        r[:,:,2]=np.where(masks,-1.6*r[:,:,2]-.07,0)
        r[:,:,3]=np.maximum(0,-r[:,:,2])
        r[:,:,4]=r[:,:,3]<=0
    if mode=="bad_gradient": gradient[:,:,:,:2]*=-1
    if mode=="no_gradient": gradient[:]=0
    if mode=="swapped_dependencies":
        order=[0,2,1,3,4]; gradient=gradient[:,:,order]; deps=deps[:,:,order]
    if mode=="no_priority": r[:,:,7:12]=0
    if mode=="no_dependency": deps[:]=0
    if mode=="final_only": r[:,:,2:4]=0
    return r,gradient,deps,masks,regions,fixed,assigned,new,tree,traces


def dense(dim,mid,out):
    return nn.Sequential(nn.Linear(dim,mid),nn.SiLU(),nn.Linear(mid,out))

class Policy(nn.Module):
    def __init__(self,arch="D",width=96,physical_fields=0,instruction_fields=0):
        super().__init__()
        self.arch=arch; self.width=width
        self.object_id=nn.Embedding(6,8)
        self.observation=dense(4*9+2+8,width,width)
        self.links=dense(width+7,width,width)
        self.object_output=nn.LayerNorm(width)
        self.region=dense(12,width,width)
        self.semantic=dense(FEATURES,width,width)
        self.slots=nn.Embedding(RULES,width)
        self.dependency=dense(width+12+physical_fields,width,width)
        self.clauses=nn.MultiheadAttention(width,4,batch_first=True)
        self.physical=nn.MultiheadAttention(width,4,batch_first=True)
        self.out=nn.Sequential(nn.Linear(4*width+instruction_fields,2*width),nn.SiLU(),nn.Linear(2*width,width),
                               nn.SiLU(),nn.Linear(width,2))
        if arch in "BE":
            self.opcode=nn.Embedding(len(OPS),16)
            self.n_type=nn.Embedding(7,8)
            self.n_id=nn.Embedding(10,8)
            self.graph=dense(39,width,width)
            self.graph_link=dense(width,width,width)
        else:
            self.summary=dense(width,width,width)
        if arch=="H": self.direct_depth=dense(width,width,width)
        self.profile={}

    def features(self,batch,mode="normal"):
        return dynamic(batch,self.arch,mode)

    def neural(self,batch,prepared,mode="normal",physical=None,instruction=None):
        dev=self.out[0].weight.device
        tensor=lambda a:torch.as_tensor(a,device=dev)
        r,j,dep,mask,regions,fixed,assigned,_,tree,trace=prepared
        x=tensor(batch.history)
        if mode=="no_history": x=x[:,-1:].expand_as(x)
        g=tensor(batch.geometry)
        command=tensor(batch.actions)
        if mode=="no_history": command=command[:,-1:].expand_as(command)
        now=x[:,-1,:,:2]
        rx=x[...,:2]-x[:,:,:1,:2]
        enc=torch.cat((x[...,:2],rx,x[...,2:4],torch.sin(x[...,4:5]),
                       torch.cos(x[...,4:5]),x[...,5:6]*.2),dim=-1)
        if mode=="no_identity": ids=torch.zeros(5,device=dev,dtype=torch.long)
        else: ids=torch.arange(1,6,device=dev)
        identity=self.object_id(ids)[None].expand(len(x),-1,-1)
        handles=self.observation(torch.cat((enc.transpose(1,2).flatten(2),g,identity),dim=-1))
        rel=now[:,None]-now[:,:,None]
        v=x[:,-1,:,2:4]
        velocity=v[:,None]-v[:,:,None]
        radius=g[:,:,0]
        total=radius[:,None]+radius[:,:,None]
        gap=torch.linalg.vector_norm(rel,dim=-1)-total
        edge=torch.cat((rel,velocity,gap[...,None],total[...,None],g[:,None,:,1:2].expand(-1,5,-1,-1)),dim=-1)
        if mode!="no_interactions":
            messages=self.links(torch.cat((handles[:,None].expand(-1,5,-1,-1),edge),dim=-1))
            own=(~torch.eye(5,dtype=torch.bool,device=dev))[None,:,:,None]
            handles=self.object_output(handles+(messages*own).sum(2)/4)
        else:
            handles=self.object_output(handles)
        measure=torch.asinh(tensor(r))
        anchors=self.region(tensor(regions))
        grads=torch.asinh(tensor(j))
        links=tensor(dep)
        n,nr=measure.shape[:2]
        relation=(handles[:,None].expand(-1,nr,-1,-1),grads,links)
        if physical is not None: relation+= (torch.asinh(tensor(physical)),)
        relation=torch.cat(relation,dim=-1)
        condition=self.dependency(relation)
        declared=torch.maximum(links.abs().sum(-1),grads.abs().sum(-1)).clamp(0,1)
        denom=declared.sum(-1,keepdim=True).clamp(min=1)
        bind=(condition*declared[...,None]).sum(2)/denom
        if self.arch=="A":
            order=torch.arange(RULES,device=dev)
        else: order=torch.zeros(RULES,device=dev,dtype=torch.long)
        z=self.semantic(measure)+anchors+bind+self.slots(order)
        focus=handles[:,0]+command[:,-1].sum(-1,keepdim=True)*.07
        p,_=self.physical(focus[:,None],handles,handles,need_weights=False)
        clauses,_=self.clauses(focus[:,None],z,z,key_padding_mask=~tensor(mask),need_weights=False)
        if tree is not None:
            row=tensor(tree)
            g_input=torch.cat((self.opcode(row[:,:,0]),self.n_type(row[:,:,1]),
                               self.n_id(row[:,:,2].clamp(max=9)),torch.asinh(tensor(trace))),dim=-1)
            seed=self.graph(g_input)
            ix=row[:,:,3:].flatten(1).unsqueeze(-1).expand(-1,-1,self.width)
            parents=seed.gather(1,ix).reshape(n,NODES,3,self.width).mean(2)
            active=row[:,:,0]!=0
            features=(seed+self.graph_link(parents))*active[...,None]
            intermediate=features.sum(1)/active.sum(1,keepdim=True).clamp(min=1)
        else:
            intermediate=self.summary((z*tensor(mask)[:,:,None]).sum(1)/tensor(mask).sum(1,keepdim=True).clamp(min=1))
        if self.arch=="H": intermediate=intermediate+self.direct_depth(intermediate)
        stream=(focus,p[:,0],clauses[:,0],intermediate)
        if instruction is not None: stream+=(tensor(instruction),)
        return torch.tanh(self.out(torch.cat(stream,dim=-1)))

    def forward(self,batch,mode="normal",profile=False):
        started=time.perf_counter()
        compiled=self.features(batch,mode)
        middle=time.perf_counter()
        action=self.neural(batch,compiled,mode)
        if profile:
            if action.is_cuda: torch.cuda.synchronize()
            self.profile={"execution_seconds":middle-started,"forward_seconds":time.perf_counter()-middle}
        return action,compiled


def count(model): return sum(p.numel() for p in model.parameters())

class Frozen:
    def __init__(self,model):
        self.model=model.eval()

    @torch.inference_mode()
    def __call__(self,h,a,g,r,s,t,monitor,witness,mode):
        if not isinstance(s,str): s=s.program.source
        if mode=="irrelevant": s+="\nDEFINE irrelevant: SQUARE(POSITION(object_C).x)"
        x=Batch(h,a,g,r,s,t,monitor,witness)
        action,out=self.model(x,mode)
        raw=action.float().cpu().numpy()
        return raw,out[7]
