"""Observation-only execution of bounded procedural bytecode."""
from dataclasses import dataclass

import numpy as np

from v6.interface import execute
from v7.formal import dot, geometry_fields, length, normalize
from .language import OPERATIONS


# [op, entity, dir_x, dir_y, dx, dy, margin, gap, alignment, elapsed, timeout, failed, pc]
OP,OBJECT,DX,DY,TX,TY,ERROR,GAP,ALIGN,AGE,TIMEOUT,FAILED,PC=range(13)
WIDTH=13
OP_ID={name:i for i,name in enumerate(OPERATIONS)}


@dataclass
class Context:
    direction: np.ndarray
    correction: np.ndarray
    rank: np.ndarray
    active: np.ndarray
    error: np.ndarray
    gap: np.ndarray
    alignment: np.ndarray
    shoulder: np.ndarray
    touch: np.ndarray


def local_context(state,geometry,meaning):
    """Damped per-body linearized corrections and generic feasible object ranking."""
    r=meaning.records
    eligible=np.isin(r[...,8],(0.,.5)) & r[...,5].astype(bool) & ~r[...,9].astype(bool)
    violation=np.where(eligible,r[...,3],0)
    weights=violation+.004*(violation>0)
    jac=meaning.jacobians[:,:,1:4,:2]
    descent=-(jac*weights[...,None,None]).sum(axis=1)
    denom=.12+(np.square(jac)*((violation>0)[...,None,None])).sum(axis=(1,3))
    delta=descent/denom[...,None]
    strength=length(descent)
    if meaning.fixed_mask.any():
        free=~meaning.fixed_mask
        if free.sum()==1:
            k=int(np.flatnonzero(free)[0]); b=1-k
            align=np.abs(state[:,0:1,b]-state[:,1:4,b]) < .8*(geometry[:,1:4,0]+geometry[:,0:1,0])
            forward=np.sign(descent[...,k])*(state[:,1:4,k]-state[:,0:1,k])>-.01
            strength*=align&forward
            delta*=free
        elif not free.any():
            strength[:]=0
            delta[:]=0
    direction,valid=normalize(delta)
    scale=np.minimum(.24,length(delta))
    correction=direction*scale[...,None]
    gap,norm,has_normal,relative,_,_,_=geometry_fields(state,geometry)
    pusher_side,has_side=normalize(relative)
    dist=length(relative)
    alignment=np.where(has_side,-dot(pusher_side,direction),0)
    lateral=np.abs(relative[...,0]*direction[...,1]-relative[...,1]*direction[...,0])
    shoulder=(alignment>.91)&(lateral<.045)&(gap<.095)
    touch=shoulder&(gap<=.028)&has_normal&(dot(norm,direction)>.55)
    rank=np.where(valid & (strength>1e-7),strength/(.23+dist),-1)
    return Context(direction,correction,rank,(violation>0).any(axis=1),violation.max(axis=1),gap,alignment,shoulder,touch)


class Machine:
    def __init__(self,program,n,strict_contact=False):
        self.program=program
        self.n=n
        self.strict_contact=strict_contact
        self.pc=np.zeros(n,np.int16)
        self.bindings=np.full((n,program.bindings),-1,np.int8)
        self.last=np.full(n,-1,np.int8)
        self.loops=np.zeros((n,program.loops),np.int16)
        self.entry=np.full(n,-1,np.int16)
        self.origin=np.zeros((n,2),np.float32)
        self.segment=np.zeros((n,2),np.float32)
        self.initial_gap=np.zeros(n,np.float32)
        self.failure=np.zeros(n,bool)
        self.completions=np.zeros((n,len(OPERATIONS)),np.int16)
        self.timeouts=np.zeros_like(self.completions)
        self.unproductive=np.zeros_like(self.completions)
        self.executed=np.zeros_like(self.completions)
        self.started=np.zeros_like(self.completions)

    def predicate(self,condition,index,x):
        if condition=="ACTIVE": return x.active[index]
        if condition=="SATISFIED": return ~x.active[index]
        if condition=="HAS_TARGET": return x.rank[index].max(1)>=0
        if condition=="FAILED": return self.failure[index]
        if condition in ("ALIGNED","TOUCHING"):
            body=self.last[index]
            flags=x.shoulder if condition=="ALIGNED" else x.touch
            return (body>=0)&flags[index,body]
        return np.ones(len(index),bool)

    def move(self,index,pc):
        self.pc[index]=pc
        self.entry[index]=-1

    def context(self,state,geometry,meaning):
        return local_context(state,geometry,meaning)

    def select(self,index,context,state,geometry,regions,tick,meaning):
        ranked=context.rank[index]
        return np.where(ranked.max(1)>=0,ranked.argmax(1),-1)

    def emit(self,records,index,op,body,x,tick,timeout=0):
        records[index,OP]=op
        records[index,OBJECT]=body+1
        records[index,ERROR]=x.error[index]
        records[index,AGE]=tick[index]-np.maximum(self.entry[index],tick[index]-40)
        records[index,TIMEOUT]=timeout
        records[index,FAILED]=self.failure[index]
        records[index,PC]=self.pc[index]
        valid=body>=0
        i,b=index[valid],body[valid]
        records[i,DX:DY+1]=x.direction[i,b]
        records[i,TX:TY+1]=x.correction[i,b]
        records[i,GAP]=x.gap[i,b]
        records[i,ALIGN]=x.alignment[i,b]

    def step(self,state,geometry,regions,tick,monitor=None,witness=None,meaning=None):
        if meaning is None: meaning=execute(self.program.goal,state,geometry,regions,tick,monitor,witness)
        x=self.context(state,geometry,meaning)
        tick=np.broadcast_to(tick,(self.n,))
        records=np.zeros((self.n,WIDTH),np.float32)
        pending=np.ones(self.n,bool)
        code=self.program.instructions
        for _ in range(48):
            if not pending.any(): break
            for pc in np.unique(self.pc[pending]):
                index=np.flatnonzero(pending&(self.pc==pc))
                if not len(index): continue
                op,*args=code[pc]
                if op=="JUMP": self.move(index,args[0]); continue
                if op=="IF":
                    self.move(index,np.where(self.predicate(args[0],index,x),pc+1,args[1]))
                    continue
                if op=="WHILE":
                    predicate,target,loop,limit=args
                    go=self.predicate(predicate,index,x)&(self.loops[index,loop]<limit)
                    self.loops[index,loop]+=go
                    # A completed inner loop may be entered again by a bounded outer loop.
                    self.loops[index[~go],loop]=0
                    self.move(index,np.where(go,pc+1,target))
                    continue
                if op=="SELECT":
                    body=self.select(index,x,state,geometry,regions,tick,meaning)
                    self.bindings[index,args[0]]=body
                    self.last[index]=body
                    self.move(index,pc+1)
                    continue
                fresh=index[self.entry[index]<0]
                self.entry[fresh]=tick[fresh]
                kind=OP_ID[op]
                self.started[fresh,kind]+=1
                if op=="STOP":
                    self.emit(records,index,kind,np.full(len(index),-1),x,tick)
                    pending[index]=False
                    continue
                arg,timeout=args
                age=tick[index]-self.entry[index]
                if op=="WAIT":
                    body=np.full(len(index),-1)
                    done=self.predicate(arg,index,x)
                    broken=np.zeros_like(done)
                else:
                    body=self.bindings[index,arg] if arg>=0 else np.full(len(index),-1-arg)
                    self.last[index]=body
                    new=age==0
                    i,b=index[new],body[new]
                    self.origin[i]=state[i,b+1,:2]
                    self.segment[i]=x.correction[i,b]
                    self.initial_gap[i]=x.gap[i,b]
                    shoulder=x.shoulder[index,body]
                    touching=x.touch[index,body]
                    no_target=(body<0)|(length(x.correction[index,body])<1e-7)
                    if op=="APPROACH":
                        done=shoulder
                        broken=(age>=15)&(x.gap[index,body] > self.initial_gap[index]+.12)
                    elif op=="CONTACT":
                        done=touching
                        broken=(age>=4)&~shoulder
                    elif op=="PUSH":
                        displacement=state[index,body+1,:2]-self.origin[index]
                        basis,size=self.segment[index],length(self.segment[index])
                        travel=dot(displacement,normalize(basis)[0])
                        done=(travel>=np.clip(.72*size,.020,.115))|~x.active[index]
                        broken=(age>=4)&~shoulder
                        broken|=(age>=12)&(travel<.006)
                        if self.strict_contact:
                            broken|=(new&~touching)|((age>=2)&(~shoulder|(x.gap[index,body]>.045)))
                    else:
                        done=(age>=2)&(shoulder|(x.gap[index,body]-self.initial_gap[index]>.040))
                        broken=np.zeros_like(done)
                    done|=~x.active[index]
                    broken|=no_target
                timeout_hit=(age>=timeout)&~done&~broken
                complete=done|broken|timeout_hit
                i=index[complete]
                self.completions[index[done],kind]+=1
                self.timeouts[index[timeout_hit],kind]+=1
                self.unproductive[index[broken&~done],kind]+=1
                self.failure[i]=~done[complete]
                self.move(i,pc+1)
                show=~complete
                self.emit(records,index[show],kind,body[show],x,tick,timeout)
                self.executed[index[show],kind]+=1
                pending[index[show]]=False
        if pending.any():
            index=np.flatnonzero(pending)
            self.failure[index]=True
            self.move(index,len(code)-1)
            self.emit(records,index,OP_ID["STOP"],np.full(len(index),-1),x,tick)
        return records,meaning
