"""Geometric motor references and guarded procedural execution."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from v52.physics import ARENA
from v6.expert import rotate
from v6.interface import enforce
from v6.model import Batch
from v7.formal import dot, length, normalize
from v8.interpreter import DX,DY,ERROR,GAP,OBJECT,OP,TX,TY,Machine,OP_ID
from v8.language import compile_program


RESULT=Path("results/geometric_blueprint_recovery_v9")
PROCEDURE="""WHILE TRUE LIMIT 24
IF ACTIVE
LET corrections = LOCAL_CORRECTIONS()
LET target = SELECT(corrections)
IF HAS_TARGET
APPROACH(target, DIRECTION) TIMEOUT 24
IF FAILED
REPOSITION(target, DIRECTION) TIMEOUT 9
ELSE
CONTACT(target, DIRECTION) TIMEOUT 14
IF FAILED
REPOSITION(target, DIRECTION) TIMEOUT 9
ELSE
PUSH(target, DISPLACEMENT) TIMEOUT 22
IF FAILED
REPOSITION(target, DIRECTION) TIMEOUT 9
END
END
END
ELSE
WAIT(HAS_TARGET) TIMEOUT 5
END
ELSE
WAIT(ACTIVE) TIMEOUT 32
END
END
STOP"""


@dataclass
class Contract:
    waypoint: np.ndarray
    normal: np.ndarray
    remaining: np.ndarray
    obstacle_gap: np.ndarray
    valid: np.ndarray
    base: np.ndarray
    teacher: np.ndarray


def geometry(state,shape,record,fixed):
    """Produce pusher reference poses and a nominal feedback command."""
    kind,body=record[:,OP].astype(int),record[:,OBJECT].astype(int)
    row=np.arange(len(body))
    pusher,object_pose=state[:,0,:2],state[row,body]
    center=object_pose[:,:2]
    heading=record[:,DX:DY+1]
    relative=pusher-center
    side,valid_side=normalize(relative)
    radius,span=shape[row,body].T
    rim=shape[:,0,0]
    orientation=np.stack((np.cos(object_pose[:,4]),np.sin(object_pose[:,4])),axis=-1)
    support=radius+span*np.abs(dot(orientation,heading))
    behind=dot(side,-heading)
    angle=np.arctan2(side[:,0]*(-heading[:,1])-side[:,1]*(-heading[:,0]),behind)
    coast=radius+span+rim+.038
    arc=center+coast[:,None]*rotate(side,np.clip(angle,-.58,.58)[:,None])
    line=center-(support+rim-.003)[:,None]*heading
    lateral=np.abs(relative[:,0]*heading[:,1]-relative[:,1]*heading[:,0])
    directly=((behind>.91)&(lateral<.045))|((length(relative)>coast+.075)&(behind>.15))
    directly&=kind!=OP_ID["REPOSITION"]
    waypoint=np.where(directly[:,None],line,arc)
    required_rim=shape[:,4,0]+rim
    obstacle=state[:,4,:2]
    gap=length(pusher-obstacle)-required_rim
    limit=ARENA-rim[:,None]-.002
    waypoint=np.clip(waypoint,-limit,limit)
    reach=length(waypoint-obstacle)-required_rim
    alternative=center+coast[:,None]*rotate(side,-np.sign(angle+1e-8)[:,None]*.58)
    alternative=np.clip(alternative,-limit,limit)
    replace=(reach<.005)&(length(alternative-obstacle)-required_rim>.010)
    waypoint=np.where(replace[:,None],alternative,waypoint)
    valid=(body>0)&valid_side&(length(heading)>.5)
    move=waypoint-pusher
    steering=normalize(move)[0]*np.minimum(.95,8.5*length(move))[:,None]
    push=kind==OP_ID["PUSH"]
    speed=.14+np.minimum(.80,7.6*record[:,ERROR])
    tangent=np.stack((-heading[:,1],heading[:,0]),axis=-1)
    along=dot(object_pose[:,2:4],heading)
    travel=length(record[:,TX:TY+1])
    desired=np.clip(travel*1.9,.04,.31)
    lateral_error=dot(relative,tangent)
    correction=1.05*np.clip(desired-along,-.20,.20)
    stable_push=heading*np.clip(speed+correction,.10,.96)[:,None]-tangent*np.clip(lateral_error*3.5,-.14,.14)[:,None]
    teacher=np.where(push[:,None],stable_push,steering)
    nominal=np.where(push[:,None],heading*np.minimum(.62,speed)[:,None],steering)
    free=np.flatnonzero(~fixed)
    if len(free)==1:
        k=free[0]
        axis=np.sign(heading[:,k])*np.minimum(.51,.08+4.2*record[:,ERROR])
        teacher[:,k]=nominal[:,k]=axis
    outward=(np.abs(pusher)>.955*ARENA)&(pusher*teacher>0)
    teacher=np.where(valid[:,None]&~outward,teacher,0).astype(np.float32)
    nominal=np.where(valid[:,None]&~outward,nominal,0).astype(np.float32)
    return Contract(np.where(valid[:,None],waypoint,pusher).astype(np.float32),heading,record[:,TX:TY+1],gap,valid,nominal,teacher)


def safety_filter(action,state,shape,meaning,guard):
    """Conservative command filter for pusher-obstacle approach under a declared guard."""
    action=enforce(action,meaning.fixed,meaning.fixed_mask)
    if guard:
        relative=state[:,0,:2]-state[:,4,:2]
        normal,known=normalize(relative)
        gap=length(relative)-shape[:,0,0]-shape[:,4,0]
        closing=dot(action,normal)
        free=~meaning.fixed_mask
        direction=normal*free
        norm2=np.square(direction).sum(-1)
        reduction=np.where((gap<.085)&(closing<0)&known,-closing/np.maximum(norm2,1e-7),0.)
        action=action+reduction[:,None]*direction
        return enforce(action,meaning.fixed,meaning.fixed_mask)
    return action


def vector(history,previous,shape,record,target):
    """Object-frame control quantities with four observations of contact response."""
    kind,body=record[:,OP].astype(int),record[:,OBJECT].astype(int)
    row=np.arange(len(body))
    state=history[:,-1]
    obj=history[row,:,body]
    pusher=history[:,:,0]
    normal=target.normal
    tangent=np.stack((-normal[:,1],normal[:,0]),axis=-1)
    def project(x):
        b=normal[:,None] if x.ndim==3 else normal
        t=tangent[:,None] if x.ndim==3 else tangent
        return np.stack((dot(x,b),dot(x,t)),axis=-1).reshape(len(row),-1)
    heading=obj[:,-1,4]
    axis=np.stack((np.cos(heading),np.sin(heading)),axis=-1)
    onehot=np.eye(len(OP_ID),dtype=np.float32)[kind]
    return np.concatenate((onehot,project(obj[...,:2]-pusher[...,:2])*4,
          project(obj[...,2:4]),project(pusher[...,2:4]),project(previous),
          project(target.waypoint-state[:,0,:2])*4,project(target.remaining)*6,
          project(target.base),project(axis),shape[row,body]*8,
          np.stack((4*record[:,ERROR],6*record[:,GAP],4*target.obstacle_gap),-1)),axis=1).astype(np.float32)


class Controller:
    def __init__(self,executor=None,residual=None,program=None,teacher=False,collector=None):
        self.executor=executor
        self.residual=residual
        self.program=program
        self.teacher=teacher
        self.collector=collector
        self.start_phase(0)

    def start_phase(self,tick):
        self.machine=None
        self.phase=tick
        if tick==0:
            self.trace=[]
            self.transitions=[]

    def new_machine(self,program,n):
        return Machine(program,n,strict_contact=True)

    def filter_guard(self):
        return self.guarded

    @torch.inference_mode()
    def __call__(self,h,a,g,r,src,tick,monitor,witness,mode):
        if self.machine is None:
            program=self.program or compile_program(src if isinstance(src,str) else src.program.source,PROCEDURE)
            self.machine=self.new_machine(program,len(h))
            self.transitions.append(self.machine)
            nodes=program.goal.program.nodes
            self.guarded=False
            for rule in program.goal.program.rules:
                node=nodes[rule.node]
                if rule.kind=="always" and node.op=="NOT":
                    inner=nodes[node.args[0]]
                    self.guarded|=inner.op=="contact" and {nodes[i].identity for i in inner.args}=={0,4}
        state=h[:,-1]
        record,meaning=self.machine.step(state,g,r,tick,monitor,witness)
        self.trace.append(record)
        target=geometry(state,g,record,meaning.fixed_mask)
        action=(target.teacher if self.teacher else target.base).copy()
        pushing=record[:,OP]==OP_ID["PUSH"]
        if self.executor is not None:
            batch=Batch(h,a,g,r,self.machine.program.behavior,tick,monitor,witness,tick-self.phase,record,meaning)
            candidate=self.executor(batch)[0].cpu().numpy()
            action=np.where(pushing[:,None],candidate,action)
        features=vector(h,a,g,record,target) if self.residual is not None or self.collector is not None else None
        if self.residual is not None:
            correction=self.residual.predict(features,target.normal)
            action=action+correction*(target.valid&pushing)[:,None]
        if self.collector is not None:
            self.collector(features,target,record,tick)
        action=safety_filter(action,state,g,meaning,self.filter_guard())
        return action,meaning.temporal
