"""One V6-width action network conditioned on the active V8 instruction."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from v5.train import frozen_hash
from v6.model import Batch, Policy, dynamic
from v6.train import model_batch
from v7.formal import ENV_WIDTH, compile_library, physical_inputs
from .interpreter import AGE, ALIGN, DX, ERROR, OBJECT, OP, TIMEOUT, TY, WIDTH, Machine, OP_ID
from .language import DEFAULT, OPERATIONS, compile_program


RESULT=Path("results/executable_procedural_blueprints_v8")
NETWORK_WIDTH=132
MOTOR_FIELDS=len(OPERATIONS)+4+8+8
DEFAULT_SHA=sha256(DEFAULT.encode()).hexdigest()


def condition(batch,mode):
    records=batch.instruction
    op=records[:,OP].astype(int)
    op=np.where(op==OP_ID["STOP"],OP_ID["WAIT"],op)
    body=records[:,OBJECT].astype(int)
    if mode=="bad_object": body=np.where(body>0,body%3+1,0)
    if mode=="bad_operation": op=np.where((op>=1)&(op<=4),op%4+1,op)
    row=np.arange(len(op))
    state=batch.history[:,-1]
    obj=state[row,body]
    local=np.concatenate(((obj[:,:2]-state[:,0,:2])*3,obj[:,2:4],
                          np.sin(obj[:,4:5]),np.cos(obj[:,4:5]),batch.geometry[row,body]*8),axis=1)
    local*= (body>0)[:,None]
    signal=np.concatenate((np.eye(len(OPERATIONS),dtype=np.float32)[op],np.eye(4,dtype=np.float32)[body],
                           records[:,DX:TY+1]*np.array([1,1,6,6],np.float32),records[:,ERROR:ALIGN+1]*np.array([4,6,1],np.float32),
                           (records[:,AGE]/np.maximum(1,records[:,TIMEOUT]))[:,None],local),axis=1)
    if mode=="instruction_mask": signal[:]=0
    return signal


def bundle(snap):
    n,rows=snap.records.shape[:2]
    return (snap.records,snap.jacobians,np.broadcast_to(snap.dependencies,snap.jacobians.shape).copy(),
            np.broadcast_to(snap.mask,(n,rows)).copy(),snap.places.reshape(n,rows,12),snap.fixed,snap.fixed_mask,
            snap.temporal,None,None)


class Motor(Policy):
    def __init__(self,key="M",width=NETWORK_WIDTH):
        if key!="M": raise ValueError("V8 has one motor architecture")
        super().__init__("D",width,physical_fields=ENV_WIDTH,instruction_fields=MOTOR_FIELDS)
        self.library=compile_library()
        self.experiment_config={"design":"shared instruction-conditioned motor","procedure_sha256":DEFAULT_SHA,
                                "model_observations":"V7 environmental fields, original observations and one executable instruction"}

    def features(self,batch,mode="normal"):
        goal=dynamic(batch,"D") if batch.goal_snapshot is None else bundle(batch.goal_snapshot)
        env,_=physical_inputs(batch.history,batch.geometry,goal[0],goal[1],None,False,self.library)
        physical=np.zeros((*goal[1].shape[:3],ENV_WIDTH),dtype=np.float32)
        physical[:,:,1:4]=env
        return (*goal,physical,condition(batch,mode))

    def neural(self,batch,prepared,mode="normal"):
        return super().neural(batch,prepared[:-2],physical=prepared[-2],instruction=prepared[-1])


def annotate(replay,visitor=None):
    """Reconstruct phase state in chronological order from observation prefixes."""
    n,steps=replay.labels.shape[:2]
    instructions=np.empty((n,steps,WIDTH),np.float32)
    for group,definition in enumerate(replay.groups):
        rows=np.flatnonzero(replay.group==group)
        phases=definition["phases"]
        geo,regions=replay.geometry[rows],replay.regions[rows]
        for i,(start,source) in enumerate(phases):
            machine=Machine(compile_program(source),len(rows))
            stop=phases[i+1][0] if i+1<len(phases) else steps
            monitor=None
            for tick in range(start,stop):
                witness=(replay.contact[rows,tick-1,3]>0) if tick>start else None
                state=replay.states[rows,tick]
                records,meaning=machine.step(state,geo,regions,tick,monitor,witness)
                monitor=meaning.temporal
                instructions[rows,tick]=records
                if visitor is not None: visitor(rows,tick,geo,state,meaning,records)
    return instructions


def replay_batch(replay,index):
    if not hasattr(replay,"instruction_cache"): replay.instruction_cache=annotate(replay)
    batch,target=model_batch(replay,index)
    return replace(batch,instruction=replay.instruction_cache[index]),target


class Frozen:
    def __init__(self,model=None,program=None,executor=None,replan_limit=1):
        if (model is None)==(executor is None): raise ValueError("Select exactly one motor executor")
        self.model=model
        self.program=program
        self.executor=executor
        self.limit=replan_limit
        self.replans=0
        self.profile=False
        self.start_phase(0)

    def start_phase(self,tick):
        self.machine=None
        self.start=tick
        if tick==0:
            self.replans=0
            self.trace=[]
            self.transitions=[]
            self.timings=[]

    def request_replan(self,generate_validated):
        """Explicit bounded event hook. The primary benchmark never calls it."""
        if self.machine is None or not self.machine.failure.any() or self.replans>=self.limit:
            return False
        self.replans+=1
        candidate=generate_validated()
        if candidate is None: return False
        self.program=candidate
        self.machine=None
        return True

    @torch.inference_mode()
    def __call__(self,history,actions,geometry,regions,source,tick,monitor,witness,mode):
        mark=time.perf_counter_ns()
        if self.machine is None:
            program=self.program if self.program is not None else compile_program(source if isinstance(source,str) else source.program.source)
            self.machine=Machine(program,len(history))
            self.transitions.append(self.machine)
        instruction,goal=self.machine.step(history[:,-1],geometry,regions,tick,monitor,witness)
        middle=time.perf_counter_ns()
        if self.executor is not None:
            action=self.executor(history[:,-1],geometry,goal,instruction)
        else:
            batch=Batch(history,actions,geometry,regions,self.machine.program.behavior,tick,monitor,witness,
                        tick-self.start,instruction,goal)
            action=self.model(batch,mode,profile=self.profile)[0].float().cpu().numpy()
        end=time.perf_counter_ns()
        self.trace.append(instruction)
        neural=self.model.profile["forward_seconds"]*1000 if self.profile and self.model is not None else 0.
        self.timings.append(((middle-mark)*1e-6,(end-middle)*1e-6,(end-mark)*1e-6,neural))
        return action,goal.temporal


def load(path):
    f=torch.load(path,map_location="cpu",weights_only=True)
    cfg=f["config"]
    if cfg["procedure_sha256"]!=DEFAULT_SHA: raise ValueError("Frozen policy procedure digest does not match")
    model=Motor(cfg["architecture"],cfg["width"])
    model.load_state_dict(f["state_dict"],strict=True)
    if frozen_hash(model)!=f["weight_hash"]: raise ValueError(f"Invalid weight digest for {path}")
    return model.eval(),cfg,f["step"],f["weight_hash"]
