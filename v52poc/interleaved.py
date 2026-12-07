"""One learned transition, a second symbolic evaluation, and one residual action."""
import time

import numpy as np
import torch
from torch import nn

from v5.physics import DT,MAX_FORCE
from .model import ActivePolicy,Observation
from .runtime import force_assign


class Interleaved(nn.Module):
    arch="F"

    def __init__(self,base_arch="E",base_width=96,width=64):
        super().__init__()
        self.base=ActivePolicy(base_arch,base_width)
        self.base.requires_grad_(False)
        self.refiner=ActivePolicy(base_arch,width)
        self.refiner.history[0]=nn.Linear(54,width)
        self.refiner.input=nn.Linear(self.refiner.input.in_features+14,width)
        nn.init.zeros_(self.refiner.predict[-1].weight)
        nn.init.zeros_(self.refiner.predict[-1].bias)
        self.transition=nn.Sequential(nn.Linear(50,112),nn.SiLU(),nn.Linear(112,112),nn.SiLU(),nn.Linear(112,4))
        self.register_buffer("scale",torch.tensor([.08,.08,.25,.25]))
        self.last_initial=None
        self.last_forecast=None
        self.perf={}

    @property
    def executor(self): return self.base.executor

    def delta(self,history,normalized_action):
        dev=self.scale.device
        hist=torch.as_tensor(history,device=dev)
        action=torch.as_tensor(normalized_action,device=dev)
        return self.transition(torch.cat((hist,action),dim=-1))

    def predict_state(self,ob,applied):
        state=torch.as_tensor(ob.state,device=self.scale.device)
        return state+self.scale*self.delta(ob.history,applied/MAX_FORCE)

    def forward(self,obs,intervention="normal",collect=False):
        if intervention not in ("normal","initial","current_only"):
            raise ValueError("Invalid interleaved intervention")
        dev=self.scale.device
        started=time.perf_counter()
        self.base.eval()
        with torch.no_grad():
            a0,current=self.base(obs,collect=True)
            initial=force_assign(a0.float().cpu().numpy()*MAX_FORCE,current,obs.program[2])
        norm=torch.as_tensor(initial/MAX_FORCE,device=dev)
        change=self.delta(obs.history,norm)
        pos=torch.as_tensor(obs.state,device=dev)+self.scale*change
        prior=time.perf_counter()
        new_state=pos.detach().float().cpu().numpy()
        blueprint=self.executor(*obs.program[:2],new_state,obs.time+DT)
        execution_ms=self.base.perf["exec_ms"]+(time.perf_counter()-prior)*1e3
        if intervention=="current_only":
            blueprint=current
        if self.base.arch=="D":
            current=current.copy(); current[:,:,4:8]=0
            blueprint=blueprint.copy(); blueprint[:,:,4:8]=0
        expanded=Observation(obs.history,new_state,obs.time+DT,obs.program)
        extra=torch.cat((norm,change),dim=1)
        residual=self.refiner.neural(expanded,blueprint,additional_values=current,additional_history=extra)
        prediction=a0 if intervention=="initial" else torch.clamp(a0+.35*residual,-1,1)
        if collect:
            if dev.type=="cuda": torch.cuda.synchronize()
            self.last_initial=a0.detach().float().cpu().numpy()
            self.last_forecast=new_state
            self.perf={"exec_ms":execution_ms,"neural_ms":max(0.,(time.perf_counter()-started)*1e3-execution_ms)}
            return prediction,current
        return prediction
