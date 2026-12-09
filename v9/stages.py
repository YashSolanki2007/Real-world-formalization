"""Frozen V8 executor swaps on identical episodes."""
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v52.physics import Simulator
from v6.cases import evaluation
from v6.rollout import play
from v8.classical import motor
from v8.evaluate import SEEDS, stage_metrics
from v8.interpreter import OP, OP_ID
from v8.model import Frozen, RESULT as V8, load


RESULT=Path("results/geometric_blueprint_recovery_v9")
SWAPS={"neural":(),"approach":("APPROACH",),"contact":("CONTACT",),"approach_contact":("APPROACH","CONTACT")}
SUITES={"familiar","structural","structural_edit","axis_swap","robustness","dependency_edit","numerical_edit"}


class Swap(Frozen):
    def __init__(self,model,names):
        super().__init__(model)
        self.classical=np.array([OP_ID[n] for n in names])

    def __call__(self,h,a,g,r,src,tick,monitor,witness,mode):
        result,temporal=super().__call__(h,a,g,r,src,tick,monitor,witness,mode)
        instruction=self.trace[-1]
        selected=np.isin(instruction[:,OP],self.classical)
        if selected.any():
            # The matched V8 executor only consumes the fixed-axis mask from the goal.
            fixed=np.array([q is not None for q in self.machine.program.goal.program.fixed])
            from types import SimpleNamespace
            result[selected]=motor(h[selected,-1],g[selected],SimpleNamespace(fixed_mask=fixed),instruction[selected])
        return result,temporal


def run(out=RESULT):
    torch.set_num_threads(2)
    sim=Simulator()
    art=Artifacts(out)
    cases=[c for c in evaluation("test",24) if c.suite in SUITES]
    for seed in SEEDS:
        model,_,_,sha=load(V8/"checkpoints"/f"M-s{seed}-w132.pt")
        for name,operations in SWAPS.items():
            policy=Swap(model,operations)
            rows=[]
            for c in cases:
                result,_,data=play(sim,c,name,policy)
                _,stats=stage_metrics(policy,data)
                rows.extend({**r,**m,"seed":seed,"mode":name} for r,m in zip(result,stats))
            assert frozen_hash(model)==sha
            art.json(f"stage_swaps/{name}-{seed}.json",{"rows":rows,"frozen_hash":sha,"swapped":operations})
            score={suite:np.mean([r["success"] for r in rows if r["suite"]==suite]) for suite in ("familiar","structural","structural_edit")}
            print(seed,name,score,flush=True)


if __name__=="__main__": run()
