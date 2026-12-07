"""The archived V5 demonstrations with deterministic, semantics-neutral syntax coverage."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from v5.physics import bank,CASE_SEEDS,HISTORY,STEPS,DT,MAX_FORCE
from .graph import ProgramBank
from .model import Observation

V5=Path("results/semantic_blueprint_v5")
RESULT=Path("results/active_blueprint_execution_v5_2_poc")
SOURCES={"train":"ea87ca1d9a33fc084f97596c93eea5cb0e41fe3f9240f86e596613323ff532df",
         "validation":"e33809ffd3715d23b83864c908371b2967610cdcb59c8b59374061f4d08ba540"}
HISTORY_SCALE=np.array([6.,6.,3.,3.,MAX_FORCE,MAX_FORCE],np.float32)


def annotate(source,i):
    # These observations exercise familiar primitives without changing any target,
    # action, clause or simulator state in the archived demonstrations.
    e=("abs(position.x)", "sin(position.y)", "clamp(position.x, -10, 10)",
        "velocity.x * velocity.x", "max(0, position.y)", "velocity.x - velocity.y",
       "dot(velocity, vec(.5,.5))", "velocity.x if velocity.y >= 0 else velocity.y",
       "velocity.x/(1 + abs(velocity.y))", "square(position.x)")
    if i%3: return source
    extra="\nLET coverage_probe = "+e[(i//3)%len(e)]
    if i%30==0: extra+="\nPREFER TRACK(velocity.x, velocity.x, .13)"
    return source+extra


class Demonstrations:
    def __init__(self,split,source,max_rows=None):
        t=time.perf_counter()
        content=source.read() if hasattr(source,"read") else Path(source).read_bytes()
        fingerprint=hashlib.sha256(content).hexdigest()
        if fingerprint!=SOURCES[split]: raise ValueError(f"Archive hash changed for {split}")
        with np.load(BytesIO(content)) as z:
            self.x=z["states"][:max_rows].copy()
            self.u=z["executed"][:max_rows].copy()
            self.y=z["expert"][:max_rows].copy()
        samples,_=bank(split,len(self.x))
        np.testing.assert_allclose(self.x[:,0],np.asarray([x.initial for x in samples]),atol=1e-6,rtol=1e-6)
        self.tickets=samples
        self.programs=ProgramBank([annotate(s.source,i) for i,s in enumerate(samples)])
        self.n=len(samples)
        self.hash=fingerprint
        self.load_seconds=time.perf_counter()-t

    def take(self,indices,steps):
        hist=np.maximum(0,steps[:,None]+np.arange(-HISTORY+1,1))
        actions=self.u[indices[:,None],np.maximum(0,hist-1)]*(hist[...,None]>0)
        physical=np.concatenate((self.x[indices[:,None],hist],actions),axis=-1)/HISTORY_SCALE
        obs=Observation(physical.reshape(len(indices),-1),self.x[indices,steps],
                        steps.astype(np.float32)*DT,self.programs.batch(indices))
        return obs,self.y[indices,steps]/MAX_FORCE

    def draw(self,rng,count):
        ix=rng.integers(self.n,size=count)
        steps=rng.integers(STEPS,size=count)
        steps[:count//2]=rng.integers(34,size=count//2)
        return self.take(ix,steps)


def audit(train,validation,heldout):
    a={t.eid for t in train.tickets}
    v={t.eid for t in validation.tickets}
    assert not a&v
    shape={n for g in train.programs.graphs for n in g.shape_signatures}
    hold={family:[(t, g) for t,g in zip(tickets,ProgramBank([x.source for x in tickets]).graphs)]
          for family,tickets in heldout.items()}
    operators={n.op for g in train.programs.graphs for n in g.nodes}
    comparisons={}
    for family,tables in hold.items():
        comparisons[family]={"cases":len(tables),
            "all_trajectories_disjoint":all(t.eid not in a and t.eid not in v for t,_ in tables),
            "at_least_one_unseen_objective_tree":sum(any(sig not in shape for sig in g.shape_signatures) for _,g in tables),
            "new_primitives":sorted({n.op for _,g in tables for n in g.nodes}-operators)}
    return {"datasets":{"train":{"trajectories":train.n,"transitions":train.n*STEPS,"sha256":train.hash},
                        "validation":{"trajectories":validation.n,"transitions":validation.n*STEPS,"sha256":validation.hash}},
            "only_loaded_fields":["states","executed","expert"],"history_steps":HISTORY,
            "applied_history_includes_only_past_actions":True,"v5_seed_families":CASE_SEEDS,
            "train_validation_row_ids_disjoint":True,"training_objective_tree_signatures":len(shape),
            "training_operators":sorted(operators),"suites":comparisons,
            "annotation":"Every third source has one semantics-neutral public-observation probe; actions and targets are unchanged.",
            "read_compile_seconds":train.load_seconds+validation.load_seconds}
