"""Frozen V25 action search. It receives observations and calls no simulator."""

from dataclasses import dataclass
from functools import partial
import hashlib
from pathlib import Path
from time import perf_counter

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from v25.blueprints import QUANTITIES,EXACTS,SOURCES,build,evaluate,source,RECIPES
from v25.learning import Dynamics,Proposal,TEACHER_TEMP,parameters,scoring
from v25.physics import Program


@dataclass(frozen=True)
class Variant:
    method: str
    profile: str="base"
    regime: str="mixed"
    width: int=36
    update: int=0

    @property
    def name(self):
        return "_".join(map(str,(self.method,self.profile,self.regime,self.width,self.update)))


def digest(paths):
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def initialize(module):
    return module.init(jax.random.PRNGKey(0), jnp.zeros((2,45)),jnp.zeros((2,19)),
                       jnp.zeros((2,7,12)),jnp.zeros((2,7)),jnp.zeros((2,7,7,4)))


class Controller:
    def __init__(self,models,variant,seed,include=None,physics_file=None):
        self.variant=variant
        self.paths=[] if include is None else [Path(include)]
        self.parameter_count=0
        method=variant.method
        root=models/f"{variant.regime}-{variant.width}-{seed}"
        text=Path(physics_file).read_text() if physics_file is not None else source(RECIPES[variant.profile])
        self.physics_hash=hashlib.sha256(text.encode()).hexdigest()
        math=Program(text)
        reference=build()["base"]
        typed={equation.name:equation.expression.type for equation in math.graph}
        standard={equation.name:equation.expression.type for equation in reference.graph}
        if set(math.inputs)-SOURCES.keys() or any(typed.get(name)!=standard[name] for name in (*QUANTITIES,*EXACTS)):
            raise ValueError("A deployment blueprint must use supported sensors and standard prediction dimensions.")
        self.math=jax.jit(partial(evaluate,math,lib=jnp))
        self.nets={}
        for key in ({"B":("B",),"C":("C",),"D":("G","D"),"E":("E",),"F":("F",),"G":("G",)}.get(method,())):
            module=(Dynamics if key in "EFG" else Proposal)(variant.width)
            fname=f"update-{variant.update}.msgpack" if variant.update else "weights.msgpack"
            path=root/key/fname
            weights=serialization.from_bytes(initialize(module),path.read_bytes())
            self.paths.append(path)
            self.parameter_count+=parameters(weights)
            self.nets[key]=jax.jit(partial(module.apply,weights))

    def evaluate(self,proprio,raw,actions,goal,desired):
        method=self.variant.method
        latencies={}
        start=perf_counter()
        if method in ("A","B"):
            numerical=np.zeros((*actions.shape[:-1],7,4),np.float32)
        elif method=="E":
            numerical=np.zeros((*actions.shape[:-1],7,4),np.float32)
            numerical[...,:5,3]=1.
        else:
            numerical=np.asarray(self.math(raw,actions))
        numerical_seconds=perf_counter()-start
        original=numerical[...,:5,0]
        prediction=original
        uncertainty=numerical[...,:5,2]
        model_delta=np.zeros_like(prediction)
        stamp=perf_counter()
        if method in "DEFG":
            key="G" if method=="D" else method
            mean,sigma,delta=self.nets[key](proprio,raw,actions,goal,numerical)
            prediction=np.asarray(mean)[...,1]
            uncertainty=np.asarray(sigma)[...,1]
            model_delta=np.asarray(delta)[...,1]
        latencies["predictor_seconds"]=perf_counter()-stamp
        stamp=perf_counter()
        if method=="D":
            numerical=jnp.asarray(numerical).at[...,:5,0].set(prediction).at[...,:5,2].set(uncertainty)
        if method in "BCD":
            logits=np.asarray(self.nets[method](proprio,raw,actions,goal,numerical))
            score=-TEACHER_TEMP*logits
            tolerance=.004
        elif method in ("E","F","G","P"):
            score=scoring(prediction,desired,actions,lib=np)+.04*uncertainty.mean(-1)
            tolerance=.004
        else:
            score=np.zeros(actions.shape[:-1],np.float32)
            tolerance=0.
        choice=score.argmin(-1)
        chosen_score=np.take_along_axis(score,choice[:,None],axis=1)[:,0]
        choice=np.where(score[:,0]-chosen_score>=tolerance,choice,0)
        latencies["score_seconds"]=perf_counter()-stamp
        latencies["math_seconds"]=numerical_seconds
        return choice,score,original,prediction,model_delta,uncertainty,latencies
