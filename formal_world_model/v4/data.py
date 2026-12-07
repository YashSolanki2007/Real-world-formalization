"""Reproducible shared demonstrations, held-out physics and editable programmes."""
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .gait import Interpreter,parse
from .sim import NOMINAL,UNFAMILIAR,Simulation
from .teacher import control,read_programs

HISTORY=3
OBS=19
SHAPE=HISTORY*(OBS+6)+1
CONDITION=29
PARAMS=30
TRAIN_SEED=410914
VALID_SEED=719711
PROGRESS_SEEDS=(73103,73139,73149)
TEST_SEEDS=(85501,85513,85517,85523,85531,85543,85549,85571)
MARGIN=.25
HORIZON=200


def fixtures(progs):
    slow,medium,fast=progs
    # Unseen but valid combinations of target speed, frequency and paired phase offsets.
    speeds={"slow":slow,"medium":medium,"fast":fast}
    speeds["timing"]=(replace(medium[0],offset=tuple(x+d for x,d in zip(medium[0].offset,(.20,.0,-.10,-.22,0.,.13)))),medium[1])
    speeds["stride"]=(replace(medium[0],amplitude=tuple(.77*x for x in medium[0].amplitude)),medium[1])
    speeds["gait_extrapolation"]=(replace(medium[0],frequency=max(.4,medium[0].frequency-.36)),medium[1])
    speeds["novel"]=(blend(slow,fast,.63,perturb=.08))
    return speeds


def blend(a,b,w,perturb=0):
    p,g=a
    q,h=b
    shift=lambda x,y:tuple((1-w)*i+w*j for i,j in zip(x,y))
    offsets=np.asarray(p.offset)+w*np.angle(np.exp(1j*(np.asarray(q.offset)-p.offset)))
    offsets+=np.array((-.08,.03,.07,.16,-.05,.14))*perturb
    # Interpolate the convex admissible joint-envelope intervals.
    blended=replace(p,speed=(1-w)*p.speed+w*q.speed,frequency=(1-w)*p.frequency+w*q.frequency,
                    bias=shift(p.bias,q.bias),amplitude=tuple(a*(1-perturb*.25) for a in shift(p.amplitude,q.amplitude)),
                    offset=tuple(offsets))
    return blended,shift(g,h)


class History:
    def __init__(self,observation):
        value=np.r_[observation.vector(),np.zeros(6,np.float32)]
        self.rows=[value.copy() for _ in range(HISTORY-1)]
        self.previous=np.zeros(6,np.float32)

    def input(self,observation,tick):
        current=np.r_[observation.vector(),self.previous]
        return np.concatenate((*self.rows,current,np.array([(tick%HORIZON)/HORIZON],np.float32)))

    def update(self,observation,action):
        self.rows.append(np.r_[observation.vector(),self.previous])
        del self.rows[0]
        self.previous=np.asarray(action,np.float32)


def randomized(rng):
    return tuple(rng.uniform(lo,hi) for lo,hi in ((.8,1.2),(.7,1.3),(.8,1.2),(.8,1.2)))


def cases(suite,count,progs):
    names=fixtures(progs)
    seeds=PROGRESS_SEEDS if suite=="progress" else TEST_SEEDS
    conditions={
        "nominal":(NOMINAL,None,0.0,"medium"),
        "unfamiliar":(UNFAMILIAR,None,0.0,"medium"),
        "novel_program":(NOMINAL,None,0.0,"novel"),
        "familiar":((.88,1.17,1.10,.89),None,0.0,"medium"),
        "extrapolation":((1.39,.56,.69,1.38),None,0.0,"medium"),
        "push":(NOMINAL,(72,-1.4),0.0,"medium"),
        "observation_noise":(NOMINAL,None,.025,"medium"),
        "slow":(NOMINAL,None,0.0,"slow"),
        "fast":(NOMINAL,None,0.0,"fast"),
        "timing":(NOMINAL,None,0.0,"timing"),
        "gait_extrapolation":(NOMINAL,None,0.0,"gait_extrapolation"),
        "stride":(NOMINAL,None,0.0,"stride"),
        "edited":(NOMINAL,None,0.0,"switch"),
    }
    names_used=("nominal","unfamiliar","edited") if suite=="progress" else tuple(conditions)
    result=[]
    for name in names_used:
        p,impulse,noise,gait=conditions[name]
        for seed in seeds[:count]:
            schedule=([(0,names["slow"]),(65,names["fast"]),(132,names["medium"])] if gait=="switch"
                      else [(0,names[gait])])
            result.append({"label":name,"seed":seed,"physics":p,"push":impulse,"noise":noise,"schedule":schedule})
    return result


def _working(arguments):
    start,count,base,docs=arguments
    rows=[]
    examples=[]
    sim=Simulation()
    progs=[(parse(p,sim.limits),g) for p,g in docs]
    for index in range(start,start+count):
        rng=np.random.default_rng(np.random.SeedSequence([base,407,index]))
        seed=int(rng.integers(2**31))
        i=index%len(progs)
        p,g=progs[i]
        if rng.random()<.45:
            neighbor=min(i+1,len(progs)-1) if i==0 or rng.random()<.5 else i-1
            p,g=blend(progs[i],progs[neighbor],rng.uniform(.08,.65),rng.uniform(0,.07))
        p=parse(p.document(),sim.limits)
        phys=NOMINAL if rng.random()<.37 else randomized(rng)
        obs=sim.reset(seed,phys)
        hist=History(obs)
        it=Interpreter(sim.dt)
        switched=progs[(i+1)%3] if index%9==0 else None
        for tick in range(HORIZON):
            if switched and tick in range(72,92):
                p_now,g_now=blend((p,g),switched,(tick-71)/20)
            else:
                p_now,g_now=switched if switched and tick>=92 else (p,g)
            if index%4==0 and tick in (48,110):
                sim.push(rng.uniform(-1.4,1.0))
                obs=sim.observe()
            c,phase,recover=it.condition(p_now,obs)
            command,base_u=control(obs,c,sim.gear,*g_now)
            actual=command if rng.random()>.05 else np.clip(command+rng.normal(0,.24,6),-1,1)
            x=hist.input(obs,tick)
            new,reward,speed,_=sim.step(actual)
            row=(x,p_now.static_features(),c,command.astype(np.float32),base_u.astype(np.float32),
                 np.asarray(g_now,np.float32),new.vector(),np.float32(reward),np.float32(speed),
                 np.array(phys,np.float32),np.int64(seed),np.int32(index),np.float32(phase),actual.astype(np.float32))
            rows.append(row)
            if not examples and tick==3:
                examples.append({"program":p_now.document(),"environment_seed":seed,"physics_recorded_for_offline_only":phys,
                    "phase":phase,"mode":"RECOVER" if recover else "TRACK","state_and_action_history":x.tolist(),
                    "formal_condition":c.tolist(),"teacher_action":command.tolist(),"nominal_action":base_u.tolist(),
                    "actual_executed_action":actual.tolist(),"resulting_observation":new.vector().tolist(),
                    "reward":reward,"actual_speed":speed})
            hist.update(obs,actual)
            obs=new
    sim.close()
    return tuple(map(np.stack,zip(*rows))),examples


def build(output,trajectories,workers,validation=50):
    output.mkdir(parents=True,exist_ok=True)
    sim=Simulation()
    docs=[(p.document(),g) for p,g in read_programs(output,sim)]
    sim.close()
    manifests={}
    sample=[]
    for split,n,seed in (("train",trajectories,TRAIN_SEED),("validation",validation,VALID_SEED)):
        path=output/f"dataset-{split}.npz"
        if path.exists():
            with np.load(path) as stored:
                if len(stored["x"])!=n*HORIZON: raise ValueError(f"{split} mismatch")
        else:
            partitions=[(i,min(12,n-i),seed,docs) for i in range(0,n,12)]
            with mp.get_context("fork").Pool(workers) as pool:
                results=pool.map(_working,partitions)
            keys=("x","program","condition","teacher","nominal","gains","next_observation","reward","speed",
                  "physics","seed","episode","phase","actual")
            arrays={k:np.concatenate([r[0][j] for r in results]) for j,k in enumerate(keys)}
            temp=path.with_name(path.stem+".new.npz")
            np.savez_compressed(temp,**arrays)
            temp.replace(path)
            sample.extend(item for r in results[:4] for item in r[1])
        with np.load(path) as stored:
            seeds=sorted(set(stored["seed"].tolist()))
        manifests[split]={"file":path.name,"trajectories":n,"transitions":n*HORIZON,"generator_seed":seed,
                          "sha256":file_hash(path),"rollout_seeds":seeds}
    if set(manifests["train"]["rollout_seeds"])&set(manifests["validation"]["rollout_seeds"]):
        raise RuntimeError("Train and validation environments overlap")
    used=set(manifests["train"]["rollout_seeds"])|set(manifests["validation"]["rollout_seeds"])
    if used&set(PROGRESS_SEEDS+TEST_SEEDS) or set(PROGRESS_SEEDS)&set(TEST_SEEDS):
        raise RuntimeError("Environment evaluation seed overlap")
    manifests["media_and_validation_seeds"]=PROGRESS_SEEDS
    manifests["test_seeds"]=TEST_SEEDS
    manifests["transitions_per_trajectory"]=HORIZON
    manifests["physics_order"]=["mass","friction","actuator_strength","damping"]
    manifests["physical_ranges"]=[[.8,1.2],[.7,1.3],[.8,1.2],[.8,1.2]]
    manifests["held_out_physics"]=UNFAMILIAR
    manifests["noninferiority_margin_mps"]=MARGIN
    (output/"dataset_manifest.json").write_text(json.dumps(manifests,indent=2)+"\n")
    if sample:
        (output/"training_samples.json").write_text(json.dumps(sample,indent=2)+"\n")
    return manifests


def file_hash(path):
    state=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""): state.update(block)
    return state.hexdigest()
