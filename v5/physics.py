"""Shared vectorized physical trajectories and frozen blueprint interventions."""
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .dsl import Program, pack, parse, tokens

DT=.05
STEPS=120
HISTORY=8
MAX_FORCE=6.
SETTLE=50
CASE_SEEDS={"train":5012,"validation":2710013,"test":7199301,"pilot":3311}
TESTS=("T1","T2","T3","T4","T5","T6","T7","T8","T9","T10")
VARIANTS={"T6":("original","rename","rewrite","reorder"),
          "T8":("full","partial","hidden","unfamiliar","disturbed"),
          "T10":("absent","correct","incorrect")}

@dataclass(frozen=True)
class Ticket:
    source: str
    terms: tuple
    objective_values: tuple
    tol: tuple
    goal: tuple
    physical: tuple
    initial: tuple
    fixed_axis: int
    fixed: float
    observable: str
    preference: int
    suite: str
    variant: str
    eid: int
    depth: int
    linear: tuple
    described: float
    edits: tuple=()

def num(v):
    return f"{float(v):.5f}".rstrip("0").rstrip(".") or "0"

def finite_root(base, linear, quadratic, coulomb):
    low,high=np.full_like(base,-8.),np.full_like(base,8.)
    for _ in range(30):
        middle=(low+high)*.5
        test=linear*middle+quadratic*middle*np.abs(middle)+coulomb*np.tanh(middle/.24)
        low=np.where(test<=base,middle,low)
        high=np.where(test>base,middle,high)
    return (low+high)*.5

def ticket(rng,group,suite,variant,eid,alternative=0):
    angles=rng.choice([0.,.24,-.32,.49])
    family=group%7 if suite not in TESTS or suite in ("T1","T2","T5","T6","T8","T9","T10") else 0
    base_goal=np.round(rng.uniform(-1.65,1.65,2),4)
    if suite=="T1": base_goal[0]=[-1.6,-.8,.0,.8,1.6][group%5]
    if suite=="T2": base_goal[0]=[-2.62,-2.24,2.24,2.62][group%4]
    if suite=="T9":
        base_goal=(.6,.25)
        family=0
    init=np.r_[rng.uniform(-2,2,2),rng.uniform(-1.2,1.2,2)]
    mass,drag=rng.uniform(.78,1.68),rng.uniform(.42,1.03)
    quad,coul=0.,0.
    external=rng.uniform(-.47,.47,2)
    disturbance=rng.uniform(-.6,.6,2) if group%4==0 else np.zeros(2)
    mode=["hidden","partial","full"][group%3]
    if suite=="T8":
        mode=variant if variant in ("full","partial","hidden") else "hidden"
        if variant=="unfamiliar": mass,drag,coul=2.18,1.24,.21
        if variant=="disturbed": disturbance=np.array([1.4,-1.2])
    if suite=="T10": quad=.32; mode="full"; family=0; disturbance=np.zeros(2)
    if alternative==2: mass*=1.21; drag*=.82
    phys=tuple(map(float,(mass,drag,quad,coul,*external,*disturbance)))
    fixed_axis=-1
    fixed=0.
    if (group%7 in (3,4) and suite not in ("T2","T3","T4","T7","T8","T9","T10")) or suite=="T5":
        fixed_axis=group%2
        fixed=float(np.round(rng.uniform(-.68,.68),4))
        if alternative==1 or (suite=="T5" and variant=="changed"): fixed+=.62
    goal=np.array(base_goal)
    if alternative==1 and fixed_axis<0:
        goal[0]+= .62 if goal[0]<=0 else -.62
    if fixed_axis>=0:
        idx=fixed_axis
        goal[idx]=finite_root(np.asarray(fixed+external[idx]),drag,quad,coul)
    alias=lambda: "u"+str(int(rng.integers(100000,999999)))
    f,g,h=alias(),alias(),alias()
    prog=["OBSERVE position, velocity, time"]
    if mode in ("partial","full"): prog+=["PARAMETER mass = "+num(mass)]
    if mode=="full":
        prog+=["PARAMETER drag = "+num(drag),"PARAMETER external_x = "+num(external[0]),"PARAMETER external_y = "+num(external[1])]
        if suite!="T10": prog+=["DESCRIBE relation = -drag * velocity.x + external_x"]
    described=0.
    if suite=="T10" and variant!="absent":
        described=quad if variant=="correct" else -.24
        prog += ["PARAMETER resistance = "+num(described),
          f"DEFINE {f}(j,k): k * (j * abs(j))",
          f"DESCRIBE relation = -drag * velocity.x - {f}(velocity.x, resistance) + external_x"]
    c=float(angles)
    rows=np.eye(2)
    args=["velocity.x","velocity.y"]
    depth=1
    if family in (1,3,4,5,6) or suite in ("T3","T4","T6","T7"):
        rows=np.array([[1.,c],[0.,1.]])
        if fixed_axis==1: rows=np.array([[1.,0.],[c,1.]])
        a,b=("x","y") if fixed_axis!=1 else ("y","x")
        j=0 if fixed_axis!=1 else 1
        text=f"{f}(velocity.{a}, velocity.{b})"
        if suite=="T3":
            c=.38
            rows[j]=[1,c] if j==0 else [c,1]
            prog+= [f"DEFINE {g}(p): sin(p) + p",f"DEFINE {h}(q): {num(c)} * q",
                    f"DEFINE {f}(s,t): {g}(s + {h}(t))"]
            depth=5
        elif suite=="T4":
            c=-.42
            rows[j]=[1,c] if j==0 else [c,1]
            prog += [f"DEFINE {f}(s,t): clamp(s + {num(c)} * t, -4, 4)"]
            depth=4
        elif suite=="T6" and variant=="rewrite":
            prog += [f"DEFINE {f}(s,t): ({num(c)} * t + s) + 0"]
            depth=3
        elif suite=="T7":
            chain=[alias() for _ in range(5)]
            prog+= [f"DEFINE {chain[0]}(a,b): a + {num(c)} * b"]
            for i in range(1,len(chain)): prog += [f"DEFINE {chain[i]}(a,b): {chain[i-1]}(a,b) + 0"]
            prog+= [f"DEFINE {f}(s,t): {chain[-1]}(s,t)",f"LET {g} = time * 0"]
            depth=8
        elif family==6:
            prog+=[f"DEFINE {g}(t): {num(c)} * t",f"DEFINE {f}(s,t): s + {g}(t)"]
            depth=3
        else:
            prog+=[f"DEFINE {f}(s,t): s + {num(c)} * t"]
            depth=2
        args[j]=text
    idxs=[0,1] if fixed_axis<0 else [1-fixed_axis]
    tolerances=[.13]*len(idxs)
    if suite=="T4": tolerances=[.16]*len(idxs)
    targets=np.array(rows@goal)
    if suite=="T3": targets[0]+=np.sin(targets[0])
    requirements=[f"REQUIRE TRACK({args[i]}, {num(targets[i])}, {num(tol)})" for i,tol in zip(idxs,tolerances)]
    if suite=="T6" and variant=="reorder": requirements.reverse()
    preference=int(group%4==0 or suite=="T4")
    if suite=="T4": requirements += [f"PREFER TRACK(velocity.y, {num(goal[1]+.27)}, .25)"]
    if preference: requirements += ["PREFER MINIMIZE(norm(force), 0.025)"]
    prog+=requirements
    if fixed_axis>=0:
        prog += [f"FIX force.{['x','y'][fixed_axis]} = {num(fixed)}", "PREDICT force."+["y","x"][fixed_axis]]
    else:
        prog+=["PREDICT force.x, force.y"]
    if suite=="T6" and variant=="rename": prog=[x.replace(f,"rewritten_"+f) for x in prog]
    return Ticket("\n".join(prog),tuple(tuple(rows[i]) for i in idxs),tuple(float(targets[i]) for i in idxs),
                  tuple(tolerances),tuple(goal),phys,tuple(init),fixed_axis,fixed,mode,preference,suite,
                  variant,eid,depth,tuple(tuple(r) for r in rows),float(described))

def bank(split,count,selected=None):
    start=time.perf_counter()
    ret=[]
    if split=="test":
        for suite in selected or TESTS:
            choices=VARIANTS.get(suite,("base","changed") if suite=="T5" else ("base",))
            for variant in choices:
                for i in range(count):
                    seed=CASE_SEEDS[split]+i*47+1009*TESTS.index(suite)
                    t=ticket(np.random.default_rng(seed),i,suite,variant,seed)
                    if suite=="T9":
                        edits=[]
                        for tstep,value in ((40,2.25),(80,1.15)):
                            src=t.source.replace("TRACK(velocity.x, 0.6,","TRACK(velocity.x, "+num(value)+",")
                            # T9 uses coordinate goals throughout.
                            p=parse(src)
                            goal=np.array(t.goal)
                            goal[0]=value
                            edits.append((tstep,replace(t,source=src,goal=tuple(goal),
                                                       objective_values=(value,t.objective_values[1]))))
                        t=replace(t,edits=tuple(edits))
                    ret.append(t)
    else:
        for i in range(count):
            index=i//3
            seed=CASE_SEEDS[split]+index*57
            ret.append(ticket(np.random.default_rng(seed),index,split,str(i%3),seed,i%3))
    return ret,time.perf_counter()-start

def arrays(tickets):
    field=lambda k,dtype=np.float32:np.asarray([getattr(t,k) for t in tickets],dtype=dtype)
    return {"physical":field("physical"),"initial":field("initial"),"goal":field("goal"),
            "axis":field("fixed_axis",np.int64),"fixed":field("fixed"),"linear":field("linear"),
            "preference":field("preference"),"visible":np.asarray([[t.observable in ("partial","full"),
                 t.observable=="full",t.observable=="full"] for t in tickets],np.float32),
             "described":field("described")}

def resistance(velocity,phy):
    return (phy[:,1:2]*velocity+phy[:,2:3]*velocity*np.abs(velocity)+phy[:,3:4]*np.tanh(velocity/.24))

def dynamics(state,action,parameters,tick):
    velocity=state[:,2:4]
    ext=parameters[:,4:6]+((tick>=35) and (tick<66))*parameters[:,6:8]
    velocity=velocity+DT*(action+ext-resistance(velocity,parameters))/parameters[:,:1]
    return np.concatenate((state[:,:2]+DT*velocity,velocity),axis=1).astype(np.float32)

def assign(action,axis,fixed):
    out=action.copy()
    idx=np.flatnonzero(axis>=0)
    out[idx,axis[idx]]=fixed[idx]
    return out

def expert(state,design,tick,estimated=None):
    phy=design["physical"] if estimated is None else estimated
    velocity=state[:,2:4]
    goal=design["goal"].copy()
    force=phy[:,4:6]+((tick>=35) and (tick<66))*phy[:,6:8]
    # The exact stationary velocity on an assigned axis follows from the simulator force balance.
    ix=np.flatnonzero(design["axis"]>=0)
    if estimated is not None and len(ix):
        axis=design["axis"][ix]
        goal[ix,axis]=finite_root(design["fixed"][ix]+force[ix,axis],phy[ix,1],phy[ix,2],phy[ix,3])
    gain=(3.6-.30*design["preference"])[:,None]
    raw=gain*phy[:,:1]*(goal-velocity)+resistance(velocity,phy)-force
    return assign(np.clip(raw,-MAX_FORCE,MAX_FORCE),design["axis"],design["fixed"])

def compile_tokens(tickets):
    programs=[parse(t.source) for t in tickets]
    ids,numbers=pack([tokens(p) for p in programs])
    return programs,ids,numbers

def numeric(tickets,executed=False):
    design=arrays(tickets)
    n=len(tickets)
    context=np.zeros((n,32),np.float32)
    for i,t in enumerate(tickets):
        vals=np.asarray(t.objective_values)
        for j,(row,value) in enumerate(zip(t.terms,vals)):
            context[i,4*j:4*j+4]=(*row,value,t.tol[j])
        context[i,8:11]=[len(vals),t.fixed_axis,t.fixed]
        context[i,11:14]=[t.physical[0] if t.observable in ("full","partial") else 0,
            t.physical[1] if t.observable=="full" else 0,t.preference]
        if t.observable=="full": context[i,14:16]=t.physical[4:6]
        context[i,16:20]=[*design["visible"][i],float(t.suite=="T3")]
        if executed:
            p=parse(t.source)
            # Strong comparator solves objectives using only the published physics or nominal defaults.
            vx=np.zeros(2,np.float32)
            if t.fixed_axis<0:
                solved=vals.copy()
                if t.suite=="T3":
                    lo,hi=-5.,5.
                    for _ in range(26):
                        m=(lo+hi)*.5
                        if m+np.sin(m)<solved[0]: lo=m
                        else: hi=m
                    solved[0]=(lo+hi)*.5
                vx[:]=np.linalg.solve(np.asarray(t.terms),solved)
            if t.fixed_axis>=0:
                axis=t.fixed_axis
                drag=t.physical[1] if t.observable=="full" else .72
                ext=t.physical[4+axis] if t.observable=="full" else 0.
                vx[axis]=finite_root(np.asarray(t.fixed+ext),drag,max(0,t.described),0.)
                other=1-axis
                row=np.asarray(t.terms[0])
                vx[other]=(vals[0]-row[axis]*vx[axis])/row[other]
            context[i,20:22]=vx
            env={"position":np.zeros(2),"velocity":vx,"time":0.,"force":np.zeros(2)}
            rel=p.values("DESCRIBE",env)
            if rel: context[i,22]=rel[0][1][0]
            context[i,23]=t.described
    return context

def history(state,actions,tick):
    n=len(state)
    past=np.clip(np.arange(tick-HISTORY+1,tick+1),0,tick)
    prev=np.maximum(past-1,0)
    act=actions[:,prev].copy()
    act[:,past==0]=0
    x=np.concatenate((state[:,past],act),axis=-1)
    x=x/np.array([6.,6.,3.,3.,MAX_FORCE,MAX_FORCE],np.float32)
    return x.reshape(n,HISTORY*6)

def generate(tickets,steps=STEPS):
    rng=np.random.default_rng(910281)
    start=time.perf_counter()
    design=arrays(tickets)
    n=len(tickets)
    x=np.zeros((n,steps+1,4),np.float32)
    u=np.zeros((n,steps,2),np.float32)
    applied=np.zeros_like(u)
    x[:,0]=design["initial"]
    kick=(np.arange(n)%4)==1
    impulses=rng.uniform(-.72,.72,(n,2)).astype(np.float32)
    for i in range(steps):
        if i in (26,73):
            x[kick,i,2:4]+=impulses[kick]*(1 if i==26 else -.8)
        u[:,i]=expert(x[:,i],design,i)
        noisy=rng.random(n)<.18
        applied[:,i]=np.clip(u[:,i]+noisy[:,None]*rng.normal(0,.88,(n,2)),-MAX_FORCE,MAX_FORCE)
        applied[:,i]=assign(applied[:,i],design["axis"],design["fixed"])
        x[:,i+1]=dynamics(x[:,i],applied[:,i],design["physical"],i)
    return x,applied,u,time.perf_counter()-start
