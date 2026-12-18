"""Deterministic V29 scenario book. True forces are separate from the model interpreter."""
import math
import numpy as np
from dataclasses import dataclass
from itertools import product
from functools import lru_cache

SEEDS=(17,29,43)
SINGLE=("friction","incline","damping","drag","spring","cubic","static","impact","coupled","pendulum")
MIX=("friction+incline","spring+damping","spring+incline+friction","coupled+drag",
     "static+friction","drag+incline","cubic+damping","spring+drag+incline")
PORTS="V X A Q D C B".split()
KINDS={"friction":"dry sliding contact","incline":"tilted rail","damping":"viscous dashpot",
       "drag":"turbulent fluid","spring":"elastic tether","cubic":"hardening elastic tether",
       "static":"breakaway latch","impact":"collision","coupled":"link to another carriage",
       "pendulum":"hanging rod","fractional":"unfamiliar fluid","shift":"unfamiliar tether"}
RANGES=dict(friction=(1.4,3.7),incline=(6.,12.),damping=(1.4,3.2),drag=(1.2,2.8),
            spring=(2.3,4.6),cubic=(2.8,5.),static=(5.,8.),impact=(.32,.62),
            coupled=(2.,4.6),pendulum=(4.,8.),fractional=(1.3,2.4),shift=(2.,3.))
# key, phase, seed, sequence index, apparatus, hidden gains, controller initial conditions
@dataclass(frozen=True)
class Case:
    key:str
    phase:str
    seed:int
    i:int
    names:tuple
    gains:tuple
    initial:tuple

def cases(seed,phase):
    tag={"stream":0,"offline":1,"retention":2,"novel":3,"damage":4,"audit":5,"pilot":6}[phase]
    rng=np.random.default_rng(2900000+seed*1000+tag)
    if phase=="stream":
        # Acquisition on single effects only. Repeated balanced blocks with randomized order.
        names=[name for _ in range(50) for name in rng.permutation(SINGLE)]
    elif phase=="offline": names=list(MIX)*15
    elif phase=="retention": names=list(SINGLE)*6
    elif phase=="novel": names=["fractional","shift"]*20
    elif phase=="damage": names=list(SINGLE)*3
    elif phase=="audit": names=list(MIX)*3
    else: names=list(SINGLE)+list(MIX)+["fractional","shift"]
    for i,name in enumerate(names):
        effects=tuple(str(name).split("+"))
        gains=tuple(float(rng.uniform(*RANGES[k])) for k in effects)
        direction=rng.choice([-1.,1.])
        initial=(direction*rng.uniform(.78,1.32),rng.uniform(-.65,.65),direction*rng.uniform(.35,.92),
                 direction*rng.uniform(.25,.55),rng.uniform(-.6,.6),rng.uniform(.1,.45))
        yield Case(f"{phase}-{seed}-{i}",phase,seed,i,effects,gains,initial)

def plant(case,s):
    """Extra load in N, N m, or velocity loss for an instantaneous impact."""
    v,x,a,q,d,c,b=s
    total=0.
    for name,k in zip(case.names,case.gains):
        if name=="friction": y=np.cos(a)*np.sign(v)
        elif name=="incline": y=np.sin(a)
        elif name=="damping": y=v
        elif name=="drag": y=v*abs(v)
        elif name=="spring": y=x
        elif name=="cubic": y=x*x*x
        elif name=="static": y=b
        elif name=="impact": y=max(0.,c) if np.ndim(c)==0 else np.maximum(0.,c)
        elif name=="coupled": y=d
        elif name=="pendulum": y=np.sin(q)
        elif name=="fractional": y=np.sign(v)*abs(v)**1.7
        elif name=="shift": y=x*abs(x)**1.4
        else: raise ValueError(name)
        total+=k*y
    return total

def probes(c,offset=0):
    tag=int(c.phase in ("offline","novel","retention","audit","damage","pilot"))
    rng=np.random.default_rng(101000000*offset+300000*c.seed+50000*tag+2000*len(c.phase)+c.i)
    # Independent resets on a simulated calibration fixture. Every treatment gets the same records.
    v,x,a,q,d,w,b=rng.uniform(-1.,1.,(7,24))
    v*=2.; x*=1.32; a*=.65; q*=1.55; d*=1.25; w=np.maximum(w*2.2,0.)
    b=np.where(abs(b)<.4,0.,np.sign(b))
    v[b!=0]=0. if "static" in c.names else v[b!=0]
    if "static" not in c.names: b[:]=0
    if "impact" not in c.names: w[:]=0
    if "coupled" not in c.names: d[:]=0
    if "pendulum" not in c.names: q[:]=0
    if "incline" not in c.names: a[:]=0
    s=np.array([v,x,a,q,d,w,b])
    # Infer force via finite differences of a one-tick impulse experiment, m=1.6, dt=.025.
    # Latch measurements use the signed holding threshold; impact measures delta speed.
    force=rng.uniform(-4,4,24)
    true=plant(c,s)
    after=v+.025*(force-true)/1.6
    measured=force-1.6*(after-v)/.025
    if "impact" in c.names: measured=w-(w-true)
    if "static" in c.names: measured=np.where(b!=0,true,measured)
    return s,measured+rng.normal(0,.035,24)

# The compiler constructs independent signed-power features in SI-normalized coordinates.
# All fitted coefficients are constrained nonnegative, in the apparatus output unit.
EXP=(0.,.5,1.,1.2,1.5,1.7,2.,2.4,2.5,3.,4.)
ATOMS=tuple(p+f"{e:g}" for p,e in product("VXADQCB",EXP))+("SINQ","SINA","NV0")
def feature(atom,s):
    v,x,a,q,d,c,b=s
    if atom=="SINQ": return np.sin(q)
    if atom=="SINA": return np.sin(a)
    if atom=="NV0": return np.cos(a)*np.sign(v)
    z=s[PORTS.index(atom[0])]
    return np.sign(z)*abs(z)**float(atom[1:])

def unit(c):
    return "m/s" if "impact" in c.names else "Nm" if "pendulum" in c.names else "N"
