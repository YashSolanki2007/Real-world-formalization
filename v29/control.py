"""Independent scored deployments. The policy sees state, apparatus and estimated coefficients."""
from functools import lru_cache
import math
from pathlib import Path
import numpy as np
from .design import plant, feature, ATOMS

@lru_cache(None)
def weights():
    path=Path(__file__).resolve().parents[1]/"results/v28_h200/motors.npz"
    with np.load(path,allow_pickle=False) as fp:
        return {k:np.ascontiguousarray(fp[k]) for k in fp.files}

@lru_cache(None)
def motor(system,seed):
    data=weights()
    w,b,h=[data[f"{system}-{seed}_{p}"] for p in ("w","b","head")]
    limit=17. if system=="impact" else 32.
    def call(x,v,goal):
        f=np.array([x,v,goal])
        out=float(h[0,0]+f@h[1:4,0]+np.tanh(f@w+b)@h[4:,0])
        return min(limit,max(-limit,out))
    return call

def predict(program,s):
    return sum(g*feature(t,s) for t,g in program)

def stats(err,clips,actions):
    return dict(success=bool(np.mean(err[-20:])<(.15 if len(err)==1 else .24)),
                mae=float(np.mean(err)),final=float(np.mean(err[-20:])),clips=int(clips),first=float(actions[0]),
                peak=float(max(abs(u) for u in actions)))

@lru_cache(120000)
def roll(c,program=(),action=None,oracle=False):
    goal,x,v,angle,other,wall=c.initial
    a=angle if "incline" in c.names else 0.
    if "impact" in c.names:
        # Pre-collision impulse. Invert the estimated velocity loss numerically.
        net=motor("impact",c.seed)
        start=abs(v)
        target=abs(goal)+.55
        base=net(x,start,target)
        def excess(u,truth):
            incoming=start+u/2.
            s=(start,x,0.,0.,0.,max(incoming-wall,0.),0.)
            return incoming-(plant(c,s) if truth else predict(program,s))-target
        u=base
        if program or oracle:
            lo,hi=-17.,17.
            for _ in range(22):
                mid=(lo+hi)/2.
                if excess(mid,oracle)>0: hi=mid
                else: lo=mid
            u=(hi+lo)/2.
        if action is not None: u=action
        return stats([abs(excess(u,True))],int(abs(u)>=16.999),[u])
    latch="static" in c.names
    if latch: v=0.
    net=motor("spring",c.seed)
    errs=[]; commands=[]; clips=0
    # A unit-normalized torsional carriage uses the same motor in joint units.
    for _ in range(40):
        at_rest=abs(v)<1.e-9
        b=math.copysign(1.,goal) if latch and at_rest else 0.
        s=(v,x,a,x if "pendulum" in c.names else 0.,x-other if "coupled" in c.names else 0.,0.,b)
        base=net(x,v,goal)
        extra=plant(c,s)
        offer=base+(extra if oracle else predict(program,s))
        if action is not None: offer=action
        u=min(32.,max(-32.,offer))
        clips+=int(offer!=u)
        commands.append(u)
        f=u-3.2*x-.55*v
        # Static latch resists up to a threshold at rest. At release the threshold
        # is removed for the remainder of the interval. Kinetic friction is separate.
        if b:
            if abs(f)<=abs(extra): f=0.
        else:
            f-=extra
        new=v+.025*f/1.6
        x+=.0125*(v+new)
        if "coupled" in c.names:
            # Reference cart moves in reaction to the same link force.
            wall+=.025*plant(c,(0.,0.,0.,0.,s[4],0.,0.))/1.85
            other+=.025*wall
        v=new
        errs.append(abs(v-goal))
    return stats(errs,clips,commands)
