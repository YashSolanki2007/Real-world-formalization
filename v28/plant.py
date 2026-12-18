"""Independent deployment plants and nominal-only supervised motors for V28."""

from dataclasses import asdict,dataclass
import hashlib
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

FAMILIES=("block","spring","impact","arm","coupled")
SEEDS=(17,29,43)
DT=.025
HORIZON=80
CAP={"block":37.,"spring":32.,"impact":17.,"arm":52.,"coupled":33.}
UNITS={"block":"N","spring":"N","impact":"N*s","arm":"N*m","coupled":"N"}
SETTINGS={
    "block":("slope","friction","drag","mass","composition","reverse_composition"),
    "spring":("mass","damping","nonlinear","periodic","composition","composition"),
    "impact":("contact","restitution","external","inertia","composition","composition"),
    "arm":("payload","damping","orientation","external","composition","composition"),
    "coupled":("coupling","drag","mass","periodic","composition","composition"),
}

NOMINAL={
    "block":dict(mass=2., angle=0., mu=.19, static_mu=.238, drag=0., quad=0.),
    "spring":dict(mass=1.6, spring=3.2, damping=.55, cubic=0., drive=0., freq=2.0),
    "impact":dict(mass=2., mass_b=1.15, restitution=.33, other_v=.15, external=0., contact=0.),
    "arm":dict(mass=1.6, mass_b=1.05, length=.72, length_b=.53, payload=0., damping=.19, orientation=0., external=0.),
    "coupled":dict(mass=1.55, mass_b=1.85, spring=2.25,damping=.44, coupling=0.,quad=0.,drive=0.,freq=2.4),
}
DIMENSIONS={"block":1,"spring":1,"impact":1,"arm":2,"coupled":2}
SEMANTICS={
    "block":"A single block slides along a rigid plane. Force is commanded along the positive plane axis.",
    "spring":"One mass slides along a spring and damper, with the coordinate measured from the rest position.",
    "impact":"An actuator applies an impulse to cart A immediately before a possible one-dimensional contact with cart B. The goal concerns cart A after contact.",
    "arm":"A two-link planar arm is independently actuated at the shoulder and elbow. Both joint coordinates are measured from the downward-zero orientation.",
    "coupled":"Two independently actuated carts move along one axis. Both have support springs. Measurable coupling links the carts.",
}

@dataclass(frozen=True)
class Case:
    id: str
    system: str
    seed: int
    shift: str
    physics: dict
    goal: list
    q: list
    v: list
    phase: float


def draw(system,seed,index,cohort=0,profile=None):
    g=np.random.default_rng(280003+187097*cohort+9901*seed+index+7151*FAMILIES.index(system))
    d=DIMENSIONS[system]
    p=NOMINAL[system].copy()
    tag=SETTINGS[system][index%6] if profile is None else profile
    goal=g.uniform(.8,2.4,d)
    signed_trial=index%3==0 if cohort<2 else (index//6 + (seed==29))%3==0
    if system=="block" and (signed_trial or tag=="reverse_composition"):
        goal=-goal
    if system in ("arm","coupled") and index%2==0:
        goal[1]=-goal[1]*.6
    direction=-1 if (index%2 if cohort<2 else (index//6+SEEDS.index(seed))%2) else 1
    combo="composition" in tag
    if system=="block":
        if tag=="slope" or combo:
            p["angle"]=direction*g.uniform(.13,.49)
        if tag=="friction" or combo:
            p["mu"]=g.uniform(.23,.48)
            p["static_mu"]=p["mu"]*1.25
        if tag=="drag" or combo:
            p["drag"]=g.uniform(.29,1.0)
            p["quad"]=g.uniform(.09,.48)
        if tag=="mass" or combo:
            p["mass"]=g.uniform(2.25,2.8) if combo else g.uniform(1.18,3.)
    elif system=="spring":
        if tag=="mass" or combo: p["mass"]=g.uniform(.98,2.6)
        if tag=="damping" or combo: p["damping"]=g.uniform(.8,2.05)
        if tag=="nonlinear" or combo: p["cubic"]=g.uniform(.4,1.15)
        if tag=="periodic" or combo: p["drive"]=g.uniform(1.,2.8)
    elif system=="impact":
        if tag!="nominal": p["contact"]=1.
        if cohort>=2 and tag!="nominal": p["other_v"]=g.uniform(-.35,.62)
        if tag=="restitution" or combo: p["restitution"]=g.uniform(.12,.55)
        if tag=="external" or combo: p["external"]=g.uniform(-1.,1.15)
        if tag=="inertia" or combo: p["mass"]=g.uniform(1.7,2.72)
        if combo: p["mass_b"]=g.uniform(.75,1.43)
    elif system=="arm":
        if tag=="payload" or combo: p["payload"]=g.uniform(.15,.72)
        if tag=="damping" or combo: p["damping"]=g.uniform(.37,.80)
        if tag=="orientation" or combo: p["orientation"]=direction*g.uniform(.17,.5)
        if tag=="external" or combo: p["external"]=g.uniform(-1.1,1.25)
        if combo: p["mass_b"]=g.uniform(.85,1.33)
        goal*=.46
    else:
        if tag=="coupling" or combo: p["coupling"]=g.uniform(1.8,4.)
        if tag=="drag" or combo: p["quad"]=g.uniform(.23,.65)
        if tag=="mass" or combo: p["mass_b"]=g.uniform(1.25,2.65)
        if tag=="periodic" or combo: p["drive"]=g.uniform(.75,2.05)
        goal*=.64
    q=g.uniform(-.38,.45,d)
    if system=="arm": q[1]+=direction*.26
    if system=="coupled": q*=1.8
    v=goal+g.uniform(-.27,.27,d)
    if system=="impact":
        v=np.array([g.uniform(.67,1.4)])
        goal=np.array([g.uniform(1.22,2.6)])
    return Case(f"{system}-{cohort}-{seed}-{index}",system,seed,tag,p,goal.tolist(),q.tolist(),v.tolist(),
                float(g.uniform(-.65,.75)))


def requested(case,v):
    return np.clip(2.8*(np.asarray(case.goal)-v),-6.,6.)


def arm_terms(q,v,p):
    m1,m2,l1,l2=(p[k] for k in ("mass","mass_b","length","length_b"))
    payload=p["payload"]
    r2=l2*.5
    h=(m2*r2+payload*l2)*l1
    d=m2*(r2*r2+l2*l2/12)+payload*l2*l2
    a=(m1/3.+m2+payload)*l1*l1+d+2*h*np.cos(q[1])
    b=d+h*np.cos(q[1])
    g2=9.81*(m2*r2+payload*l2)*np.sin(q.sum()+p["orientation"])
    g1=9.81*(m1*.5+m2+payload)*l1*np.sin(q[0]+p["orientation"])+g2
    terms=np.array([g1-h*np.sin(q[1])*(2*v[0]*v[1]+v[1]**2)+p["damping"]*v[0]-p["external"],
                    g2+h*np.sin(q[1])*v[0]**2+p["damping"]*v[1]+.35*p["external"]])
    return np.array([[a,b],[b,d]]),terms


def contact_axis(v,parallel,normal,p):
    kinetic=p["mu"]*normal
    static=p["static_mu"]*normal
    if abs(v)<1e-7:
        if abs(parallel)<=static:
            return parallel
        return np.sign(parallel)*kinetic
    return np.sign(v)*kinetic


def arm_integrate(q,v,p,u):
    """Integrate the actual plant through one control tick with stable internal steps."""
    n=max(4,int(np.ceil(14.*DT*np.max(np.abs(v)))))
    delta=DT/n
    def acceleration(position,velocity):
        inertia,load=arm_terms(position,velocity,p)
        return np.linalg.solve(inertia,u-load)
    for _ in range(n):
        k1=acceleration(q,v)
        k2v=v+.5*delta*k1
        k2=acceleration(q+.5*delta*v,k2v)
        k3v=v+.5*delta*k2
        k3=acceleration(q+.5*delta*k2v,k3v)
        k4v=v+delta*k3
        k4=acceleration(q+delta*k3v,k4v)
        q=q+(delta/6)*(v+2*k2v+2*k3v+k4v)
        v=v+(delta/6)*(k1+2*k2+2*k3+k4)
    return q,v


def evolve(case,p,q,v,time,u,*,refined=True):
    """Reference simulator. The executable approximation is implemented separately."""
    system=case.system
    q,v,u=map(np.asarray,(q,v,u))
    if system=="block":
        normal=p["mass"]*9.81*np.cos(p["angle"])
        parallel=float(u[0]-p["mass"]*9.81*np.sin(p["angle"]))
        resist=p["drag"]*v[0]+p["quad"]*abs(v[0])*v[0]
        acc=(parallel-contact_axis(v[0],parallel,normal,p)-resist)/p["mass"]
        after=v[0]+DT*acc
        if v[0]*after<0:
            used=-v[0]/acc
            remainder=DT-used
            restart=(parallel-contact_axis(0.,parallel,normal,p))/p["mass"]
            after=remainder*restart
            position=q[0]+.5*(v[0]*used+after*remainder)
        else:
            position=q[0]+.5*(v[0]+after)*DT
        return np.array([position]),np.array([after])
    if system=="impact":
        a=float(v[0]+(u[0]+p["external"])/p["mass"])
        distance=max(0.,a-p["other_v"])
        j=p["contact"]*(1.+p["restitution"])*p["mass"]*p["mass_b"]/(p["mass"]+p["mass_b"])*distance
        nxt=a-j/p["mass"]
        return q+DT*nxt,np.array([nxt])
    if system=="spring":
        load=p["spring"]*q+p["damping"]*v+p["cubic"]*q**3-p["drive"]*np.sin(p["freq"]*time+case.phase)
        acc=(u-load)/p["mass"]
    elif system=="arm":
        if refined:
            return arm_integrate(q,v,p,u)
        m,load=arm_terms(q,v,p)
        acc=np.linalg.solve(m,u-load)
    else:
        coupling=p["coupling"]*(q[0]-q[1])
        loads=p["spring"]*q+p["damping"]*v+p["quad"]*abs(v)*v+np.array([coupling,-coupling])
        loads-=p["drive"]*np.array([np.sin(p["freq"]*time+case.phase),np.cos(p["freq"]*time+case.phase)])
        acc=(u-loads)/np.array([p["mass"],p["mass_b"]])
    after=v+DT*acc
    return q+.5*(v+after)*DT,after


def nominal_action(case,q,v,reference=None):
    p=NOMINAL[case.system] if reference is None else reference
    a=requested(case,v)
    if case.system=="block":
        direction=np.sign(v[0]) if abs(v[0])>1e-6 else np.sign(case.goal[0])
        return np.array([p["mass"]*(a[0]+9.81*p["mu"]*direction)])
    if case.system=="spring":
        return p["mass"]*a+p["spring"]*q+p["damping"]*v
    if case.system=="impact":
        return p["mass"]*(np.asarray(case.goal)-v)
    if case.system=="arm":
        matrix,bias=arm_terms(q,v,p)
        return matrix@a+bias
    return np.array([p["mass"],p["mass_b"]])*a+p["spring"]*q+p["damping"]*v


def features(case,q,v):
    return np.concatenate([q,v,case.goal])


@dataclass(frozen=True)
class SensorBasis:
    system: str

    def __call__(self,case,q,v):
        if self.system=="block":
            return np.r_[v,case.goal,requested(case,v),np.sign(v)]
        if self.system=="arm":
            joint=np.r_[q,np.sum(q)]
            coordinates=np.r_[np.sin(joint),np.cos(joint),v/3.,requested(case,v)/6.]
            # Periodic joint observations and generic interactions. No plant coefficients enter the network.
            indexes=ARM_BASIS
            return np.r_[coordinates,np.prod(coordinates[indexes[0]],axis=1),
                         np.prod(coordinates[indexes[1]],axis=1)]
        if self.system=="impact":
            return np.r_[v,case.goal]
        return np.r_[q,v,case.goal,requested(case,v)]


ARM_BASIS=tuple(np.array(list(combinations_with_replacement(range(10),order))) for order in (2,3))


class Motor:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.data={k:f[k] for k in f.files}
        self.hash=hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def command(self,case,q,v):
        key=f"{case.system}-{case.seed}"
        f=SensorBasis(case.system)(case,q,v) if key+"_basis" in self.data else features(case,q,v)
        h=np.tanh(f@self.data[key+"_w"]+self.data[key+"_b"])
        return np.clip(np.r_[1.,f,h]@self.data[key+"_head"],-CAP[case.system],CAP[case.system])


def fit(path,stable=False):
    report=[]
    data={}
    for system in FAMILIES:
        d=DIMENSIONS[system]
        for seed in SEEDS:
            rng=np.random.default_rng(280015+seed+FAMILIES.index(system)*1381)
            case=draw(system,seed,0,profile="nominal")
            x=[]
            y=[]
            step_count=3600 if stable else 1850
            review_count=400 if stable else 250
            cutoff=step_count-review_count
            encode=SensorBasis(system) if stable else features
            for _ in range(step_count):
                q=rng.uniform(-np.pi,np.pi,d) if stable and system=="arm" else rng.uniform(-1.7,1.7,d)
                v=rng.uniform(-3.5,3.5,d) if stable else rng.uniform(-3.,3.,d)
                goal=rng.uniform(-2.65,2.65,d)
                local=Case(case.id,system,seed,"nominal",NOMINAL[system],goal.tolist(),q.tolist(),v.tolist(),0.)
                x.append(encode(local,q,v))
                y.append(np.clip(nominal_action(local,q,v),-CAP[system],CAP[system]))
            x,y=np.asarray(x),np.asarray(y)
            w=rng.normal(0.,.20 if stable and system=="arm" else .85,(x.shape[1],96))
            b=rng.uniform(-1.5,1.5,96)
            z=np.column_stack([np.ones(len(x)),x,np.tanh(x@w+b)])
            head=np.linalg.solve(z[:cutoff].T@z[:cutoff]+.008*np.eye(z.shape[1]),z[:cutoff].T@y[:cutoff])
            k=f"{system}-{seed}"
            data.update({k+"_w":w,k+"_b":b,k+"_head":head})
            if stable:
                data[k+"_basis"]=np.array([1],dtype=np.uint8)
            report.append(dict(system=system,seed=seed,trajectories=cutoff,review_cases=review_count,physical_distribution=NOMINAL[system],
                               parameter_count=int(w.size+b.size+head.size),
                               nominal_mae=float(np.abs(z[cutoff:]@head-y[cutoff:]).mean())))
    np.savez(path,**data)
    return report


def make_cases(count,systems=FAMILIES,cohort=0):
    return [asdict(draw(system,seed,i,cohort=cohort)) for system in systems for seed in SEEDS for i in range(count)]
