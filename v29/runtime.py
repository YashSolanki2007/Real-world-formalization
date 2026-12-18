"""Verified local library and routing. Numerical execution never calls a language model."""
from functools import lru_cache
from itertools import combinations
from dataclasses import dataclass, field
import numpy as np
from .design import feature,unit,probes,ATOMS
from .control import roll
from .requests import parse,phrase

LIMIT=.14

@lru_cache(8000)
def data(c):
    s,y=probes(c)
    return np.column_stack([feature(t,s) for t in ATOMS]),y
INDEX={t:i for i,t in enumerate(ATOMS)}

def ok(y):
    return max(float(y[:12]@y[:12])/12,float(y[12:18]@y[12:18])/6,
               float(y[18:]@y[18:])/6)<=LIMIT**2

@lru_cache(80000)
def check(c,terms,fixed=()):
    if not terms or len(terms)>3 or len(set(terms))!=len(terms): return ()
    a,y=data(c)
    x=a[:,[INDEX[t] for t in terms]]
    if fixed: gains=np.array(fixed)
    else:
        gains,_,rank,_=np.linalg.lstsq(x[:12],y[:12],rcond=None)
        if rank!=len(terms): return ()
    if not ((gains>0)&(gains<25.)).all() or not ok(x@gains-y): return ()
    return tuple(zip(terms,map(float,gains)))

@lru_cache(60000)
def search(c,terms,fixed=()):
    """Greedy positive sparse pursuit, max three terms. No test rollout in selection."""
    a,y=data(c)
    if not terms: return ()
    x=a[:12,[INDEX[t] for t in terms]]
    norm=np.sum(x*x,axis=0)
    chosen=[]
    r=y[:12].copy()
    for _ in range(min(3,len(terms))):
        dot=x.T@r
        coeff=np.array(fixed) if fixed else np.clip(dot/np.maximum(norm,1.e-12),0.,25.)
        improvement=2*dot*coeff-norm*coeff**2
        improvement[chosen]=-np.inf
        j=int(np.argmax(improvement))
        if improvement[j]<=1.e-6: break
        chosen.append(j)
        selected=tuple(terms[k] for k in chosen)
        g=tuple(fixed[k] for k in chosen) if fixed else ()
        candidate=check(c,selected,g)
        if candidate: return candidate
        mat=x[:,chosen]
        if not fixed: g=np.maximum(0,np.linalg.lstsq(mat,y[:12],rcond=None)[0])
        r=y[:12]-mat@g
    return ()

@dataclass
class Library:
    atoms:dict=field(default_factory=dict)
    programs:dict=field(default_factory=dict)
    actions:dict=field(default_factory=dict)
    events:list=field(default_factory=list)

    def size(self,m):
        return len(self.programs) if m=="H" else len(self.actions) if m=="F" else len(self.atoms)

    def retrieve(self,c,m,memo):
        if m=="D": return search(c,("V1","X1"))
        if m=="L": return search(c,ATOMS)
        if m=="H":
            cached=self.programs.get(c.names,())
            return check(c,tuple(t for t,g in cached),tuple(g for t,g in cached))
        if m not in ("G","I","J","K","R"): return ()
        candidates={}
        for (u,t),g in self.atoms.items():
            if u!=unit(c): continue
            if m=="G":
                words=memo[t]
                for k in words: candidates[k]=g
            else: candidates[t]=g
        return search(c,tuple(candidates),tuple(candidates.values()) if m=="I" else ())

    def accept(self,c,m,prog,res,source):
        if not res["success"] or res["clips"] or not prog: return
        if m=="F": self.actions[c.names]=res["first"]
        elif m=="H": self.programs[c.names]=prog
        elif m in ("G","I","J","K"):
            for t,g in prog:
                if (unit(c),t) not in self.atoms:
                    self.atoms[unit(c),t]=g
                    self.events.append(dict(key=c.key,source=source,term=t,unit=unit(c),coefficient=g,
                                            text=phrase(t),apparatus=list(c.names)))

def step(c,m,library,answers):
    train=c.phase=="stream"
    prog=library.retrieve(c,m,answers["memory"])
    src="library" if prog else "motor"
    used_local=used_teacher=False
    act=None
    if m=="M": src="oracle"
    elif m=="F" and c.names in library.actions:
        act=library.actions[c.names]
        src="action"
    elif m=="C":
        used_teacher=True
        prog=check(c,answers["reference"][c.key])
        src="reference" if prog else "motor"
    elif not prog and m in "BEFGHIJK":
        used_local=True
        prog=check(c,answers["local"][c.key])
        if prog: src="local"
        elif train and m not in ("B","K"):
            used_teacher=True
            prog=check(c,answers["teacher"][c.key])
            if prog: src="teacher"
    result=roll(c,prog,act,m=="M")
    if train and src in ("teacher","local"): library.accept(c,m,prog,result,src)
    return dict(key=c.key,seed=c.seed,phase=c.phase,i=c.i,effect="+".join(c.names),method=m,
                source=src,local=used_local,teacher=used_teacher,library=library.size(m),program=prog,**result)
