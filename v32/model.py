"""Fit sparse force models from sensors. No hidden plant labels in this module."""
import math
import numpy as np
from functools import lru_cache
from v31.program import feature,series,ERRORS
from v30.world import MASS,DT

def basis():
    # Domain-informed families with discretized, approximate shape parameters.
    out=["a","x","v","v*abs(v)","sign(v)","x*v","abs(x)*v"]
    for k in (1,2,3,3.5,4,5,6,8):
        out.extend((f"sin({k}*x)",f"tanh({k}*v)",f"tanh({k}*x)"))
    for k in (.15,.3,.5,1,2):
        out.append(f"v/({k}+v*v)")
    for k in (2,4,8):
        for s in (.5,.8):
            out.append(f"(1+{s}*tanh({k}*x))*tanh(6*v)")
    for k in (.25,.5,.75,1.):
        out.append(f"h=min(v+{k},max(v-{k},h));v-h")
    for k in (.6,.8,.9,.95,.97,.99):
        for t in ("x","v"):
            out.append(f"h={k}*h+{round(1-k,3)}*{t};h")
        for width in (.5,1.):
            out.append(f"h=min(2,{k}*h+.001*u*u);h*tanh({width}*u)")
    return tuple(out)
GRID=basis()

def clip(x,b=32.):
    return max(-b,min(b,x))

class Dynamics:
    def __init__(self,p):
        self.mass=MASS+sum(g for t,g in p if t=="a")
        if self.mass<.6:raise ValueError("inertia")
        self.rules=[(*feature(t),g) for t,g in p if t!="a"]
        self.memory=any(update for update,_,_ in self.rules)
        self.drive=any("u" in t.split(";")[-1] for t,k in p)
    def state(self,rows=()):
        h=(0.,)*len(self.rules)
        if self.memory:
            for x,v,a,u,*_ in rows:h=self.update(x,v,h,u)
        return h
    def update(self,x,v,h,u):
        if not self.memory:return h
        return tuple(f(x,v,0.,u,z) if f else 0. for (f,_,_),z in zip(self.rules,h))
    def force(self,x,v,h,u):
        return sum(k*f(x,v,0.,u,z) for (_,f,k),z in zip(self.rules,h))
    def step(self,x,v,h,u,bias=0.):
        a=(u-3.2*x-.55*v-self.force(x,v,h,u)-bias)/self.mass
        w=v+DT*a
        if not math.isfinite(w) or abs(w)>100: raise ValueError("unstable prediction")
        return x+DT*(v+w)/2,w,self.update(x,v,h,u)
    def inverse(self,x,v,h,a,bias=0.):
        base=self.mass*a+3.2*x+.55*v+bias
        val=base
        for _ in range(4 if self.drive else 1):
            val=clip(base+self.force(x,v,h,val),64.)
        return val
@lru_cache(10000)
def dyn(p):return Dynamics(p)

class Fit:
    def __init__(self,data,n):
        self.data=data
        self.rows=data[:,:4].tolist()
        self.y=data[:,4]
        self.n=n
        self.cache={}
    def col(self,t):
        if t not in self.cache:
            try:self.cache[t]=series(t,self.rows)[0]
            except ERRORS:self.cache[t]=None
        return self.cache[t]
    def rank(self,terms,limit=6):
        terms=tuple(dict.fromkeys(t for t in terms if self.col(t) is not None))
        if not terms:return []
        n=self.n
        x=np.array([self.col(t) for t in terms])
        y=self.y[:n]
        gram=np.einsum("ij,kj->ik",x[:,:n],x[:,:n])
        diag=gram.diagonal()
        dots=np.einsum("ij,j->i",x[:,:n],y)
        i,j=np.triu_indices(len(terms))
        one=i==j
        d=diag[i]*diag[j]-gram[i,j]**2
        ok=np.where(one,diag[i]>.001,d>.008*diag[i]*diag[j]+.00001)
        den=np.where(ok,np.where(one,diag[i],d),1.)
        a=np.where(one,dots[i],diag[j]*dots[i]-gram[i,j]*dots[j])/den
        b=np.where(one,0.,diag[i]*dots[j]-gram[i,j]*dots[i])/den
        ok&=(np.maximum(abs(a),abs(b))<=16.)
        if "a" in terms:
            ix=terms.index("a")
            ok&=(((i!=ix)|(a>=0))&((j!=ix)|(b>=0)))
        loss=(y@y-a*dots[i]-b*dots[j])/n+np.where(one,0.,.004)
        leaders=[]
        for k in np.argsort(np.where(ok,loss,np.inf))[:32]:
            if not ok[k]:break
            p=((terms[i[k]],float(a[k])),)
            if not one[k]:p+=((terms[j[k]],float(b[k])),)
            e=a[k]*x[i[k]]+b[k]*x[j[k]]-self.y
            train=float(np.mean(e[:n]**2)**.5)
            valid=float(np.mean(e[n:]**2)**.5) if len(e)>n else train
            # Estimated standard error conditional on the chosen structure.
            factor=max(train,.04)
            std=[float(factor/math.sqrt(diag[i[k]]))] if one[k] else [
                  float(factor*math.sqrt(diag[z]/den[k])) for z in (j[k],i[k])]
            leaders.append((max(train,valid)+.035*len(p),p,train,valid,std))
        return sorted(leaders)[:limit]

def forecast(p,data,start,commands):
    model=dyn(p)
    h=model.state(data.tolist())
    x,v=start
    vs=[]
    for u in commands:
        x,v,h=model.step(x,v,h,u)
        vs.append(v)
    return np.array(vs)
