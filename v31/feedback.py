"""Exploratory causal disturbance observer and watchdog, after the main comparison.
Hold all stored blueprints fixed. No model proposals or new fitting in this follow-up.
"""
from dataclasses import dataclass
from itertools import combinations
import gzip,json
import numpy as np
from .world import Case,ROOT,SEEDS,N,NAMES,GAINS,DT,MASS,LIMIT,LENGTH,goal,advance,prefix,motor,schedule
from .control import test
from .program import Evidence,ERRORS,feature,series
from .metrics import load,export

@dataclass(frozen=True)
class Fresh(Case):
    def rng(self):return np.random.default_rng([31200,self.seed,self.index])

def fresh(seed):
    rng=np.random.default_rng([31201,seed])
    groups=[(n,) for n in range(7)]+list(combinations(range(7),2))
    for i,g in enumerate(groups*2):
        yield Fresh(seed,100+i,"fresh",tuple((NAMES[k],float(GAINS[k]*rng.uniform(.65,1.4))) for k in g))

def follow(c,packet,p,observer,watch,noise=.025,delay=0):
    if delay and (p or watch): raise ValueError("Delay test uses only the standalone observer")
    queue=[0.]*delay
    data,(x,v,g,state)=packet
    net=motor(c.seed)
    ref=v
    rng=np.random.default_rng([31101,c.seed,c.index])
    sensors=data[:,:4].tolist()
    blocked=None
    rules=[]
    states=[]
    for term,k in p:
        update,f=feature(term)
        rules.append((update,f,k))
        states.append(series(term,sensors)[1] if update else 0.)
    correction=0.
    errors=[]
    clips=0
    recent=[]
    for i in range(N,LENGTH):
        target=goal(i,g)
        nominal=net(x,v,target)
        desired=(nominal-3.2*x-.55*v)/MASS
        yhat=0.
        if blocked is None and rules:
            try:
                yhat=sum(k*f(x,v,desired,nominal,h) for (_,f,k),h in zip(rules,states))
                if watch and (abs(yhat)>12 or abs(nominal+yhat+correction)>LIMIT):
                    blocked=i
                    yhat=0.
                    correction=0.
            except ERRORS:
                blocked=i
                correction=0.
        raw=nominal+yhat+correction
        u=min(LIMIT,max(-LIMIT,raw))
        clips+=int(raw!=u)
        x1,v1,state=advance(c,x,v,state,u)
        a=(v1-v)/DT+rng.normal(0,noise)
        measured=u-3.2*x-.55*v-MASS*a
        if blocked is None and rules:
            try:
                for j,(upd,_,_) in enumerate(rules):
                    if upd:states[j]=upd(x,v,a,u,states[j])
            except ERRORS:blocked=i
            recent.append(abs(measured-yhat))
            if watch and len(recent)>=4 and sum(recent[-4:])/4>1.0:blocked=i
        if observer:
            residual=measured-(yhat if blocked is None else 0.)
            queue.append(residual)
            correction=min(12.,max(-12.,.5*correction+.5*queue.pop(0)))
        ref+=DT*min(6.,max(-6.,2.8*(target-ref)))
        errors.append(abs(v1-ref))
        x,v=x1,v1
    windows=[sum(errors[k:k+20])/20 for k in (20,60,100)]
    return dict(ok=bool(max(windows)<.20),mae=sum(errors)/len(errors),
                clips=clips,blocked=blocked,windows=windows)

def main():
    records=load("hybrid")
    out=[]
    for s in SEEDS:
        archive=[tuple(tuple(t) for t in p) for p in records[str(s)]["archive"]]
        terms=tuple(dict.fromkeys(t for p in archive for t,k in p))
        for c in [*schedule(s),*fresh(s)]:
            dataset="new_start" if c.phase=="fresh" else ("locked" if c.phase=="locked" else "stream")
            pack=prefix(c)
            if dataset=="new_start":
                proposal=Evidence(pack[0]).best(terms,archive)
                p=proposal["program"] if proposal and proposal["passed"] else ()
            else:p=records[str(s)]["rows"][c.index]["program"]
            row=dict(dataset=dataset,key=c.key,mechanism="+".join(n for n,k in c.plant),program=p)
            row["baseline"]=test(c,pack,())
            row["blueprint"]=test(c,pack,p)
            if dataset!="new_start":assert row["blueprint"]==records[str(s)]["rows"][c.index]["result"]
            row["watch"]=follow(c,pack,p,False,True)
            row["observer"]=follow(c,pack,(),True,False)
            row["combined"]=follow(c,pack,p,True,True)
            out.append(row)
    summary=[]
    for dataset in ("stream","locked","new_start"):
        rs=[r for r in out if r["dataset"]==dataset]
        for method in ("baseline","blueprint","watch","observer","combined"):
            group=[r[method] for r in rs]
            summary.append(dict(dataset=dataset,mode=method,n=len(group),passed=sum(d["ok"] for d in group),
                 clipped=sum(d["clips"]>0 for d in group),disabled=sum(d.get("blocked") is not None for d in group),
                 mae=round(float(np.mean([d["mae"] for d in group])),4),
                 wins_vs_observer=sum(r[method]["ok"] and not r["observer"]["ok"] for r in rs),
                 losses_vs_observer=sum(not r[method]["ok"] and r["observer"]["ok"] for r in rs)))
    export("feedback",summary)
    with gzip.open(ROOT/"feedback.json.gz","wt") as f:json.dump(out,f,allow_nan=False)
if __name__=="__main__":main()
