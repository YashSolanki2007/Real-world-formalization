"""Independent delay channels, matched post-prefix starts, and forecasts."""
import time
from functools import lru_cache
import numpy as np
from v31.feedback import fresh
from v31.world import prefix,SEEDS
from .control import safe,oracle
from .model import Fit,GRID
from .study import save,load,select,challenge,prediction
from .probes import explore,intervene,setup

def frozen(seed,mode="hybrid",cutoff=80):
    rows=load("stream-"+str(seed))["rows"][mode][:cutoff]
    return tuple(dict.fromkeys(t for r in rows if r["save"] for t,k in r["program"]))

def evaluate(seed):
    out=[]
    library=frozen(seed)
    for c in fresh(seed):
        pack,state=setup(c)
        initial=Fit(pack[0][:48],32).rank(GRID)
        name,_=explore(initial,pack[0][:48],*state)
        experiment,cost=intervene(c,pack,name)
        fitter=Fit(pack[0],72)
        stored=select(fitter.rank(library))
        fitted=select(fitter.rank(GRID))
        active=select(Fit(experiment[0],72).rank(GRID))
        programs=dict(observer=(),archive=stored,fit=fitted,active=active,oracle=oracle(c))
        task=challenge(c,pack)
        preds={key:prediction(pack,task,p) for key,p in programs.items()}
        preds["extrap"]=prediction(pack,task,(),True)
        assert max(preds["oracle"])<1.e-8
        trials=[]
        cache={}
        def attempt(channel,delay,strategy,p,**params):
            key=(p,tuple(params.items()))
            if key not in cache:cache[key]=safe(c,pack,p,**params)
            trials.append(dict(channel=channel,ms=25*delay,method=strategy,**cache[key]))
        for delay in (0,1,3,7):
            for method,p in programs.items():
                attempt("force",delay,method,p,force=delay)
            attempt("force",delay,"extrap",(),force=delay,extrap=True)
            attempt("force",delay,"nominal_mpc",(),force=delay,mpc=True)
            attempt("force",delay,"model_mpc",fitted,force=delay,mpc=True)
        for delay in (0,3,7):
            for channel in ("sensor","act"):
                for method,p in programs.items():
                    if method!="active":attempt(channel,delay,method,p,**{channel:delay})
        # Simulated arrival delay of an already verified correction, with the
        # observer running during the wait. Does not measure GPU latency.
        for delay in (0,3,7,20,40,120):
            attempt("update",delay,"fit",fitted,force=3,wait=delay)
        out.append(dict(key=c.key,seed=seed,names=[n for n,k in c.plant],programs=programs,
                   probe=name,cost=cost,predictions=preds,trials=trials))
    return out

if __name__=="__main__":
    for s in SEEDS:
        t=time.perf_counter()
        vals=evaluate(s)
        print(s,len(vals),time.perf_counter()-t,flush=True)
        save("fresh-"+str(s),vals)
