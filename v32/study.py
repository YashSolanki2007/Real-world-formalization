"""Paired stream and locked transfer tests."""
import json,gzip,hashlib,time
from collections import Counter
import numpy as np
from v31.world import SEEDS,schedule,prefix,advance,DT
from v31.feedback import fresh
from v31.control import aggregate
from .model import Fit,GRID,forecast,ERRORS,clip
from .control import safe,oracle
from .diagnose import ROOT,replies
from .probes import explore,setup,intervene

MODES=("passive","fixed","active","small","hybrid","teacher","reset")
HORIZONS=(1,4,10,20,40)

def challenge(c,packet,step=advance):
    # Every fitted program gets the identical state and planned control sequence.
    # No measurements are used after the prediction starts.
    data,(x,v,g,state)=packet
    rng=np.random.default_rng([32003,c.seed,c.index])
    u=np.repeat(rng.uniform(-11,11,5),8)
    vs=[]
    for force in u:
        x,v,state=step(c,x,v,state,force)
        vs.append(v)
    return u,np.array(vs)

def prediction(packet,task,p,extrap=False):
    u,true=task
    data,(x,v,*_)=packet
    try:
        if extrap:
            vs=v+np.arange(1,len(u)+1)*DT*float(np.mean(data[-4:,2]))
        else:vs=forecast(p,data,(x,v),u)
        return [float(abs(vs[i-1]-true[i-1])) for i in HORIZONS]
    except ERRORS:return [None]*len(HORIZONS)

def choose(mode,initial,probe,scores,query,locked):
    if locked:return "PASSIVE",(),[]
    if mode=="fixed":return "REVERSE",(),[]
    if mode=="passive":return "PASSIVE",(),[]
    # A broad initial prediction error triggers a second opinion. No future
    # information, mechanism or task outcomes are passed to the language model.
    tests=[]
    if mode=="teacher":tests=["27"]
    elif mode in ("small","hybrid") and initial[0][0]>.115:
        tests=["4"]
        if mode=="hybrid" and initial[0][0]>.23:tests.append("27")
    terms=()
    for k in tests:
        word,adds=query(k)
        if word in scores:probe=word
        terms+=adds
    return probe,terms,tests

def select(best,threshold=.32):
    if not best or best[0][0]>threshold:return ()
    return best[0][1]

def identify(fitter,available,stored,additional,locked):
    # Old terms may be paired in new ways, even when discovery is disabled.
    reuse=fitter.rank(stored)
    if locked or select(reuse,.165):return reuse,"archive"
    return fitter.rank(available+additional+stored),"fit"

def stream(seed,modes,outputs):
    books={m:[] for m in modes}
    results={m:[] for m in modes}
    for c in schedule(seed):
        locked=c.phase=="locked"
        packet,state=setup(c)
        task=challenge(c,packet)
        initial=Fit(packet[0][:48],32).rank(GRID)
        probe,scores=explore(initial,packet[0][:48],*state) if not locked else ("PASSIVE",{})
        packets={}
        ranks={}
        for m in modes:
            book=books[m]
            stored=tuple(dict.fromkeys(t for p in book for t,k in p))
            name,proposed,calls=choose(m,initial,probe,scores,lambda k:outputs[k][c.key],locked)
            if name not in packets:
                pack,cost=intervene(c,packet,name)
                packets[name]=(pack,cost,Fit(pack[0],72))
            pack,cost,fitter=packets[name]
            key=(name,stored,proposed)
            if key not in ranks:ranks[key]=identify(fitter,GRID,stored,proposed,locked)
            leaders,source=ranks[key]
            p=select(leaders)
            perf=safe(c,pack,p,force=3)
            pure=safe(c,pack,p,feedback=False)
            save=bool(not locked and m!="reset" and p and p not in book and
                      perf["ok"] and not perf["clips"] and perf["residual"]<.38)
            row=dict(key=c.key,seed=seed,i=c.index,phase=c.phase,names=[n for n,k in c.plant],
                     probe=name,scores=scores,proposals=proposed,calls=calls,cost=cost,source=source,
                     used_lm_term=any(t in proposed and t not in GRID+stored for t,k in p),
                     uncertainty=initial[0][0],program=p,best=leaders[:2],save=save,
                     versions=len(book),terms=len(stored),control=perf,pure=pure,
                     forecast=prediction(packet,task,p),nominal=prediction(packet,task,()))
            if locked:
                row["blind"]=safe(c,packet,aggregate(book),blind=True,feedback=False)
                row["base"]=safe(c,packet,(),blind=True,feedback=False)
                row["observer"]=safe(c,packet,(),force=3)
                row["unlocked_search"]=safe(c,packet,select(fitter.rank(GRID)),force=3)
            if save:book.append(p)
            results[m].append(row)
    return results,books

def save(name,data):
    with gzip.open(ROOT/(name+".json.gz"),"wt") as f:json.dump(data,f,separators=(",",":"),allow_nan=False)
def load(name):
    with gzip.open(ROOT/(name+".json.gz")) as f:return json.load(f)
def main():
    outputs={s:replies(s) for s in ("4","27")}
    for seed in SEEDS:
        rows,books=stream(seed,MODES,outputs)
        save("stream-"+str(seed),dict(rows=rows,books=books))
        for m,rs in rows.items():
            print(seed,m,sum(r["control"]["ok"] for r in rs[:80]),len(books[m]),Counter(x for r in rs for x in r["calls"]),flush=True)
if __name__=="__main__":main()
