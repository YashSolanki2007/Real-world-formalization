"""Exploratory control for mistakes in greedy composition. No simulator calls in search."""
import json
import time
from itertools import combinations
from functools import lru_cache
from collections import defaultdict
import numpy as np
from .design import cases,SEEDS,unit,ATOMS
from .runtime import data,INDEX,check,roll,search
from .evaluate import ROOT

@lru_cache(None)
def indices(n,k):
    return np.array(list(combinations(range(n),k)),dtype=int)

def best(c,atoms):
    a,y=data(c)
    idx=[]; seen=set()
    for t in atoms:
        i=INDEX[t]; v=a[:12,i]
        if not np.any(v): continue
        key=tuple(v.round(7))
        if key not in seen: idx.append(i); seen.add(key)
    if not idx: return ()
    mat=a[:12,idx]
    gram=mat.T@mat
    rhs=mat.T@y[:12]
    for k in range(1,min(len(idx),3)+1):
        j=indices(len(idx),k)
        system=gram[j[:,:,None],j[:,None,:]]+1.e-9*np.eye(k)
        b=rhs[j]
        sol=np.linalg.solve(system,b[...,None])[...,0]
        err=y[:12]@y[:12]-np.sum(sol*b,axis=1)
        err[np.any((sol<=0)|(sol>=25.),axis=1)]=np.inf
        pick=int(np.argmin(err))
        if err[pick]<12*.10**2:
            # Choose on calibration only. The two independent checks may reject that choice.
            return check(c,tuple(ATOMS[idx[i]] for i in j[pick]))
    return ()

def lib(mode,seed):
    result=json.loads((ROOT/f"{mode}-3B-summary.json").read_text())
    return tuple(e["term"] for e in result["libraries"][str(seed)].get("J",[]) if e["unit"]=="N")

def run(modes):
    results={}
    for mode in modes:
        rows=[]
        for seed in SEEDS:
            terms=ATOMS if mode=="all" else lib(mode,seed)
            for c in cases(seed,"offline"):
                start=time.perf_counter()
                p=best(c,terms)
                elapsed=time.perf_counter()-start
                greedy=search(c,tuple(terms))
                rows.append(dict(key=c.key,effect="+".join(c.names),terms=p,seconds=elapsed,
                                 success=roll(c,p)["success"],greedy=roll(c,greedy)["success"],
                                 rejected=not bool(p),clips=roll(c,p)["clips"]))
        results[mode]=rows
        print(mode,len(rows),sum(x["greedy"] for x in rows),sum(x["success"] for x in rows),
              sum(x["rejected"] for x in rows),np.median([x["seconds"] for x in rows]),flush=True)
        (ROOT/("subsets-"+mode+".json")).write_text(json.dumps(rows,indent=1))
if __name__=="__main__":
    import sys
    run(sys.argv[1:])
