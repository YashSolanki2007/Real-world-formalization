"""Tests on three extra loads, and ablations of supplied numerical knowledge."""
from collections import Counter
import numpy as np
from v31.program import GRID as OLD
from .novel import cases,packet,move
from v31.world import motor
from .benchmark import frozen
from .study import SEEDS, Fit, GRID, save, load, fresh, prefix, select, schedule, safe, choose, challenge, explore, prediction
from .diagnose import replies

def novel(seed,models):
    out=[]
    stored=frozen(seed)
    for c in cases(seed):
        base=packet(c)
        initial=Fit(base[0][:48],32).rank(GRID)
        test,scores=explore(initial,base[0][:48],*base[0][48,:2],base[1][2],motor(seed))
        task=challenge(c,base,move)
        for mode in ("observer","archive","passive","active","hybrid","teacher","teacher_terms"):
            name,extra,calls=choose(mode,initial,test,scores,lambda k:models[k][c.key],False)
            if mode in ("observer","archive"):name="PASSIVE"
            if mode=="teacher_terms":
                calls=["27"]
                name,extra="PASSIVE",models["27"][c.key][1]
            pack=packet(c,name)
            terms=stored if mode=="archive" else GRID+extra
            p=select(Fit(pack[0],72).rank(terms)) if mode!="observer" else ()
            # Same evaluation start and commands for every identification strategy.
            score=safe(c,base,p,force=7,physics=move)
            out.append(dict(key=c.key,name=c.plant[0][0],mode=mode,probe=name,calls=calls,program=p,
                   used_extra=any(t not in GRID and t in extra for t,k in p),
                   forecast=prediction(base,task,p),control=score))
    return out

def ablate(seed):
    from .model import GRID
    out=[]
    frozen_terms=frozen(seed)
    for c in fresh(seed):
        pack=prefix(c)
        f=Fit(pack[0],72)
        task=challenge(c,pack)
        for name,terms in (("v31_grid",OLD),("v32_grid",GRID),("archive",frozen_terms),
                           ("no_thermal",tuple(t for t in GRID if "u*u" not in t))):
            p=select(f.rank(terms))
            r=dict(key=c.key,mode=name,thermal=any(n=="heat" for n,k in c.plant),
                 program=p,forecast=prediction(pack,task,p),control=safe(c,pack,p,force=7))
            if name=="archive":r["mpc"]=safe(c,pack,p,force=7,mpc=True)
            out.append(r)
    return out

def snapshots(seed):
    data=load("stream-"+str(seed))["rows"]["hybrid"]
    locked=[(c,prefix(c)) for c in schedule(seed) if c.phase=="locked"]
    out=[]
    for cutoff in (0,10,30,50,70,80):
        terms=tuple(dict.fromkeys(t for r in data[:cutoff] if r["save"] for t,k in r["program"]))
        for c,pack in locked:
            fit=Fit(pack[0],72)
            p=select(fit.rank(terms))
            trial=safe(c,pack,p,force=3)
            if cutoff==80:assert data[c.index]["control"]==trial
            out.append(dict(key=c.key,cutoff=cutoff,pair=len(c.plant)==2,terms=len(terms),
                  control=trial,pure=safe(c,pack,p,feedback=False),forecast=prediction(pack,challenge(c,pack),p)))
    return out

if __name__=="__main__":
    import sys
    if "novel" in sys.argv:
        models={k:replies(k,"-novel") for k in ("4","27")}
        save("novel",[r for s in SEEDS for r in novel(s,models)])
    else:
        save("snapshots",[r for s in SEEDS for r in snapshots(s)])
        save("ablation",[r for s in SEEDS for r in ablate(s)])
