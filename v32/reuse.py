"""Exploratory continuation on extra mechanisms. Freeze new discoveries before transfer."""
from .novel import cases,packet,move
import numpy as np
from .study import choose,select,save,explore,challenge,prediction,safe,SEEDS,Fit,GRID
from .metrics import table,groups,scores,forecast
from v31.world import Case,motor,DT,MASS
from .diagnose import replies

def unseen(seed):
    # Test data are defined separately from the 90 exploratory proposal cases.
    rng=np.random.default_rng([32711,seed])
    for i in range(60):
        name=("clutch","slosh","progressive")[i%3]
        single=((name,float(rng.uniform(2.8,5.5))),)
        extra=() if i<30 else (("viscous",float(rng.uniform(.6,2.2))),)
        yield Case(seed,600+i,"transfer",single+extra)

def mixed(c,x,v,h,u):
    # Additional viscous resistance does not change the state recursion here.
    if len(c.plant)==1:return move(c,x,v,h,u)
    return move(Case(c.seed,c.index,c.phase,c.plant[:1]),x,v,h,u-c.plant[1][1]*v)

def test_pack(c):
    if len(c.plant)==1:return packet(c)
    rng=c.rng()
    x,v,g=rng.uniform(-.7,.7),rng.uniform(-.7,.7),rng.choice([-1.,1.])*rng.uniform(1.05,1.55)
    h=(0.,0.,0.)
    rows=[]
    banks={}
    for i in range(96):
        u=motor(c.seed)(x,v,g*(1 if (i//24)%2==0 else -1))
        a,b,h=mixed(c,x,v,h,u)
        acc=(b-v)/DT+rng.normal(0,.025)
        rows.append([x,v,acc,u,u-3.2*x-.55*v-MASS*acc])
        x,v=a,b
    return np.array(rows),(x,v,g,h)

def main():
    outputs={k:replies(k,"-novel") for k in ("4","27")}
    rows=[]
    banks={}
    for s in SEEDS:
        bank=()
        for c in cases(s):
            base=packet(c)
            first=Fit(base[0][:48],32).rank(GRID+bank)
            name,scoreset=explore(first,base[0][:48],*base[0][48,:2],base[1][2],motor(s))
            probe,proposed,calls=choose("hybrid",first,name,scoreset,lambda k:outputs[k][c.key],False)
            pack=packet(c,probe)
            p=select(Fit(pack[0],72).rank(GRID+bank+proposed))
            # Only subsequent episodes see the write, after uninterrupted control.
            result=safe(c,pack,p,force=7,physics=move)
            added=()
            if p and result["ok"] and not result["clips"] and result["residual"]<=.38:
                added=tuple(t for t,k in p if t not in GRID+bank and t in proposed)
            rows.append(dict(key=c.key,seed=s,mode="learn",name=c.plant[0][0],pair=False,bank=bank,
                             calls=calls,p=p,added=added,control=result,forecast=prediction(base,challenge(c,base,move),p)))
            bank+=added
        banks[s]=bank
    pooled=tuple(dict.fromkeys(t for bank in banks.values() for t in bank))
    generic=tuple(f"{op}({z})" for z in ("x","v") for op in ("abs","sign","tanh","sin","cos"))+tuple(
        f"{z}**{k}" for z in ("x","v") for k in (2,3))
    for s in SEEDS:
        bank=banks[s]
        for c in unseen(s):
            pack=test_pack(c)
            task=challenge(c,pack,mixed)
            fit=Fit(pack[0],72)
            for mode,terms in (("local",GRID),("reuse",GRID+bank),("manual",GRID+("abs(v)",)),("shared",GRID+pooled),("generic",GRID+generic)):
                p=select(fit.rank(terms))
                rows.append(dict(key=c.key,seed=s,mode=mode,name=c.plant[0][0],pair=len(c.plant)>1,
                    bank=terms[len(GRID):],calls=[],p=p,added=[],control=safe(c,pack,p,force=7,physics=mixed),
                    forecast=prediction(pack,task,p)))
    save("reuse",rows)
    table("reuse",[dict(**g,**scores([x["control"] for x in group]),**forecast(group),
                   saved=sum(len(x["added"]) for x in group),teacher=sum("27" in x["calls"] for x in group))
                   for g,group in groups(rows,"mode","name","pair")])
if __name__=="__main__":main()
