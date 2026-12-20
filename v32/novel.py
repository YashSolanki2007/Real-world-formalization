"""Additional mechanisms outside the 70-term basis. Scored separately."""
import math,json,sys
import numpy as np
from v31.world import Case,DT,MASS,SEEDS,motor,goal
from .diagnose import diagnostics,ROOT
from .model import clip

def cases(seed):
    rng=np.random.default_rng([32017,seed])
    for i in range(30):
        n=("clutch","slosh","progressive")[i%3]
        yield Case(seed,400+i,"novel",((n,float(rng.uniform(2.8,5.5))),))

def move(c,x,v,h,u):
    (n,k),=c.plant
    s1,s2,_=h
    if n=="clutch":f=k*max(0.,v)
    if n=="slosh":f=k*(v-s2)
    if n=="progressive":f=k*x**3
    a=(u-3.2*x-.55*v-f)/MASS
    w=v+DT*a
    return x+DT*(v+w)/2,w,(.76*s1+.24*v,.88*s2+.12*s1,0.)

def packet(c,probe="PASSIVE"):
    from .probes import drive
    rng=c.rng()
    x,v,g=rng.uniform(-.7,.7),rng.uniform(-.7,.7),rng.choice([-1.,1.])*rng.uniform(1.05,1.55)
    h=(0.,0.,0.)
    rows=[]
    for i in range(96):
        u=motor(c.seed)(x,v,goal(i,g))
        if 48<=i<72:u=drive(probe,i-48,u)
        a,b,h=move(c,x,v,h,u)
        acc=(b-v)/DT+rng.normal(0,.025)
        rows.append([x,v,acc,u,u-3.2*x-.55*v-MASS*acc])
        x,v=a,b
    return np.array(rows),(x,v,g,h)

def prompts():
    return {c.key:diagnostics(packet(c)[0][:48]) for s in SEEDS for c in cases(s)}
if __name__=="__main__":
    (ROOT/"messages-novel.json").write_text(json.dumps(prompts(),separators=(",",":")))
