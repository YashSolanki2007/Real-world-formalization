"""Select an informative drive from observable measurements and predicted disagreement."""
import numpy as np
from v31.world import advance,DT,MASS,goal,motor,prefix
from .diagnose import PROBES
from .model import dyn,clip,ERRORS

def drive(name,j,normal):
    if name=="REST":return 0. if j<16 else normal
    if name=="PASSIVE":return normal
    return clip(normal+{"PUSH":6.,"PULL":-6.,"REVERSE":8. if j<12 else -8.,
                        "SHAKE":8.*(-1)**(j//4)}[name])

def explore(leaders,data,x,v,g,net):
    scores={}
    for name in PROBES:
        runs=[]
        for _,p,*_ in leaders:
            try:
                m=dyn(p)
                z=m.state(data.tolist())
                a,b=x,v
                speeds=[]
                for j in range(24):
                    u=drive(name,j,net(a,b,g))
                    a,b,z=m.step(a,b,z,u)
                    if abs(a)>3.5 or abs(b)>4.:raise ValueError("probe bound")
                    speeds.append(b)
                runs.append(speeds)
            except ERRORS:break
        if runs and len(runs)==len(leaders):
            scores[name]=float(np.mean(np.var(runs,axis=0)))
    return max(scores,key=scores.get) if scores else "PASSIVE",scores

def setup(c):
    # Reproduce V31's prefix, with a separate path for changed controls.
    packet=prefix(c)
    rows=packet[0]
    x,v=rows[48,:2]
    g=packet[1][2]
    return packet,(float(x),float(v),float(g),motor(c.seed))

def intervene(c,packet,name):
    data,(x,v,g,state)=packet
    rng=c.rng()
    x,v=rng.uniform(-.7,.7),rng.uniform(-.7,.7)
    rng.choice([-1.,1.]);rng.uniform(1.05,1.55)
    net=motor(c.seed)
    rows=[]
    state=(0.,0.,0.)
    cost=0.
    tracking=0.
    ref=v
    work=0.
    for i in range(96):
        target=goal(i,g)
        normal=net(x,v,target)
        u=drive(name,i-48,normal) if 48<=i<72 else normal
        cost+=(u-normal)**2*DT
        work+=abs(u*v)*DT
        x1,v1,state=advance(c,x,v,state,u)
        a=(v1-v)/DT+rng.normal(0,.025)
        rows.append((x,v,a,u,u-3.2*x-.55*v-MASS*a))
        ref+=DT*clip(2.8*(target-ref),6.)
        tracking+=abs(v1-ref)
        x,v=x1,v1
    return (np.array(rows),(x,v,g,state)),dict(extra_effort=float(cost),work=float(work),id_mae=float(tracking/96))
