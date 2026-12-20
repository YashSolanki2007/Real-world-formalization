"""Timestamped residuals, state propagation, inverse control and finite-horizon search."""
import numpy as np
from v31.world import advance,motor,goal,N,LENGTH,MASS,DT
from .model import clip,dyn,ERRORS

def reference(v,target):
    return v+DT*clip(2.8*(target-v),6.)

def plan(m,state,ref,bias,i,g,center):
    # Receding horizon, six steps, five constant-command sequences.
    best=(float("inf"),center)
    for du in (-4.,-2.,0.,2.,4.):
        u=clip(center+du)
        z=state
        r=ref
        cost=0.0005*du**2
        for j in range(6):
            r=reference(r,goal(i+j,g))
            z=m.step(*z,u,bias)
            cost+=(z[1]-r)**2
        best=min(best,(cost,u))
    return best[1]

def run(c,packet,p=(),force=0,sensor=0,act=0,wait=0,mpc=False,
        feedback=True,blind=False,extrap=False,physics=advance,trace=False,alternative=False,guard=False,command=goal):
    # Delays start after identification. With sensor delay also delay the residual channel.
    data,(x,v,g,real)=packet
    if blind:
        x,v=map(float,data[0,:2])
        real=(0.,0.,0.)
    ref=v
    net=motor(c.seed)
    model=dyn(p)
    h=model.state(() if blind else data.tolist())
    rng=np.random.default_rng([31101,c.seed,c.index])
    cmd=[]
    hist=[]
    recent=[]
    correction=prev=0.
    errors=[]
    clips=0
    log=[]
    disabled=None
    fallback=0.
    force_err=[]
    for i in range(0 if blind else N,LENGTH):
        j=len(cmd)
        hist.append((x,v,h))
        k=max(0,j-sensor)
        z=hist[k]
        active=j>=wait and disabled is None
        m=model if active else dyn(())
        bias=correction if feedback else 0.
        if extrap:bias=clip(bias+force*clip(correction-prev,1.),12.)
        if active and j==wait and wait:bias=0.
        # Advance from the last available measurement to the expected actuation time.
        if not active:z=(z[0],z[1],())
        for idx in range(k,j+act):
            u=cmd[idx-act] if idx>=act else 0.
            z=m.step(*z,u,bias)
        a,b,state=z
        target=command(i+act,g)
        nominal=net(a,b,target) if not alternative else 3.2*a+.55*b+MASS*clip(3.6*(target-b),5.)
        accel=(nominal-3.2*a-.55*b)/MASS
        raw=m.inverse(a,b,state,accel,bias) if active and p else nominal+bias
        if guard and active and (abs(raw)>32 or abs(raw-nominal)>12):
            disabled=j
            active=False
            correction=fallback
            raw=nominal+fallback
        if mpc:
            r=ref
            for ii in range(i,i+act):r=reference(r,goal(ii,g))
            raw=plan(m,z,r,bias,i+act,g,raw)
        clips+=int(abs(raw)>32.)
        cmd.append(clip(raw))
        u=cmd[j-act] if j>=act else 0.
        x1,v1,real=physics(c,x,v,real,u)
        acc=(v1-v)/DT+rng.normal(0,.025)
        y=u-3.2*x-.55*v-MASS*acc
        residual=y-model.force(x,v,h,u)-(model.mass-MASS)*acc
        # Delayed residuals cannot affect controls before arrival. The delayed
        # state loop consumes only h[k], never the current unavailable history.
        recent.append((y,residual))
        q=j-max(force,sensor)
        obs=recent[q][int(active)] if q>=0 else 0.
        if guard:fallback=clip(.5*fallback+.5*(recent[q][0] if q>=0 else 0.),12.)
        prev,correction=correction,clip(.5*(0. if active and j==wait and wait else correction)+.5*obs,12.)
        h=model.update(x,v,h,u)
        ref=reference(ref,command(i,g))
        if i>=N:
            errors.append(abs(v1-ref))
            force_err.append(abs(residual))
        if trace:log.append([float(u),float(v1),float(ref),float(bias)])
        x,v=x1,v1
    windows=[float(sum(errors[j:j+20])/20) for j in (20,60,100)]
    return dict(ok=max(windows)<.2,windows=windows,mae=float(sum(errors)/len(errors)),clips=clips,
                residual=float(np.mean(force_err)),invalid=False,**({"disabled":disabled} if guard else {}),**({"trace":log} if trace else {}))

def safe(*args,**kwargs):
    try:return run(*args,**kwargs)
    except ERRORS:return dict(ok=False,invalid=True,mae=None,clips=0,residual=None)

def oracle(c):
    # For evaluation only. The candidate library never receives this dictionary.
    laws=dict(payload="a",wet="v/(.32+v*v)",surface="(1+.75*tanh(5*x))*tanh(6*v)",
           heat="h=min(2,.965*h+.00085*u*u);h*tanh(.65*u)",
           play="h=min(v+.52,max(v-.52,h));v-h",deform="h=.91*h+.09*x;h",rail="sin(3.7*x)")
    return tuple((laws[n],k) for n,k in c.plant)
