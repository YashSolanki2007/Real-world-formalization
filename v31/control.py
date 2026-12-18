"""Closed-loop controller and verifier. Only the simulator sees the hidden plant."""
from collections import defaultdict
from .program import ERRORS,feature,series
from .world import DT, MASS, LIMIT, N, LENGTH, goal, motor, advance

def aggregate(book):
    # A prior with no device information. Average stored forces including
    # independently versioned coefficients. Does not depend on this deployment.
    weights=defaultdict(float)
    for p in book:
        for t,g in p:weights[t]+=g/len(book)
    return tuple(weights.items())

def rollout(c,packet,program,blind=False):
    data,(x,v,g,state)=packet
    if blind:
        rng=c.rng()
        x,v,g=rng.uniform(-.7,.7),rng.uniform(-.7,.7),rng.choice([-1.,1.])*rng.uniform(1.05,1.55)
        state=(0.,0.,0.)
    net=motor(c.seed)
    states=[]
    rules=[]
    for term,k in program:
        upd,out=feature(term)
        states.append(series(term,data[:,:4].tolist())[1] if upd and not blind else 0.)
        rules.append((upd,out,k))
    ref=v
    clips=0
    errs=[]
    force_err=[]
    for i in range(0 if blind else N,LENGTH):
        target=goal(i,g)
        nominal=net(x,v,target)
        desired=(nominal-3.2*x-.55*v)/MASS
        # Acceleration features use desired acceleration for inverse dynamics.
        # Direction gates use nominal drive. The actual drive updates history.
        extra=sum(k*f(x,v,desired,nominal,h) for (_,f,k),h in zip(rules,states))
        raw=nominal+extra
        u=min(LIMIT,max(-LIMIT,raw))
        clips+=int(raw!=u)
        x1,v1,state=advance(c,x,v,state,u)
        a=(v1-v)/DT
        for j,(upd,_,_) in enumerate(rules):
            if upd:states[j]=upd(x,v,a,u,states[j])
        ref+=DT*min(6.,max(-6.,2.8*(target-ref)))
        if i>=N:
            errs.append(abs(v1-ref))
            force_err.append(abs(u-3.2*x-.55*v-MASS*a-extra))
        x,v=x1,v1
    windows=[sum(errs[i:i+20])/20 for i in (20,60,100)]
    return dict(ok=bool(max(windows)<.20),windows=windows,mae=sum(errs)/len(errs),
                clips=clips,force=sum(force_err)/len(force_err),invalid=False)

def test(c,packet,program,blind=False):
    try:return rollout(c,packet,program,blind)
    except ERRORS:return dict(ok=False,windows=[],mae=None,force=None,clips=0,invalid=True)
