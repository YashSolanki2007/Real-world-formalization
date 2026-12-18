"""Separate, simulated transfer diagnostics. Only expressions transfer. Coefficients are reidentified."""
import json,sys
from functools import lru_cache
import numpy as np
from v28.plant import Motor,draw,NOMINAL,arm_terms,evolve,requested,SensorBasis
from .control import motor,predict,stats
from .design import SEEDS,ATOMS,feature
from .evaluate import ROOT
from .runtime import ok
from .subsets import lib

def transfer(terms,vel,y):
    # Rebind signed speed features to a unit-scaled torque/force port.
    trials=(vel,vel*0,vel*0,vel*0,vel*0,vel*0,vel*0)
    options=[]
    for t in terms:
        if not (t.startswith("V") or t=="NV0"): continue
        x=feature(t,trials)
        k=float(x[:12]@y[:12]/(x[:12]@x[:12]))
        loss=x*k-y
        if 0<k<25: options.append((float(loss[:12]@loss[:12]),t,k,loss))
    if not options: return ()
    _,t,k,loss=min(options,key=lambda opt:opt[0])
    return ((t,k),) if ok(loss) else ()

def arm_calibration(c,rng):
    v=[]; residual=[]
    for _ in range(12):
        q=rng.uniform(-.9,.9,2); w=rng.uniform(-2.,2.,2)
        u=rng.uniform(-3,3,2)
        m,b=arm_terms(q,w,c.physics)
        # Fixture exposes instantaneous acceleration and commanded torque.
        acc=np.linalg.solve(m,u-b)
        mat,base=arm_terms(q,w,NOMINAL["arm"])
        r=u-mat@acc-base
        v.extend(w); residual.extend(r)
    return np.array(v),np.array(residual)+rng.normal(0,.035,24)

@lru_cache(None)
def arm(seed,index,mode,prg,oracle):
    c=draw("arm",seed,index,cohort=29,profile=mode)
    m=arm_motor()
    q=np.array(c.q); v=np.array(c.v)
    err=[];actions=[];clips=0
    for tick in range(40):
        # Use explicit reductions on macOS to avoid BLAS floating-point status warnings.
        f=SensorBasis("arm")(c,q,v)
        key="arm-"+str(seed)
        h=np.tanh(np.einsum("i,ij->j",f,m.data[key+"_w"])+m.data[key+"_b"])
        base=np.clip(np.einsum("i,ij->j",np.r_[1.,f,h],m.data[key+"_head"]),-52.,52.)
        assert np.isfinite(base).all()
        if oracle:
            mat,bias=arm_terms(q,v,c.physics)
            u=mat@requested(c,v)+bias
        else: u=base+predict(prg,(v,0,0,0,0,0,0))
        clips+=int(np.max(abs(u))>52.)
        u=np.clip(u,-52.,52.)
        q,v=evolve(c,c.physics,q,v,tick*.025,u)
        actions.append(float(max(abs(u))))
        err.append(float(np.mean(abs(v-c.goal))))
    return stats(err,clips,actions)

@lru_cache(None)
def arm_motor():
    return Motor(ROOT.parent/"v28_h200"/"stable-motors.npz")

@lru_cache(None)
def push(seed,params,prg,oracle):
    # Unilateral, inelastic one-dimensional impact between a driven carriage and a free slider.
    k,goal,gap,drag=params
    net=motor("spring",seed)
    x=0.; v=.45; pos=gap; speed=0.; errors=[]; act=[]; clips=0; contact=0
    for i in range(80):
        base=net(x,v,goal)
        touching=pos-x<1.e-7
        load=k*speed*(abs(speed) if drag else 1.)
        correction=load if oracle else predict(prg,(speed,0.,0.,0.,0.,0.,0.))
        u=base+(correction if touching else 0.)
        clips+=int(abs(u)>32.)
        u=float(np.clip(u,-32.,32.))
        act.append(u)
        v+=.025*(u-3.2*x-.55*v)/1.6
        speed-=.025*load/.55
        x+=.025*v; pos+=.025*speed
        if x>=pos:
            contact+=1
            pos=x=(1.6*x+.55*pos)/2.15
            if v>speed: speed=v=(1.6*v+.55*speed)/2.15
        errors.append(abs(speed-goal))
    return dict(stats(errors,clips,act),contact_ticks=contact)

def run(modes):
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(202929+seed)
        libraries={mode:lib(mode,seed) for mode in modes}
        for task in ("damping","payload","push"):
            for i in range(20):
                if task=="push":
                    params=(rng.uniform(1.3,3.5),rng.uniform(.8,1.2),rng.uniform(.02,.065),bool(i%2))
                    vel=rng.uniform(-1.7,1.7,24)
                    y=params[0]*vel*(abs(vel) if params[3] else 1.)+rng.normal(0,.035,24)
                    def sim(p,oracle): return push(seed,params,p,oracle)
                else:
                    c=draw("arm",seed,i,cohort=29,profile=task)
                    vel,y=arm_calibration(c,rng)
                    def sim(p,oracle): return arm(seed,i,task,p,oracle)
                for m,atoms in dict(baseline=(),**libraries,all=ATOMS,ideal=()).items():
                    p=transfer(atoms,vel,y)
                    rows.append(dict(task=task,seed=seed,index=i,method=m,program=p,**sim(p,m=="ideal")))
    (ROOT/"bridge.json").write_text(json.dumps(rows,indent=1))
    for task in ("damping","payload","push"):
        for m in ("baseline",*modes,"all","ideal"):
            group=[x for x in rows if x["task"]==task and x["method"]==m]
            print(task,m,sum(x["success"] for x in group),sum(bool(x["program"]) for x in group),round(np.mean([x["mae"] for x in group]),3))
if __name__=="__main__": run(sys.argv[1:])
