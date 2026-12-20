"""A separate MuJoCo pusher, independent control target and contact dynamics."""
import numpy as np
import mujoco as mj
from .model import MASS,DT,clip,dyn,GRID,Fit
from .study import select,save,SEEDS
from .benchmark import frozen

def make(mass,resistance,gap):
    # Guided single-axis carriage pushes a separate unactuated slider by contact.
    xml=f"""<mujoco>
      <option timestep="0.0025" integrator="RK4" gravity="0 0 0"/>
      <worldbody>
        <body><joint type="slide" axis="1 0 0" stiffness="3.2" damping=".55"/>
          <geom type="box" size=".06 .05 .05" mass="1.6"/></body>
        <body pos="{.12+gap} 0 0"><joint type="slide" axis="1 0 0" frictionloss="{resistance}" damping=".25"/>
          <geom type="box" size=".06 .05 .05" mass="{mass}"/></body>
      </worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)

def advance(m,d,u):
    d.qfrc_applied[0]=u
    mj.mj_step(m,d,nstep=10)

def packet(m):
    d=mj.MjData(m)
    data=[]
    for i in range(96):
        x,v=map(float,(d.qpos[0],d.qvel[0]))
        target=(.7,.2,1.,.35)[i//24]
        u=3.2*x+.55*v+MASS*clip(5*(target-v),6.)
        advance(m,d,u)
        a=(float(d.qvel[0])-v)/DT
        data.append((x,v,a,u,u-3.2*x-.55*v-MASS*a))
    assert abs(d.time-96*DT)<1e-8
    return np.asarray(data),d

def trial(m,packet,p,delay):
    data,src=packet
    d=mj.MjData(m)
    d.qpos[:]=src.qpos
    d.qvel[:]=src.qvel
    d.qacc_warmstart[:]=src.qacc_warmstart
    model=dyn(p)
    h=model.state(data.tolist())
    correction=0.
    pending=[0.]*delay
    start=float(d.qpos[1])
    # A new task, advance the payload 1.2 m and brake. The control inputs
    # include payload position and velocity. Only the pusher is actuated.
    error=[]
    clipped=0
    for i in range(120):
        x,v=map(float,(d.qpos[0],d.qvel[0]))
        pos=float(d.qpos[1])-start
        speed=float(d.qvel[1])
        target=clip(2.5*(1.2-pos),.95)
        desired=clip(5*(target-speed)+2*(speed-v),5.)
        raw=model.inverse(x,v,h,desired,correction)
        u=clip(raw)
        clipped+=int(u!=raw)
        advance(m,d,u)
        a=(float(d.qvel[0])-v)/DT
        residual=u-3.2*x-.55*v-model.mass*a-model.force(x,v,h,u)
        h=model.update(x,v,h,u)
        pending.append(residual)
        correction=clip(.5*correction+.5*pending.pop(0),12.)
        error.append(abs(1.2+start-float(d.qpos[1])))
    speed=abs(float(d.qvel[1]))
    return dict(ok=error[-1]<.05 and speed<.1,error=error[-1],speed=speed,clips=clipped,
                steady_error=float(np.mean(error[-20:])))

def main():
    rows=[]
    for seed in SEEDS:
        terms=frozen(seed)
        rng=np.random.default_rng([32401,seed])
        for i in range(20):
            args=rng.uniform([.45,.45,.003],[2.5,3.,.055])
            m=make(*args)
            pack=packet(m)
            fitter=Fit(pack[0],72)
            for kind,p in (("observer",()),("archive",select(fitter.rank(terms))),("full",select(fitter.rank(GRID)))):
                for delay in (0,3,7):
                    rows.append(dict(seed=seed,i=i,physical=args.tolist(),mode=kind,ms=25*delay,
                          p=p,**trial(m,pack,p,delay)))
    save("mujoco",rows)
    print("MuJoCo",mj.__version__,len(rows))
if __name__=="__main__":main()
