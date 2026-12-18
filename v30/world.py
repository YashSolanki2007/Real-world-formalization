"""Matched hidden plants. No blueprint imports or language-model access."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math
import numpy as np

SEEDS = (17, 29, 43)
STAGES = 6
DT = .025
MASS = 1.6
ROOT = Path("results/v30_h200")
# Apparatus descriptions are public. The force laws and gains below are private to the simulator.
DEVICES = {
    "viscous": "An ordinary oil dashpot on a cart.",
    "quadratic": "A cart moving in a turbulent fluid.",
    "saturate": "A smooth resistance brake with a rapid transition near zero and a plateau at high speed.",
    "belt": "The cart rubs against a moving conveyor. z measures signed belt speed.",
    "deadzone": "A spring with symmetric mechanical slack about the origin.",
    "position": "A viscous brake engages more strongly farther from the center of the track.",
    "pressure": "Fluid brake supplied by a variable pump. z measures positive pressure.",
    "ripple": "A toothed magnetic rail produces alternating periodic force with position.",
    "lag": "A damper reacts to a delayed velocity signal.",
    "soften": "An elastic element that bends toward a limiting force at large extension.",
    "oneway": "A viscous one-way clutch resists forward motion only.",
    "mixed": "A squeeze-film damper on a rail. Its resistance changes with gap and speed.",
}
NAMES = tuple(DEVICES)
KNOWN = NAMES[:2]
MIXES = (("saturate","position"), ("belt","deadzone"), ("pressure","oneway"),
         ("lag","soften"), ("ripple","saturate"), ("mixed","deadzone"))
LIMIT = 32.

@dataclass(frozen=True)
class Trial:
    seed: int
    names: tuple
    index: int
    phase: str = "stream"

    @property
    def key(self):
        ids = "-".join(str(NAMES.index(n)) for n in self.names)
        return f"{self.phase}-{self.seed}-{ids}-{self.index}"

    def rng(self, channel):
        code = ["stream","retained","mixture","old","pilot","drift"].index(self.phase)
        return np.random.default_rng([30031, self.seed, code, self.index, channel,
                                      *(NAMES.index(n) for n in self.names)])

def schedule(seed,phase):
    if phase=="stream":
        rng=np.random.default_rng(30100+seed)
        for i in range(STAGES):
            for j in rng.permutation(len(NAMES)):
                yield Trial(seed,(NAMES[j],),i)
    else:
        groups=MIXES if phase=="mixture" else [(n,) for n in NAMES]
        for i in range(8 if phase!="pilot" else 1):
            for names in groups:
                yield Trial(seed,names,i,phase)

def scale(seed,name,phase,i):
    rng=np.random.default_rng([30001,seed,NAMES.index(name)])
    k=rng.uniform(.88,1.12)
    change=rng.choice([.60,1.46])
    if phase=="old" or phase=="stream" and i<3 or phase=="pilot":
        return k
    if phase=="drift": return k*(2.-change)
    return k*change

def load(name,x,v,z,w):
    if name=="viscous": return 2.8*v
    if name=="quadratic": return 2.5*v*abs(v)
    if name=="saturate": return 3.2*math.tanh(3*v)
    if name=="belt": return 2.7*(v-z)
    if name=="deadzone": return 4.2*math.copysign(max(0.,abs(x)-.35),x)
    if name=="position": return 3.1*v*abs(x)
    if name=="pressure": return 2.4*z*v
    if name=="ripple": return 3.6*math.sin(4*x)
    if name=="lag": return 3.3*w
    if name=="soften": return 6.*x/(1.+abs(x))
    if name=="oneway": return 4.8*max(0.,v)
    if name=="mixed": return 3.5*v*abs(v)/(1.+x*x)
    raise ValueError(name)

def forces(c):
    return tuple((n,scale(c.seed,n,c.phase,c.index)) for n in c.names)

def transition(x,v,z,w,u,plant):
    extra=sum(g*load(n,x,v,z,w) for n,g in plant)
    a=(u-3.2*x-.55*v-extra)/MASS
    after=v+DT*a
    return x+DT*(v+after)*.5,after

@lru_cache(None)
def motor(seed):
    with np.load(ROOT/"inputs/motors.npz",allow_pickle=False) as f:
        mat,bias,head=[f[f"spring-{seed}_{k}"] for k in ("w","b","head")]
    def action(x,v,goal):
        f=np.array([x,v,goal])
        h=np.tanh(f@mat+bias)
        return min(LIMIT,max(-LIMIT,float(head[0,0]+f@head[1:4,0]+h@head[4:,0])))
    return action

@lru_cache(4096)
def evidence(c,round_id):
    """Observed single-step resets on a test fixture. Round 2 adds new independent points."""
    packets=[]
    for part in range(1,round_id+1):
        rng=c.rng(part)
        n=24
        x,v,z,w=rng.uniform(-1,1,(4,n))
        x*=1.55; v*=1.9; w*=1.9
        if "pressure" in c.names: z=1.+.85*z
        goal=rng.uniform(-1.4,1.4,n)
        u=np.array([motor(c.seed)(a,b,g) for a,b,g in zip(x,v,goal)])
        # Measurement noise corresponds to about 0.03 N of force-equivalent noise.
        nxt=np.array([transition(*args,forces(c))[1] for args in zip(x,v,z,w,u)])
        measured=nxt+rng.normal(0,.00047,n)
        y=u-3.2*x-.55*v-MASS*(measured-v)/DT
        packets.append(np.stack([x,v,z,w,y],axis=1))
    mat=np.stack(packets)
    return tuple(mat[:,i:j,:].reshape(-1,5) for i,j in ((0,12),(12,18),(18,24)))

@lru_cache(8192)
def start(c):
    rng=c.rng(90)
    x=rng.uniform(-.85,.85)
    goal=rng.choice([-1.,1.])*rng.uniform(.88,1.45)
    v=goal*rng.uniform(.5,1.1)
    return (x,v,goal,float(rng.uniform(-math.pi,math.pi)))

def rollout(c,compensate,oracle=False,trace=False):
    """Closed loop. The teacher cannot read these outcomes until the trial ends."""
    x,v,goal,phase=start(c)
    h=[v]*4
    ref=v
    errors=[]; prediction=[]; clips=0; trajectory=[]
    plant=forces(c)
    net=motor(c.seed)
    for i in range(80):
        target=goal if i<40 else -goal
        z=.79*math.sin(.102*i+phase)+(1. if "pressure" in c.names else 0.)
        w=h[i]
        extra=compensate(x,v,z,w)
        if oracle: extra=sum(g*load(n,x,v,z,w) for n,g in plant)
        raw=net(x,v,target)+extra
        u=min(LIMIT,max(-LIMIT,raw))
        clips+=int(raw!=u)
        x1,v1=transition(x,v,z,w,u,plant)
        ref+=DT*min(6.,max(-6.,2.8*(target-ref)))
        errors.append(abs(v1-ref))
        inferred=u-3.2*x-.55*v-MASS*(v1-v)/DT
        prediction.append(abs(inferred-extra))
        if trace: trajectory.append([i,x,v,z,w,u,ref,v1,inferred,extra])
        h.append(v)
        x,v=x1,v1
    assert all(math.isfinite(err) for err in errors)
    windows=[sum(errors[k:k+20])/20 for k in (20,60)]
    return dict(success=bool(max(windows)<.20),mae=sum(errors)/80,
                endpoint=max(windows),residual=sum(prediction)/80,clips=clips,
                **({"trajectory":trajectory} if trace else {}))
