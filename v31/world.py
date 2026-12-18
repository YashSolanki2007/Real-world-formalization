"""Hidden plants, chronological stream, and common trajectory prefixes."""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np
from pathlib import Path
from v30.world import SEEDS, motor, MASS, DT, LIMIT

ROOT=Path("results/v31_h200")
N=96
LENGTH=216
NAMES=("surface","payload","wet","heat","play","deform","rail")
GAINS=(2.3,1.5,3.5,3.4,4.6,5.4,3.5)
PHASES=("first","shift","pairs","new","return","locked")
@dataclass(frozen=True)
class Case:
    seed:int
    index:int
    phase:str
    plant:tuple
    @property
    def key(self): return f"{self.seed}-{self.index:03}"
    def rng(self): return np.random.default_rng([31004,self.seed,self.index])

def schedule(seed):
    rng=np.random.default_rng([31001,seed])
    initial=rng.uniform(.85,1.15,7)
    shifted=initial*rng.choice([.64,1.43],7)
    i=0
    def phase(name,groups,gains):
        nonlocal i
        for j in rng.permutation(len(groups)):
            c=Case(seed,i,name,tuple((NAMES[k],float(GAINS[k]*gains[k])) for k in groups[j]))
            i+=1
            yield c
    single=[(k,) for k in range(5)]
    yield from phase("first",single*2,initial)
    yield from phase("shift",single*4,shifted)
    yield from phase("pairs",list(combinations(range(5),2))*2,shifted)
    yield from phase("new",[(5,),(6,)]*10,initial)
    yield from phase("return",single*2,initial)
    # Only new pairings here. Include earlier single mechanisms as retention tests.
    yield from phase("locked",[(a,b) for a in range(5) for b in (5,6)]+single*2,initial)

def advance(c,x,v,state,u):
    temp,play,deform=state
    mass=MASS
    force=u-3.2*x-.55*v
    for name,k in c.plant:
        if name=="payload": mass+=k
        elif name=="surface": force-=k*(1+.75*math.tanh(5*x))*math.tanh(6*v)
        elif name=="wet": force-=k*v/(.32+v*v)
        elif name=="heat": force-=k*temp*math.tanh(.65*u)
        elif name=="play": force-=k*(v-play)
        elif name=="deform": force-=k*deform
        elif name=="rail": force-=k*math.sin(3.7*x)
        else: raise ValueError(name)
    v1=v+DT*force/mass
    # Bounded thermal index, a play operator, and a relaxing displacement.
    return x+DT*(v+v1)/2,v1,(min(2.,.965*temp+.00085*u*u),
                             min(v+.52,max(v-.52,play)),.91*deform+.09*x)

def goal(i,g):
    # Reversals expose both signs of motion and the effect of past commands.
    return g*(1 if (i//24)%2==0 else -1) if i<N else g*(-1 if ((i-N)//40)%2==0 else 1)

def prefix(c):
    rng=c.rng()
    x,v,g=rng.uniform(-.7,.7),rng.uniform(-.7,.7),rng.choice([-1.,1.])*rng.uniform(1.05,1.55)
    net=motor(c.seed)
    state=(0.,0.,0.)
    data=[]
    for i in range(N):
        u=net(x,v,goal(i,g))
        x1,v1,state=advance(c,x,v,state,u)
        a=(v1-v)/DT+rng.normal(0,.025)
        y=u-3.2*x-.55*v-MASS*a
        data.append((x,v,a,u,y))
        x,v=x1,v1
    return np.array(data), (x,v,g,state)

def observe(data):
    # Only sensors enter the message. No seed, phase, device ID or test trajectory.
    system="""You are inferring an unknown opposing force y in newtons on a cart from noisy measurements at 40 Hz. Propose up to four alternative compact mathematical features. Each line is one candidate. A solver fits the scale and can combine two lines. Variables x position, v velocity, a measured acceleration, u applied motor force. Allowed constants up to 20, + - * / ** and abs, sign, tanh, sin, cos, min, max. Use explicit multiplication. No Python or prose. For a hidden state you can write one recurrence per line in this syntax: h=UPDATE;OUTPUT. h starts at zero. OUTPUT uses the previous h. UPDATE uses h and current sensors each tick. A memoryless line contains only OUTPUT. Prefer simple formulas. Diagnose dependence on current or past motion. Give alternatives with memory if a static relationship looks insufficient. No numeric gain needed."""
    lines=["Every third sample shown. Recurrences run at the full 40 Hz.","x v a u y"]
    lines+=[" ".join(f"{n:.3f}" for n in row) for row in data[:56:3]]
    return [dict(role="system",content=system),dict(role="user",content="\n".join(lines))]

def explicit(data):
    # A second, grammar-aligned prompt. No examples from the benchmark.
    lines=observe(data)[1]["content"]
    return [dict(role="system",content="""You are writing executable features for a cart controller. Infer a shape for y from a noisy table. Each output line must be a scalar expression. The solver fits gains and sums up to two lines. Respond with four different candidate lines. No prose, y=, OUTPUT=, units, subscripts, code fences or placeholder constants.
Allowed sensors are x (position), v (speed), a (acceleration). u (motor force) is allowed ONLY in sign(u), tanh(u) or a history update. The controller will use a desired acceleration. Raw u on the right is circular. Never reconstruct Newton's law u minus mass times acceleration. Estimate the additional load from motion. No y on the right.
Allowed arithmetic: + - * / **, decimal constants from -20 to 20 and functions abs, tanh, sign, sin, cos, min, max. Use * explicitly. Write any free parameters as numbers. A hidden scalar h initially zero may track earlier motion. On each 40 Hz tick first evaluate the output using previous h, then update h using the current row. 
Example output showing syntax only:
x*v
cos(2*v)
h=0.7*h+0.3*a;h
h=0.95*h+0.05*abs(u);h*x
Use your own hypotheses. Include static and history-based alternatives. Output four lines of math only."""),
            dict(role="user",content=lines+"\nFour candidate features, one expression per line:")]
