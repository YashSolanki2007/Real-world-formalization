"""Small independent physical environments and frozen nominal neural controllers."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

FAMILIES=("block","incline","spring","impact","arm")
SCENARIO_SEEDS=(17,29,43)
G=9.81
DT=.02
GOAL_UNIT={"impact":"m/s","arm":"rad/s^2"}
ACTION_UNIT={"impact":"N*s","arm":"N*m"}
CAP={"block":22.,"incline":34.,"spring":30.,"impact":12.,"arm":45.}
CONTEXT={
    "block":"A sliding body on a horizontal surface, with possible dry friction and air or fluid drag.",
    "incline":"A body sliding uphill on a rigid plane. Gravity, contact resistance and an external longitudinal push may act.",
    "spring":"A body attached to a linear spring and damper. Positive displacement stretches the spring.",
    "impact":"Two carts in one dimension start in contact. A scheduled actuator impulse acts on cart A before the collision.",
    "arm":"A planar two-link articulated arm under gravity. Torque is applied at the shoulder and the elbow is passive.",
}


@dataclass(frozen=True)
class Case:
    name: str
    system: str
    seed: int
    physical: dict
    hidden: dict
    episode: str

    @property
    def goal(self):
        return float(self.physical["goal"])


def make_case(system,rng,seed,index,training=False):
    u=lambda a,b:float(rng.uniform(a,b))
    hidden={}
    case={"mass":u(.9,2.3) if training else u(.72,3.),"v":u(.6,2.6),"goal":u(-.5,2.4)}
    band=index%5
    episode="nominal" if training else "held_out_coefficient_or_term"
    if system=="block":
        case.update(mu=(0.,.11,0.,0.,.11)[band],drag=(0.,0.,.32,0.,.42)[band],quad=0.)
        if not training:
            case.update(mu=(0.,u(.25,.66),0.,0.,u(.16,.65))[band],
                        drag=(0.,0.,u(.35,.95),0.,u(.22,.70))[band],
                        quad=(0.,0.,0.,u(.09,.37),u(.05,.31))[band])
            episode=("frictionless","dry","linear","quadratic","combined")[band]
    elif system=="incline":
        case.update(angle=u(.06,.21) if training else u(.04,.50),mu=.10 if training else u(.03,.46),
                    external=0. if training else u(-2.0,2.0))
        if not training:
            episode="external_push_and_slope"
    elif system=="spring":
        case.update(x=u(-.34,.44),k=4.2 if training else u(1.8,10.5),
                    damping=.5 if training else u(.10,1.75),quad=0. if training or band==0 else u(.08,.44))
        if not training:
            episode="combined_spring_and_drag"
    elif system=="impact":
        case.update(mass2=u(.7,2.5) if training else u(.55,2.9),v2=u(-.5,.40),e=.45 if training else u(.15,.82))
        case["goal"]=u(1.15,2.6)
        if not training:
            episode="restitution_and_mass_shift"
    elif system=="arm":
        case.update(mass2=u(.6,1.4) if training else u(.45,2.15),l1=u(.55,.80),l2=u(.40,.68),
                    q1=u(-.38,1.22),q2=u(-.94,.94),v2=u(-.9,.9),v=u(-1.1,1.1),
                    damping=.18 if training else u(.11,.65))
        if not training:
            episode="coupled_gravity_and_damping"
    if not training:
        # Unobserved force or torque is a regime effect, not part of the model or the prompt.
        # It is constant for the sampled short episode, which makes past discrepancy informative.
        hidden["disturbance"]=0. if band in (0,1) else u(-1.6,1.25)
        if system=="impact":
            # Restitution variation is a contact effect; all issued impulses remain observable.
            hidden["disturbance"]=0.
            hidden["e_bias"]=0. if band in (0,1) else u(-.19,.13)
    return Case(f"{system}-{seed}-{index}",system,seed,case,hidden,episode)


def arm_terms(p):
    m1,m2,l1,l2=(p[k] for k in ("mass","mass2","l1","l2"))
    q1,q2,w1,w2=(p[k] for k in ("q1","q2","v","v2"))
    c2=l2/2.
    couple=m2*l1*c2
    d=m2*(l2*l2/12.+c2*c2)
    b=d+couple*np.cos(q2)
    a=(m1/3.+m2)*l1*l1+d+2*couple*np.cos(q2)
    h=np.array([-couple*np.sin(q2)*(2*w1*w2+w2*w2),couple*np.sin(q2)*w1*w1])
    cg=m2*c2*G*np.sin(q1+q2)
    n=np.array([(m1/2.+m2)*l1*G*np.sin(q1)+cg,cg])
    return np.array([[a,b],[b,d]]),h+n+p["damping"]*np.array([w1,w2])


def raw_response(system,p,action,hidden):
    force=action+hidden.get("disturbance",0.)
    if system=="block":
        load=p["mu"]*p["mass"]*G*np.sign(p["v"])+p["drag"]*p["v"]+p["quad"]*abs(p["v"])*p["v"]
        return (force-load)/p["mass"]
    if system=="incline":
        load=p["mass"]*G*(np.sin(p["angle"])+p["mu"]*np.cos(p["angle"])*np.sign(p["v"]))
        return (force+p["external"]-load)/p["mass"]
    if system=="spring":
        load=p["k"]*p["x"]+p["damping"]*p["v"]+p["quad"]*abs(p["v"])*p["v"]
        return (force-load)/p["mass"]
    if system=="impact":
        u=p["v"]+action/p["mass"]
        if u<=p["v2"]:
            return p["v2"]
        restitution=np.clip(p["e"]+hidden.get("e_bias",0.),0.,.98)
        return p["v2"]+p["mass"]*(1.+restitution)*(u-p["v2"])/(p["mass"]+p["mass2"])
    inertia,bias=arm_terms(p)
    return np.linalg.solve(inertia,np.array([force,0.])-bias)


def measured_outcome(system,p,action,hidden):
    answer=raw_response(system,p,action,hidden)
    return float(answer[0]) if system=="arm" else float(answer)


def step(case,p,action):
    """Advance one physical tick. Record measured endpoint change separately from commands."""
    response=raw_response(case.system,p,action,case.hidden)
    end=dict(p)
    if case.system=="impact":
        end["v2"]=float(response)
        end["v"]=float(p["v"]+(action-p["mass2"]*(response-p["v2"]))/p["mass"])
    elif case.system=="arm":
        end["v"]=float(p["v"]+DT*response[0])
        end["v2"]=float(p["v2"]+DT*response[1])
        end["q1"]=float(p["q1"]+DT*(p["v"]+end["v"])*.5)
        end["q2"]=float(p["q2"]+DT*(p["v2"]+end["v2"])*.5)
    else:
        end["v"]=float(p["v"]+DT*response)
        if "x" in p:
            end["x"]=float(p["x"]+DT*(p["v"]+end["v"])*.5)
    observed=end["v2"] if case.system=="impact" else (end["v"]-p["v"])/DT
    return end,float(observed)


def nominal_features(case,p):
    keys={
        "block":("mass","v","goal","mu","drag"),
        "incline":("mass","v","goal","angle","mu"),
        "spring":("mass","v","goal","x","k","damping"),
        "impact":("mass","v","goal","mass2","v2","e"),
        "arm":("mass","v","goal","mass2","v2","l1","l2","q1","q2","damping"),
    }
    v=np.array([p[k] for k in keys[case.system]],dtype=float)
    return v


def teach(case):
    p=case.physical
    if case.system=="impact":
        return p["mass"]*(p["v2"]-p["v"])+(p["goal"]-p["v2"])*(p["mass"]+p["mass2"])/(1.+p["e"])
    if case.system=="arm":
        m,bias=arm_terms(p)
        return float((m[0,0]-m[0,1]**2/m[1,1])*p["goal"]+bias[0]-m[0,1]*bias[1]/m[1,1])
    return p["mass"]*(p["goal"]-measured_outcome(case.system,p,0.,{}))


class Motor:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.weights={k:f[k] for k in f.files}
        self.sha=hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def action(self,case,p):
        k=case.system
        v=(nominal_features(case,p)-self.weights[k+"_mean"])/self.weights[k+"_std"]
        hidden=np.tanh(v@self.weights[k+"_kernel"]+self.weights[k+"_bias"])
        out=np.concatenate(([1.],v,hidden))@self.weights[k+"_out"]
        return float(np.clip(out,-CAP[k],CAP[k]))


def fit(path):
    """Supervised imitation on independent nominal draws, with one fitted output per plant."""
    store={}
    report={}
    rng=np.random.default_rng(27011)
    for system in FAMILIES:
        data=[make_case(system,rng,27011,i,True) for i in range(2600)]
        feat=np.array([nominal_features(c,c.physical) for c in data])
        y=np.array([teach(c) for c in data])
        mean=feat[:2300].mean(0)
        std=np.maximum(feat[:2300].std(0),.2)
        x=(feat-mean)/std
        kernel=rng.normal(0.,.56,(x.shape[1],64))
        bias=rng.uniform(-.6,.6,64)
        z=np.column_stack((np.ones(len(feat)),x,np.tanh(x@kernel+bias)))
        out=np.linalg.solve(z[:2300].T@z[:2300]+2e-4*np.eye(z.shape[1]),z[:2300].T@y[:2300])
        for name,v in dict(mean=mean,std=std,kernel=kernel,bias=bias,out=out).items():
            store[system+"_"+name]=v
        report[system]={"held_out_nominal_mae":float(np.mean(abs(z[2300:]@out-y[2300:]))),
                        "fit_examples":2300,"nominal_test_examples":300,
                        "neural_parameters":int(kernel.size+bias.size+out.size)}
    np.savez(path,**store)
    return report
