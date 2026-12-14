"""Physical commands and the V26 executable knowledge served to the correction policy."""

from dataclasses import dataclass
from functools import cached_property
import hashlib

import mujoco
import numpy as np

from v25.physics import PhysicsError, Program
from v25.world import DT

MAX_CHANGE = .06
LEG_ORDER = ("FR", "FL", "RR", "RL")
ACTION_SCALE = .5
INPUTS = {
    "q": "rad]:12", "target": "rad]:12", "qd": "rad/s]:12", "prev": "rad]:12",
    "kp": "N*m/rad]:12", "joint_damping": "N*m*s/rad]:12", "torque_cap": "N*m]:12",
    "stance": "1]:4", "gaps": "m]:4", "foot_slip": "m/s]:4",
    "support": "m", "rise": "m", "probe": "m", "slip": "m/s", "tilt": "1",
    "first_roll": "1", "first_pitch": "1", "gyro": "rad/s]:3", "velocity": "m/s]:3",
    "height": "m", "normal": "N", "demand": "N", "dt": "s", "gravity": "m/s^2",
    "mass": "kg", "vertical_jacobian": "m/rad]:4x12", "torso_inertia": "kg*m^2]:3",
    "joint_radian": "rad", "clearance_scale": "m", "force_scale": "N",
    "slip_scale": "m/s", "angular_scale": "rad/s",
}

def declarations(schema):
    return [f"INPUT {name}[{kind}" if "]" in kind else f"INPUT {name}[{kind}]"
            for name,kind in schema.items()]

LAWS = {
    "delta": "EXACT delta[rad]:12 = target - q",
    "torque": "EXACT torque[N*m]:12 = clip(kp * delta, -torque_cap, torque_cap)",
    "passive_torque": "EXACT passive_torque[N*m]:12 = -joint_damping * qd",
    "slope": "EXACT slope[rad] = atan2(rise, probe)",
    "toe_z": "APPROXIMATE toe_z[m]:4 = matvec(vertical_jacobian, delta) + ?",
    "traction": "APPROXIMATE traction[N] = .48 * normal - demand + ?",
    "tilt_next": "APPROXIMATE tilt_next[1] = hypot(first_roll + dt * gyro[1], first_pitch - dt * gyro[0]) + ?",
    "angular_momentum": "APPROXIMATE angular_momentum[kg*m^2/s]:3 = torso_inertia * gyro + ?",
}

RULE_INPUTS = [
    "def legs(fr,fl,rr,rl) = [fr,fr,fr,fl,fl,fl,rr,rr,rr,rl,rl,rl]",
    "def knees(fr,fl,rr,rl) = [0,0,fr,0,0,fl,0,0,rr,0,0,rl]",
    "EXACT slip_n[1] = slip / slip_scale",
    "EXACT gap_n[1]:4 = gaps / clearance_scale",
    "EXACT spin_n[1] = norm(gyro) / angular_scale",
    "EXACT rise_n[1] = rise / clearance_scale",
    "EXACT support_n[1] = support / clearance_scale",
]

RULE_PHYSICS = {
    "traction":"EXACT traction_n[1] = traction / force_scale",
    "tilt_next":"EXACT next_tilt_n[1] = tilt_next",
    "toe_z":"EXACT toe_z_n[1]:4 = toe_z / clearance_scale",
    "angular_momentum":"EXACT momentum_n[1]:3 = angular_momentum / (torso_inertia[0] * angular_scale)",
}

RULE_FEATURES = {
    "slip":"slip_n", "tilt":"tilt", "roll":"first_roll", "pitch":"first_pitch",
    "spin":"spin_n", "rise":"rise_n", "support":"support_n",
    "front_gap":"min(gap_n[0],gap_n[1])", "back_gap":"min(gap_n[2],gap_n[3])",
    "traction":"traction_n", "next_tilt":"next_tilt_n",
    "front_toe":"min(toe_z_n[0],toe_z_n[1])", "rear_toe":"min(toe_z_n[2],toe_z_n[3])",
    "momentum":"norm(momentum_n)",
}


def compile_rule(reply):
    """Translate a declarative one-guard rule; every value is chosen by the LLM."""
    if reply.get("decision")=="preserve":
        return "delta"
    feature=RULE_FEATURES.get(reply.get("feature"))
    comparison={"above":">","below":"<"}.get(reply.get("comparison"))
    if feature is None or comparison is None:
        raise PhysicsError("A known feature and comparison are required.")
    threshold=reply.get("threshold")
    scale=reply.get("scales")
    offsets=reply.get("offsets")
    joint={"hip":0,"thigh":1,"calf":2}.get(reply.get("joint"))
    if (type(threshold) not in (int,float) or abs(threshold)>5 or not isinstance(scale,list)
        or not isinstance(offsets,list) or len(scale)!=4 or len(offsets)!=4 or joint is None
        or not all(type(v) in (int,float) and .65<=v<=1.15 for v in scale)
        or not all(type(v) in (int,float) and -.06<=v<=.06 for v in offsets)):
        raise PhysicsError("Scales, offsets, joint name, or threshold are outside the rule schema.")
    signed=[]
    for offset in offsets:
        signed.extend(float(offset) if j==joint else 0. for j in range(3))
    scales=",".join(f"{v:.6g}" for v in scale)
    return f"select({feature} {comparison} {threshold:.6g}, delta * legs({scales}) + {signed}, delta)"

def blueprint(profile="base"):
    laws = {k:v for k,v in LAWS.items() if k!="angular_momentum"}
    if profile=="numeric":
        laws["traction"] = laws["traction"].replace(".48", ".55")
    elif profile=="structural":
        laws["traction"] = laws["traction"].replace(" - demand", " - demand - mass * gravity * abs(sin(slope))")
    elif profile=="concept":
        laws["angular_momentum"] = LAWS["angular_momentum"]
    elif profile=="removed":
        del laws["traction"]
    elif profile=="wrong":
        laws["traction"] = laws["traction"].replace(".48", "1.55").replace("- demand", "+ demand")
    elif profile != "base":
        raise ValueError(profile)
    return "\n".join([*declarations(INPUTS), *laws.values()])+"\n"


@dataclass(frozen=True)
class MotorInterface:
    home: np.ndarray
    low: np.ndarray
    high: np.ndarray
    kp: np.ndarray
    cap: np.ndarray
    damping: np.ndarray

    @classmethod
    def inspect(cls, sim):
        m=sim.model
        joints=m.actuator_trnid[:,0]
        if not (m.nu==12 and np.array_equal(m.jnt_qposadr[joints],np.arange(7,19))
                and np.array_equal(m.jnt_dofadr[joints],np.arange(6,18))
                and m.actuator_ctrllimited.all() and m.actuator_forcelimited.all()
                and np.allclose(m.actuator_gainprm[:,0],-m.actuator_biasprm[:,1])
                and np.allclose(m.actuator_biasprm[:,[0,2]],0) and np.allclose(m.actuator_gear[:,0],1)
                and np.allclose(m.actuator_forcerange[:,0],-m.actuator_forcerange[:,1])):
            raise ValueError("Actuator model differs from the audited Go1 position law.")
        limits=m.actuator_ctrlrange
        low=np.maximum(limits[:,0],sim.joint_home-ACTION_SCALE)
        high=np.minimum(limits[:,1],sim.joint_home+ACTION_SCALE)
        if not np.allclose(high-low,2*ACTION_SCALE):
            raise ValueError("V24 output envelope changes under the actuator limits.")
        return cls(sim.joint_home.copy(),low,high,m.actuator_gainprm[:,0].copy(),
                   m.actuator_forcerange[:,1].copy(),m.dof_damping[6:].copy())

    def targets(self, action):
        # Preserve V24's NumPy rounding on float32 policy outputs.
        return self.home+ACTION_SCALE*np.clip(action,-1.,1.)

    def apply(self, action, q, proposed_delta):
        target=self.targets(action)
        delta=target-q
        if proposed_delta is None:
            return action,target,delta
        try:
            proposed=np.asarray(proposed_delta,dtype=np.float64)
        except (ValueError,TypeError,OverflowError):
            return action,target,delta
        if proposed.shape!=(12,) or not np.isfinite(proposed).all():
            return action,target,delta
        change=np.clip(proposed-delta,-MAX_CHANGE,MAX_CHANGE)
        if np.max(np.abs(change))<1e-9:
            return action,target,delta
        corrected=np.clip(target+change,self.low,self.high)
        return (corrected-self.home)/ACTION_SCALE,corrected,corrected-q


class Physics:
    def __init__(self, profile="base"):
        self.profile=profile
        self.source=blueprint(profile)
        self.graph=Program(self.source)

    def evaluate(self, state):
        return self.graph({name:np.asarray(state[name]) for name in self.graph.inputs})

    @cached_property
    def digest(self):
        return hashlib.sha256(self.source.encode()).hexdigest()

    @property
    def equations(self):
        return [line for line in self.source.splitlines() if not line.startswith("INPUT ")]


class Correction:
    """Compile an LLM expression against known measurement and law types."""

    def __init__(self, expression, physics=None):
        if not isinstance(expression,str) or not expression.strip() or len(expression)>850 or any(
                token in expression for token in ("\n","\r","#",";")):
            raise PhysicsError("Correction must be a single bounded expression.")
        self.expression=expression
        if physics is None:
            src=declarations(INPUTS)+[LAWS["delta"]]
        else:
            src=physics.source.splitlines()
        aliases=[line for name,line in RULE_PHYSICS.items() if physics is not None and name in physics.graph.dependencies]
        self.graph=Program("\n".join([*src,*RULE_INPUTS,*aliases,"EXACT corrected[rad]:12 = "+expression]))
        pending=["corrected"]
        dependencies=set()
        while pending:
            for name in self.graph.dependencies.get(pending.pop(),[]):
                if name not in dependencies:
                    dependencies.add(name)
                    pending.append(name)
        self.dependencies=sorted(dependencies)
        self.laws=sorted(set(dependencies)&set(LAWS)-{"delta"})

    def evaluate(self,state):
        try:
            with np.errstate(divide="raise",invalid="raise",over="raise"):
                value=self.graph({name:np.asarray(state[name]) for name in self.graph.inputs})["corrected"]
            return value if value.shape==(12,) and np.isfinite(value).all() else None
        except (FloatingPointError, ValueError, OverflowError):
            return None


class Sensors:
    def __init__(self, sim):
        self.sim=sim
        self.motor=MotorInterface.inspect(sim)
        torso=int(sim.model.jnt_bodyid[0])
        self.mass=float(sim.model.body_subtreemass[torso])
        self.inertia=np.asarray(sim.model.body_inertia[torso]).copy()
        self.jacobian=np.zeros((3,sim.model.nv))

    def observe(self,data,action,previous,sense,history):
        sim=self.sim
        _,raw,next_history=sim.observe(data,previous,history,sample=sense)
        toes=next_history[0]
        stance=sim.contacts(data,sense)
        gaps=np.array([point[2]-.025-sim.terrain_height(data,point[:2]) for point in toes])
        toe_speed=np.linalg.norm((toes[:,:2]-history[0][:,:2])/DT,axis=1) if history is not None else np.zeros(4)
        jac=[]
        for site in sim.toes:
            mujoco.mj_jacSite(sim.model,data,self.jacobian,None,int(site))
            jac.append(self.jacobian[2,6:].copy())
        motor=self.motor
        state=dict(q=data.qpos[7:].copy(),qd=data.qvel[6:].copy(),target=motor.targets(action),
                   prev=motor.targets(previous),kp=motor.kp,torque_cap=motor.cap,joint_damping=motor.damping,
                   stance=stance.astype(float),gaps=gaps,foot_slip=toe_speed*stance,support=min(raw[14:16]),
                   rise=raw[9],probe=.34,slip=raw[4],tilt=raw[2],first_roll=sense.proprio[6],
                   first_pitch=sense.proprio[7],gyro=sense.proprio[3:6],velocity=sense.proprio[:3],
                   height=sense.height,normal=raw[12],demand=raw[13],dt=DT,gravity=9.81,mass=self.mass,
                   vertical_jacobian=np.array(jac),torso_inertia=self.inertia,joint_radian=1.,
                   clearance_scale=.05,force_scale=40.,slip_scale=.5,angular_scale=1.)
        return state,next_history


def classical(state,physics_values):
    """A small traction- and tilt-dependent shrinkage, with swing-leg clearance bias."""
    delta=state["target"]-state["q"]
    risk=np.clip(max(0.,-float(physics_values.get("traction",0)))/40.
                 + max(0.,state["slip"]-.14) + max(0.,state["tilt"]-.18),0.,.7)
    gains=np.repeat(1.-.38*risk*state["stance"],3)
    swing=(1.-state["stance"])*np.clip((.035-state["gaps"])/.05,0.,1.)
    vertical=np.sum(state["vertical_jacobian"]*swing[:,None],axis=0)
    return delta*gains + .038*np.clip(vertical/.12,-1.,1.)
