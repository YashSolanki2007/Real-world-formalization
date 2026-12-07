"""Typed, bounded mathematical locomotion programs and their observable interpreter."""
import ast
from dataclasses import dataclass
import json
import math
import operator

import numpy as np

JOINTS=("bthigh","bshin","bfoot","fthigh","fshin","ffoot")
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}


def scalar(expression,names):
    def read(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            return float(node.value)
        if isinstance(node,ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
            return (1 if isinstance(node.op,ast.UAdd) else -1)*read(node.operand)
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](read(node.left),read(node.right))
        raise ValueError("Only declared reals and +, -, *, / are allowed")
    if type(expression) in (int,float):
        answer=float(expression)
    elif type(expression) is str and len(expression)<200:
        try:
            tree=ast.parse(expression,mode="eval")
            if sum(1 for _ in ast.walk(tree))>40:
                raise ValueError("Expression too long")
            answer=read(tree.body)
        except (SyntaxError,ZeroDivisionError,OverflowError) as error:
            raise ValueError("Malformed or undefined arithmetic") from error
    else:
        raise ValueError("Expected a real expression")
    if not math.isfinite(answer):
        raise ValueError("A real must be finite")
    return answer


@dataclass(frozen=True)
class Program:
    speed: float
    frequency: float
    bias: tuple
    amplitude: tuple
    offset: tuple
    unstable_pitch: float
    unstable_height: float
    recovery_amplitude: float
    recovery_rate: float
    limit: int

    def document(self):
        return {"type":"GAIT_V4","parameters":{},"target_speed":float(self.speed),"frequency":float(self.frequency),
                "joint_reference":{joint:{"type":"SIN","bias":float(b),"amplitude":float(a),"offset":float(o)}
                                   for joint,b,a,o in zip(JOINTS,self.bias,self.amplitude,self.offset)},
                "mode":{"if_abs_pitch_above":self.unstable_pitch,"or_root_z_below":self.unstable_height,
                        "then":"RECOVER","else":"TRACK","recover_amplitude":self.recovery_amplitude,
                        "recover_frequency":self.recovery_rate},
                "repeat":self.limit}

    def static_features(self):
        return np.asarray((self.speed,self.frequency,*self.bias,*self.amplitude,
                           *np.sin(self.offset),*np.cos(self.offset),self.unstable_pitch,
                           self.unstable_height,self.recovery_amplitude,self.recovery_rate),np.float32)


def parse(source,limits):
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result: raise ValueError(f"Duplicate property {k}")
            result[k]=v
        return result
    d=json.loads(source,object_pairs_hook=unique) if isinstance(source,str) else source
    if not isinstance(d,dict) or set(d)!={"type","parameters","target_speed","frequency","joint_reference","mode","repeat"} or d["type"]!="GAIT_V4":
        raise ValueError("Expected typed GAIT_V4 document")
    names={"PI":math.pi}
    if not isinstance(d["parameters"],dict):
        raise ValueError("Parameters must be a mapping")
    for key,value in d["parameters"].items():
        if not key.isidentifier() or key in names:
            raise ValueError("Invalid parameter identifier")
        names[key]=scalar(value,names)
    speed=scalar(d["target_speed"],names)
    frequency=scalar(d["frequency"],names)
    if not 0<=speed<=7 or not .35<=frequency<=3.6:
        raise ValueError("Speed or frequency violates configured bounds")
    refs=d["joint_reference"]
    if not isinstance(refs,dict) or set(refs)!=set(JOINTS):
        raise ValueError("Declare each actual actuator joint once")
    bias,amplitude,offset=[],[],[]
    for i,joint in enumerate(JOINTS):
        row=refs[joint]
        if not isinstance(row,dict) or set(row)!={"type","bias","amplitude","offset"} or row["type"]!="SIN":
            raise ValueError("Only typed sinusoidal references are supported")
        b,a,o=(scalar(row[k],names) for k in ("bias","amplitude","offset"))
        if a<0 or a>1.8 or b-a<limits[i][0]-1e-8 or b+a>limits[i][1]+1e-8:
            raise ValueError(f"{joint} joint reference exceeds analytic bounds")
        bias.append(b); amplitude.append(a); offset.append(o)
    mode=d["mode"]
    required={"if_abs_pitch_above","or_root_z_below","then","else","recover_amplitude","recover_frequency"}
    if not isinstance(mode,dict) or set(mode)!=required or (mode["then"],mode["else"])!=("RECOVER","TRACK"):
        raise ValueError("Expected deterministic TRACK/RECOVER branch")
    pitch,height,amp,rate=(scalar(mode[k],names) for k in ("if_abs_pitch_above","or_root_z_below",
                                                        "recover_amplitude","recover_frequency"))
    if not .2<=pitch<=1.6 or not -.55<=height<=.05 or not 0<=amp<=1 or not .25<=rate<=1:
        raise ValueError("Recovery branch values out of range")
    if type(d["repeat"]) is not int or not 1<=d["repeat"]<=2000:
        raise ValueError("Positive bounded REPEAT required")
    return Program(speed,frequency,tuple(bias),tuple(amplitude),tuple(offset),pitch,height,amp,rate,d["repeat"])


@dataclass(frozen=True)
class Observation:
    # No model, simulator, dynamics parameters, or callable handles.
    z: float
    pitch: float
    joints: tuple
    forward: float
    vertical: float
    spin: float
    joint_velocity: tuple
    contacts: tuple

    def vector(self):
        return np.asarray((self.z,self.pitch,*self.joints,self.forward,self.vertical,self.spin,
                           *self.joint_velocity,*self.contacts),np.float32)


class Interpreter:
    def __init__(self,dt,phase=0):
        self.dt=dt
        self.phase=phase%math.tau
        self.tick=0

    def condition(self,program,observation):
        if type(observation) is not Observation:
            raise TypeError("Interpreter only accepts the immutable observation features")
        if self.tick>=program.limit:
            raise RuntimeError("Gait program execution budget exceeded")
        recover=abs(observation.pitch)>program.unstable_pitch or observation.z<program.unstable_height
        phase=self.phase
        freq=program.frequency*(program.recovery_rate if recover else 1)
        amp=np.asarray(program.amplitude)*(program.recovery_amplitude if recover else 1)
        angles=phase+np.asarray(program.offset)
        position=np.asarray(program.bias)+amp*np.sin(angles)
        velocity=math.tau*freq*amp*np.cos(angles)
        self.phase=(phase+math.tau*freq*self.dt)%math.tau
        self.tick+=1
        return np.asarray((program.speed,math.sin(phase),math.cos(phase),float(recover),program.frequency,
                           *position,*velocity,*(position-np.asarray(observation.joints)),
                           *(velocity-np.asarray(observation.joint_velocity))),np.float32),phase,recover
