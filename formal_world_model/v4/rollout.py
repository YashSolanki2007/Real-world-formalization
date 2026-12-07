"""Closed-loop test execution, directly using the frozen neural action."""
from dataclasses import replace
from io import BytesIO
import json
import time
import zipfile

import numpy as np
import torch

from .data import HORIZON,History,blend
from .gait import Interpreter
from .model import actual_action,format_input
from .sim import FPS
from .teacher import control,nominal


class Numeric:
    """Equivalent explicit numerical oscillator, independent of the interpreted DSL."""
    def __init__(self,dt,phase=0):
        self.dt=dt
        self.phase=phase%(2*np.pi)

    def condition(self,p,o):
        a=self.phase
        rec=abs(o.pitch)>p.unstable_pitch or o.z<p.unstable_height
        amp=np.asarray(p.amplitude)*(p.recovery_amplitude if rec else 1)
        angles=np.asarray(p.offset)+a
        omega=2*np.pi*p.frequency*(p.recovery_rate if rec else 1)
        q=np.asarray(p.bias)+amp*np.sin(angles)
        v=omega*amp*np.cos(angles)
        self.phase=(a+omega*self.dt)%(2*np.pi)
        return np.asarray((p.speed,np.sin(a),np.cos(a),float(rec),p.frequency,*q,*v,
                           *(q-np.array(o.joints)),*(v-np.array(o.joint_velocity))),np.float32),a,rec


class Zoo:
    """Load data-only SAC actor weights and its official unnormalized 17-state interface."""
    architecture="G"
    parameters=0

    def __init__(self,path):
        with zipfile.ZipFile(path) as root:
            meta=json.loads(root.read("data"))
            options=meta.get("policy_kwargs",{})
            if "activation_fn" in options:
                raise RuntimeError("Check exported SAC activation before inference")
            tensors=torch.load(BytesIO(root.read("policy.pth")),map_location="cpu",weights_only=True)
        self.layers=[]
        for key in sorted(k for k in tensors if k.startswith("actor.latent_pi.") and k.endswith(".weight")):
            self.layers.append((tensors[key].numpy(),tensors[key.replace(".weight",".bias")].numpy()))
        self.out=(tensors["actor.mu.weight"].numpy(),tensors["actor.mu.bias"].numpy())
        self.parameters=sum(a.size+b.size for a,b in [*self.layers,self.out])

    def command(self,obs):
        z=obs.vector()[:17]
        for weight,bias in self.layers:
            z=np.maximum(0,weight@z+bias)
        return np.tanh(self.out[0]@z+self.out[1])


def after_edit(schedule,tick):
    index=sum(tick>=boundary for boundary,_ in schedule)-1
    boundary,gait=schedule[index]
    if index>0 and tick-boundary<14:
        return blend(schedule[index-1][1],gait,(tick-boundary+1)/14)
    return gait


def perturb_observation(obs,rng,vol):
    if not vol:
        return obs
    return replace(obs,z=obs.z+rng.normal(0,vol),pitch=obs.pitch+rng.normal(0,vol),
                   joints=tuple(np.array(obs.joints)+rng.normal(0,vol,6)),
                   forward=obs.forward+rng.normal(0,2*vol),spin=obs.spin+rng.normal(0,2*vol),
                   joint_velocity=tuple(np.array(obs.joint_velocity)+rng.normal(0,2*vol,6)))


def features(arch,history,obs,tick,p,c):
    return format_input(arch,history.input(obs,tick),p.static_features(),c)


def upcoming_condition(it,p,obs,mode):
    if mode=="phase_shift":
        a=it.phase
        it.phase=(a+np.pi*.5)%(2*np.pi)
        c,phase,recovery=it.condition(p,obs)
        it.phase=(it.phase-np.pi*.5)%(2*np.pi)
        return c,phase,recovery
    c,phase,recovery=it.condition(p,obs)
    if mode=="null":
        c=np.zeros_like(c)
    elif mode=="mode":
        c[3]=1-c[3]
    return c,phase,recovery


def episode(sim,case,policy,architecture,*,render=False,horizon=HORIZON,intervention="none",retain=False):
    start=time.perf_counter()
    obs=sim.reset(case["seed"],case["physics"])
    rng=np.random.default_rng(42+case["seed"])
    interpreter=(Numeric if architecture=="F" else Interpreter)(sim.dt)
    history=History(obs)
    start_x=float(sim.data.qpos[0])
    steps=[]
    frames=[]
    reward_total=0.
    cpg_phase=0.
    ticks=0
    controller_seconds=physics_seconds=renderer_seconds=0.
    for tick in range(horizon):
        if case["push"] and tick==case["push"][0]:
            sim.push(case["push"][1])
            obs=sim.observe()
        noisy=perturb_observation(obs,rng,case["noise"])
        p,gains=after_edit(case["schedule"],tick)
        if intervention in ("gait","shuffle","joint_reference") and "alternative" in case:
            p2,g2=case["alternative"]
            if intervention=="joint_reference":
                p2,g2=replace(p,bias=p2.bias,amplitude=p2.amplitude,offset=p2.offset),gains
        else:
            p2,g2=p,gains
        if intervention=="equivalent":
            p2=replace(p2,offset=tuple(x+2*np.pi for x in p2.offset))
        elif intervention=="target":
            p2=replace(p2,speed=p2.speed+.35)
        elif intervention=="shuffle" and tick==0:
            interpreter.phase=(case["seed"]%6)*np.pi/3
        t=time.perf_counter()
        condition,phase,rec=upcoming_condition(interpreter,p2,noisy,intervention)
        if architecture in ("A","B","G","CPG"):
            # These policies do not consume the reference used by the diagnostics.
            t=time.perf_counter()
        residual=0.
        raw=features_in=base=None
        if architecture in ("E","PD","CPG"):
            if architecture=="E":
                u,_=control(noisy,condition,sim.gear,*g2)
            elif architecture=="PD":
                u=nominal(noisy,condition,sim.gear,*g2[:2])
            else:
                if policy is None:
                    raise ValueError("The CPG reference requires its validated oscillator configuration")
                u,cpg_phase=policy.action(p2.speed,cpg_phase,sim.dt)
        elif architecture=="G":
            u=policy.command(noisy)
        else:
            features_in=features(architecture,history,noisy,tick,p2,condition)
            raw=policy(features_in)
            base=nominal(noisy,condition,sim.gear,*g2[:2]) if architecture=="D" else None
            u=actual_action(architecture,raw,base)
            residual=float(np.linalg.norm(raw)) if architecture=="D" else 0.
        controller_seconds+=time.perf_counter()-t
        t=time.perf_counter()
        following,reward,speed,ended=sim.step(u)
        work=sim.work()
        distance=float(sim.data.qpos[0])-start_x
        physics_seconds+=time.perf_counter()-t
        reward_total+=reward
        stable=abs(following.pitch)<.9 and following.z>-.50
        step={"tick":tick+1,"time":(tick+1)*sim.dt,"velocity":speed,"target":p.speed,"phase":phase,
              "distance":distance,"reward":reward,"return":reward_total,"stable":stable,"recover":bool(rec),
              "freq":p2.frequency,"amp":list(p2.amplitude),"bias":list(p2.bias),"offset":list(p2.offset),
              "energy":float(np.mean(u**2)),"work":work,"pitch":following.pitch,"residual":residual,
              "joints":list(following.joints),"reference":condition[5:11].tolist(),"action":u.tolist()}
        if retain:
            step.update({"observation":noisy.vector().tolist(),"formal_condition":condition.tolist(),
                         "neural_input":None if features_in is None else features_in.tolist(),
                         "raw_neural_output":None if raw is None else raw.tolist(),
                         "nominal_pd":None if base is None else base.tolist()})
        steps.append(step)
        ticks+=1
        if render and (tick+1)%max(1,round(1/(FPS*sim.dt)))==0:
            t=time.perf_counter()
            frames.append((sim.frame(),step))
            renderer_seconds+=time.perf_counter()-t
        history.update(noisy,u)
        obs=following
        if ended:
            break
    vel=np.array([r["velocity"] for r in steps])
    targets=np.array([r["target"] for r in steps])
    u=np.array([r["action"] for r in steps])
    references=np.array([r["reference"] for r in steps])
    joints=np.array([r["joints"] for r in steps])
    stability=float(np.mean([r["stable"] for r in steps]))
    p=(case["push"] or (None,None))[0]
    recovery_time=None
    if p is not None:
        target=targets[p]
        for i in range(p,len(vel)-8):
            if np.all(np.abs(vel[i:i+8]-target)<.55):
                recovery_time=float((i-p)*sim.dt)
                break
    distance=steps[-1]["distance"]
    mechanical=sum(r["work"] for r in steps)
    metrics={"seed":case["seed"],"condition":case["label"],"intervention":intervention,
             "horizon":horizon,"steps":ticks,"velocity":float(vel.mean()),"return":float(reward_total),
             "tracking_mae":float(np.abs(vel-targets).mean()),"velocity_bias":float((vel-targets).mean()),
             "forward_fraction":float(np.mean(vel>0)),"stability":stability,
             "joint_rmse":float(np.sqrt(np.mean((joints-references)**2))),
             "energy_proxy":float(np.mean(u**2)),"mechanical_work_estimate":mechanical,
             "mechanical_work_per_meter":mechanical/distance if distance>.05 else None,
             "proxy_per_meter":float(np.square(u).sum()/distance) if distance>.05 else None,
             "smoothness":float(np.mean(np.square(np.diff(u,axis=0)))) if ticks>1 else 0,
             "saturation":float(np.mean(np.abs(u)>=.98)),"distance":distance,
             "failure":int(vel.mean()<.30 or stability<.60),"recovery_seconds":recovery_time,
             "completed":int(ticks==horizon),"controller_seconds":controller_seconds,
             "simulator_seconds":physics_seconds,"render_seconds":renderer_seconds,
             "rollout_seconds":time.perf_counter()-start}
    if len(case["schedule"])>1:
        for position,(k,_) in enumerate(case["schedule"]):
            end=case["schedule"][position+1][0] if position+1<len(case["schedule"]) else ticks
            if end>k+16:
                metrics[f"segment{position+1}_velocity"]=float(np.mean(vel[k+16:end]))
    return metrics,frames,steps if retain else None


def reduce(rows):
    fields=tuple(k for k,v in rows[0].items() if k not in ("seed","condition","intervention") and
                    (v is None or isinstance(v,(int,float))))
    return {key:float(np.mean(values)) if (values:=[r[key] for r in rows if r.get(key) is not None]) else None
            for key in fields}
