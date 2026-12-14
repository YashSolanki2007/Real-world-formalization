"""Matched counterfactual branches from previously recorded Go1 states."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import jax
import mujoco
import numpy as np

from v24.actors import actor
from v24.benchmark import course
from v24.dsl import compile_program
from v24.geometry import command, goal_features, relative
from v24.runtime import Runtime
from v25.data import REFERENCE
from v25.deploy import digest
from v25.world import Arena, DT
from v26.physical import Physics, Sensors, classical

HORIZONS=(1,3,10,25)
TERRAINS=("flat","uneven","mild","slope9","steep","low","patches","combined")


def record(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    staging=path.with_suffix(path.suffix+".tmp")
    staging.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    staging.replace(path)


def plain(x,precision=None):
    if hasattr(x,"tolist"):
        x=x.tolist()
    if isinstance(x,float) and precision is not None:
        return round(x,precision)
    if isinstance(x,list):
        return [plain(val,precision) for val in x]
    if isinstance(x,dict):
        return {k:plain(v,precision) for k,v in x.items()}
    return x


def motor_fn(reference):
    return jax.jit(jax.vmap(actor(reference,136,52,12)))


def motor_action(policy,sample,goal,skill,speed):
    local=relative(sample.pose[None],np.asarray(goal)[None]).astype(np.float32)
    geo=goal_features(sample.proprio[None],local,np.array([skill]),np.array([speed],np.float32))
    action=np.asarray(policy(geo.astype(np.float32)))[0]
    desired=command(local,np.array([skill]),np.array([speed],np.float32))[0]
    return action,desired


def collect(reference,split,count,terrains):
    before=digest([reference])
    policy=motor_fn(reference)
    contexts=[]
    for index,terrain in enumerate(terrains):
        sim=Arena(terrain)
        sensors=Sensors(sim)
        rng=np.random.default_rng(13001+index+(0 if split=="development" else 50000))
        candidates=defaultdict(list)
        for scene in range(10):
            trial=course((81 if split=="development" else 93)*100000+index*2000+scene,4,"composition")
            data=sim.new(trial.seed,trial.yaw)
            machine=Runtime(compile_program(trial.source,trial.points),trial.points)
            prev=np.zeros(12,np.float32)
            last=np.zeros(12,np.float32)
            hist=None
            recent=[]
            for tick in range(230):
                sample=sim.sense(data,prev)
                req=machine.update(sample)
                if req is None:
                    if sample.fallen:
                        candidates["pre_fall"].extend(recent[-6:-2])
                    break
                action,desired=motor_action(policy,sample,req.goal,req.skill,req.speed)
                state,new_hist=sensors.observe(data,action,last,sample,hist)
                if tick>4 and tick%4==0:
                    if state["slip"]>.16:
                        case="slip"
                    elif state["tilt"]>.22 or np.linalg.norm(state["gyro"][:2])>1.5:
                        case="unstable"
                    else:
                        case=("stable","turn","stand")[req.skill]
                    row=dict(split=split,terrain=terrain,scene=scene,tick=tick,case=case,state=plain(state),
                             packed=sim.save(data).tolist(),previous=prev.tolist(),last=last.tolist(),
                             action=action.tolist(),desired=desired.tolist(),goal=plain(req.goal),
                             speed=float(req.speed),skill=int(req.skill),
                             history=[plain(p) for p in new_hist])
                    candidates[case].append(row)
                    recent.append(row)
                hist=new_hist
                sim.step(data,action)
                prev,last=last,action
        used=set()
        while len(used)<count:
            progress=False
            for label in ("pre_fall","stable","slip","turn","unstable","stand"):
                pool=[x for x in candidates[label] if (x["scene"],x["tick"]) not in used]
                if not pool or len(used)>=count:
                    continue
                x=dict(pool[int(rng.integers(len(pool)))],case=label)
                used.add((x["scene"],x["tick"]))
                x["id"]=f"{split}-{terrain}-{x['scene']}-{x['tick']}"
                contexts.append(x)
                progress=True
            if not progress:
                break
        print(split,terrain,len(used),flush=True)
    assert before==digest([reference])
    return {"motor_hashes":before,"contexts":contexts}


def branch(sim,sensors,policy,context,corrected,physics):
    data=mujoco.MjData(sim.model)
    sim.restore(data,np.array(context["packed"]))
    last=np.asarray(context.get("last",context["previous"]),dtype=np.float32)
    history=tuple(np.asarray(v) for v in context["history"]) if context["history"] else None
    first=np.asarray(context["action"],dtype=np.float32)
    state={key:np.asarray(v) for key,v in context["state"].items()}
    actual,executed,delta=sensors.motor.apply(first,state["q"],corrected)
    length=0.
    work=0.
    velocity=0.
    slip=0.
    tilt=0.
    min_up=1.
    fallen=False
    points={}
    analytical=physics.evaluate(dict(state,target=executed))
    first_feedback=None
    for tick in range(1,HORIZONS[-1]+1):
        old=data.qpos[:2].copy()
        sim.step(data,actual)
        sample=sim.sense(data,last)
        subsequent,desired=motor_action(policy,sample,context["goal"],context["skill"],context["speed"])
        observed,history=sensors.observe(data,subsequent,actual,sample,history)
        if tick==1:
            first_feedback={
                "tilt_observed":float(observed["tilt"]),
                "tilt_predicted":float(analytical["tilt_next"]),
                "tilt_discrepancy":float(observed["tilt"]-analytical["tilt_next"]),
                "joint_tracking_mae_rad":float(np.abs(executed-observed["q"]).mean()),
                "actuator_tracking_mae_nm":float(np.abs(analytical["torque"]-data.actuator_force).mean()),
                "slip_observed_mps":float(observed["slip"]),
            }
        length+=float(np.linalg.norm(data.qpos[:2]-old))
        work+=sample.power*DT
        slip+=float(observed["slip"])
        tilt+=float(observed["tilt"])
        min_up=min(min_up,sample.up)
        velocity+=float(np.abs(observed["velocity"][0]-desired[0]))
        fallen|=sample.fallen
        if tick in HORIZONS:
            pos=np.linalg.norm(data.qpos[:2]-np.array(context["goal"][:2]))
            points[str(tick*20)]=dict(fall=bool(fallen),min_up=float(min_up),tilt=tilt/tick,
                                      velocity_error=velocity/tick,slip=slip/tick,distance=length,
                                      distance_to_local_goal=float(pos),work=work)
        last,actual=actual,subsequent
    return points,first_feedback,delta


def decoded_delta(reply,state):
    if not isinstance(reply,dict):
        return None
    delta=np.asarray(state["target"])-state["q"]
    if reply.get("decision")=="preserve":
        return delta
    if reply.get("decision")!="correct":
        return None
    try:
        if "corrected" in reply:
            return np.asarray(reply["corrected"],dtype=float)
        scale=np.asarray(reply["leg_scales"],dtype=float)
        offsets=np.asarray(reply["offsets"],dtype=float)
        if scale.shape==(4,) and offsets.shape==(12,) and np.isfinite(scale).all() and np.isfinite(offsets).all():
            return delta*np.repeat(np.clip(scale,.65,1.15),3) + np.clip(offsets,-.06,.06)
    except (KeyError,ValueError,TypeError,OverflowError):
        pass
    return None


def signed_control(difference,seed):
    # Permutation independently preserves the exact absolute vector magnitude before clipping.
    rng=np.random.default_rng(seed)
    return np.abs(difference)*rng.choice((-1.,1.),12)


def evaluate(reference,source,replies):
    from v26.physical import Correction,PhysicsError
    before=digest([reference])
    policy=motor_fn(reference)
    physics=Physics()
    arenas={}
    reports=[]
    for ctx in source:
        key=ctx["terrain"]
        if key not in arenas:
            sim=Arena(key)
            arenas[key]=sim,Sensors(sim)
        sim,sensors=arenas[key]
        state={k:np.asarray(v) for k,v in ctx["state"].items()}
        delta=state["target"]-state["q"]
        annotated=replies.get(ctx["id"],{})
        methods={"A":None,"B":classical(state,physics.evaluate(state))}
        for mode,response in annotated.items():
            correction=decoded_delta(response,state)
            if isinstance(response,dict) and "expression" in response:
                try:
                    recipe=response.get("profile")
                    equations=None if mode.startswith("C") else Physics(recipe) if recipe else physics
                    correction=Correction(response["expression"],equations).evaluate(state)
                except (ValueError,PhysicsError):
                    correction=None
            methods[mode]=correction
        anchor=methods.get("D",methods["B"])
        _,_,safe=sensors.motor.apply(np.asarray(ctx["action"],np.float32),state["q"],anchor)
        methods["I"]=delta+signed_control(safe-delta,ctx["scene"]*500+ctx["tick"])
        if "F" in methods:
            _,_,safe=sensors.motor.apply(np.asarray(ctx["action"],np.float32),state["q"],methods["F"])
            methods["I_program"]=delta+signed_control(safe-delta,ctx["scene"]*500+ctx["tick"]+1)
        for mode,correction in methods.items():
            points,feedback,new_delta=branch(sim,sensors,policy,ctx,correction,physics)
            change=new_delta-delta
            reports.append(dict(id=ctx["id"],mode=mode,terrain=key,stratum=ctx["case"],
                                valid=correction is not None or mode=="A",horizons=points,feedback=feedback,
                                proposed=delta.tolist(),executed_delta=new_delta.tolist(),
                                correction_mean=float(np.abs(change).mean()),correction_joint=np.abs(change).tolist()))
    assert before==digest([reference])
    return {"motor_hashes":before,"rows":reports}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference",type=Path,default=REFERENCE)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--collect",choices=("development","test"))
    cli.add_argument("--count",type=int,default=8)
    cli.add_argument("--terrains",nargs="+",default=TERRAINS)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--replies",type=Path)
    args=cli.parse_args()
    if args.collect:
        result=collect(args.reference,args.collect,args.count,args.terrains)
    else:
        states=json.loads(args.states.read_text())["contexts"]
        replies=json.loads(args.replies.read_text())["answers"] if args.replies else {}
        result=evaluate(args.reference,states,replies)
    record(args.out,result)

if __name__=="__main__":
    main()
