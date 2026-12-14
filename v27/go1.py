"""A gated Go1 physical-quantity pilot using a damped local kinematic inverse."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from v25.data import REFERENCE
from v25.deploy import digest
from v25.physics import Program
from v25.world import Arena
from v26.audit import branch, motor_fn
from v26.physical import Physics, Sensors
from v27.study import read, write

GOAL=.045
BOUND=.12
ROLE=("You are evaluating one swing foot of a frozen quadruped motor in simulation. The local objective is "
      "to keep the swing toe above the minimum ground clearance while preserving the rest of the gait. "
      "The command is a desired upward toe displacement in metres during the requested joint motion. "
      "It is not an observed movement. Preserve adequate actions or when there is insufficient evidence. "
      'Return only JSON {"decision":"correct","value": NUMBER} in metres or {"decision":"preserve"} or '
      '{"decision":"abstain"}. The authoring controller uses a bounded damped inverse Jacobian.')
DSL="""INPUT current_clearance[m]
INPUT delta[rad]:3
INPUT jacobian[m/rad]:3
INPUT clearance_limit[m]
EXACT projected[m] = dot(jacobian,delta)
APPROXIMATE prospective_clearance[m] = current_clearance + projected + ?
EXACT clearance_margin[m] = prospective_clearance - clearance_limit
UNKNOWN real_displacement[m] = ?"""
KINEMATICS=Program(DSL)


def values(ctx,leg,delta):
    q=ctx["state"]
    ids=slice(leg*3,leg*3+3)
    return dict(current_clearance=np.asarray(q["gaps"][leg]),delta=delta[ids],
                jacobian=np.asarray(q["vertical_jacobian"])[leg,ids],clearance_limit=np.asarray(GOAL))


def predict(ctx,leg,delta):
    data=values(ctx,leg,delta)
    return {name:float(v) for name,v in KINEMATICS(data).items() if name!="real_displacement"}


def inverse(ctx,leg,value,original):
    if value is None:
        return original
    data=values(ctx,leg,original)
    jac=data["jacobian"]
    ids=slice(3*leg,3*leg+3)
    correction=(value-float(jac@original[ids]))*jac/(float(jac@jac)+.025**2)
    out=original.copy()
    out[ids]+=np.clip(correction,-.06,.06)
    return out


def prepare(folder,raw):
    cases=[]
    requests=[]
    for ctx in raw["contexts"]:
        if ctx["terrain"] not in ("flat","uneven","low","mild","steep","combined","patches","slope9"):
            continue
        s=ctx["state"]
        candidates=[i for i,z in enumerate(s["stance"]) if z<.5]
        if not candidates:
            continue
        leg=min(candidates,key=lambda i:s["gaps"][i])
        raw_delta=np.asarray(s["target"])-s["q"]
        base=predict(ctx,leg,raw_delta)
        out=dict(leg=("FR","FL","RR","RL")[leg],stance=s["stance"],toe_clearance_m=s["gaps"],
                 gyro_rad_per_s=s["gyro"],tilt=s["tilt"],local_objective_min_toe_clearance_m=GOAL,
                 joint_positions_rad=s["q"],joint_velocities_rad_s=s["qd"],commanded_joint_deltas_rad=raw_delta.tolist(),
                 sensor_slope_probe=s["rise"],stance_slip_mps=s["slip"],
                 local_vertical_jacobian=values(ctx,leg,raw_delta)["jacobian"].tolist(),
                 original_commanded_toe_displacement_m=round(base["projected"],5))
        common=dict(system="position-controlled quadruped on a rigid surface, with intermittent foot contact",
                    measured=out)
        for method in ("A","D"):
            view=dict(common)
            if method=="D":
                view["KINEMATICALLY_EVALUATED"]={**base,"unit":"m","status":"approximate_world_outcome",
                                                "real_displacement":{"status":"UNKNOWN"}}
            requests.append(dict(key=ctx["id"]+"/"+method,
                                 messages=[{"role":"system","content":ROLE},
                                           {"role":"user","content":json.dumps(view,separators=(",",":"))}]))
        cases.append(dict(context=ctx,leg=leg,measurements=common,prediction=base))
    write(folder/"go1-cases.json",cases)
    write(folder/"go1-first-requests.json",requests)


def proposal(raw):
    if not isinstance(raw,dict):
        return None
    guess=raw.get("value")
    if raw.get("decision")=="correct" and type(guess) in (float,int) and np.isfinite(guess):
        return float(np.clip(guess,-BOUND,BOUND))
    return None


def choice_inputs(cases):
    requests=[]
    mechanics={}
    for row in cases:
        case=row["context"]
        nominal=row["prediction"]
        leg=row["leg"]
        soft=max(0.,-nominal["clearance_margin"])
        values=(nominal["projected"],nominal["projected"] + .5*soft,nominal["projected"] + soft)
        seed=case["scene"]*1000+case["tick"]
        ordering=np.random.default_rng(seed).permutation(3)
        candidates={k:float(values[i]) for k,i in zip("ABC",ordering)}
        original=next(k for k,v in candidates.items() if v==values[0])
        original_delta=np.asarray(case["state"]["target"])-case["state"]["q"]
        mechanics[case["id"]]=candidates
        for mode in ("A","E"):
            cmd={}
            for label,v in candidates.items():
                data={"requested_vertical_toe_displacement_m":round(v,5)}
                if mode=="E":
                    guess=predict(case,leg,inverse(case,leg,v,original_delta))
                    data["post_inverse_estimated_clearance_m"]=round(guess["prospective_clearance"],5)
                    data["estimated_deficit_m"]=round(max(0.,-guess["clearance_margin"]),5)
                cmd[label]=data
            input_values=dict(row["measurements"],original_option=original,options=cmd)
            # All candidates are re-evaluated after the bounded inverse; the best is still empirical.
            role=("Choose a listed Go1 swing-foot command for the minimum clearance objective. Prefer the "
                  "original command if it already achieves the local objective, or when extra rise has no "
                  "physical justification. Avoid excess lift. Predictions show approximate commanded-motion "
                  'clearance, not achieved motion. Return only {"option":"A"}, or B or C.')
            requests.append(dict(key=case["id"]+"/"+mode,messages=[{"role":"system","content":role},
                                  {"role":"user","content":json.dumps(input_values,separators=(",",":"))}]))
    return requests,mechanics


def choice_score(folder,cases,inference,options,reference):
    generated={}
    second={}
    format_counts={"A":{"structured":0,"literal_enum":0,"invalid":0},
                   "E":{"structured":0,"literal_enum":0,"invalid":0}}
    for key,labels in options.items():
        for mode in ("A","E"):
            answer=inference["answers"][key+"/"+mode]
            response=answer["reply"]
            name=response.get("option") if isinstance(response,dict) else None
            if isinstance(name,str) and name in labels:
                format_counts[mode]["structured"]+=1
            elif answer["raw"].strip() in labels:
                # A single exact enum label carries the same information as the JSON field.
                name=answer["raw"].strip()
                format_counts[mode]["literal_enum"]+=1
            else:
                format_counts[mode]["invalid"]+=1
            value=labels[name] if isinstance(name,str) and name in labels else None
            stub={"reply":{"decision":"preserve"} if value is None else {"decision":"correct","value":value}}
            if mode=="A":
                generated[key+"/A"]=stub
                generated[key+"/D"]={"reply":{"decision":"preserve"}}
            else:
                second[key+"/E"]=stub
    score(folder,cases,{"answers":generated},{"answers":second},reference,choice=True)
    write(folder/"go1-response-format.json",format_counts)


def refine(folder,cases,first):
    requests=[]
    for row in cases:
        ctx=row["context"]
        key=ctx["id"]
        leg=row["leg"]
        s=ctx["state"]
        orig=np.asarray(s["target"])-s["q"]
        base=proposal(first["answers"][key+"/D"]["reply"])
        follow=base if base is not None else row["prediction"]["projected"]
        delta=inverse(ctx,leg,follow,orig)
        evaluation=predict(ctx,leg,delta)
        view=dict(row["measurements"],first_physics=row["prediction"],last_proposal_m=follow,
                  post_inverse_physics=evaluation,
                  note="Preserve now keeps the previous proposal. The post-inverse clearance is a kinematic estimate.")
        requests.append(dict(key=key+"/E",messages=[{"role":"system","content":ROLE},
                                     {"role":"user","content":json.dumps(view,separators=(",",":"))}]))
    write(folder/"go1-post-requests.json",requests)


def score(folder,cases,first,post,reference,choice=False):
    before=digest([reference])
    policy=motor_fn(reference)
    arenas={}
    reports=[]
    physics=Physics()
    for row in cases:
        ctx=row["context"]
        kind=ctx["terrain"]
        if kind not in arenas:
            sim=Arena(kind)
            arenas[kind]=sim,Sensors(sim)
        sim,sensors=arenas[kind]
        leg=row["leg"]
        key=ctx["id"]
        state=ctx["state"]
        baseline=np.asarray(state["target"])-state["q"]
        nominal=row["prediction"]
        a=proposal(first["answers"][key+"/A"]["reply"])
        d=proposal(first["answers"][key+"/D"]["reply"])
        follow=post["answers"][key+"/E"]["reply"]
        e=proposal(follow)
        if e is None and (not isinstance(follow,dict) or follow.get("decision")!="abstain"):
            e=d
        target=nominal["projected"]+max(0.,-nominal["clearance_margin"])
        anchor=inverse(ctx,leg,e,baseline)
        signs=np.random.default_rng(ctx["scene"]*1000+ctx["tick"]).choice((-1.,1.),12)
        options={"H":baseline,"A":inverse(ctx,leg,a,baseline),"D":inverse(ctx,leg,d,baseline),
                 "E":anchor,"G":inverse(ctx,leg,target,baseline),"random":baseline+abs(anchor-baseline)*signs}
        if choice:
            del options["D"]
        for method,requested_delta in options.items():
            data=mujoco.MjData(sim.model)
            sim.restore(data,np.asarray(ctx["packed"]))
            raw_action=np.asarray(ctx["action"],dtype=np.float32)
            action,_,delta=sensors.motor.apply(raw_action,np.asarray(state["q"]),requested_delta)
            sim.step(data,action)
            toes=data.site_xpos[sim.toes[leg]]
            clearance=float(toes[2]-.025-sim.terrain_height(data,toes[:2]))
            estimate=predict(ctx,leg,delta)
            horizons,feedback,_=branch(sim,sensors,policy,ctx,requested_delta,physics)
            reports.append(dict(id=key,terrain=kind,method=method,leg=leg,changed=bool(np.max(abs(delta-baseline))>1e-7),
                                commanded_displacement=estimate["projected"],observed_clearance=clearance,
                                clearance_deficit=max(0.,GOAL-clearance),
                                predicted_clearance=estimate["prospective_clearance"],
                                tracking=feedback["joint_tracking_mae_rad"],horizons=horizons))
    assert before==digest([reference])
    write(folder/"go1-scores.json",dict(rows=reports,motor_hashes=before,choice_interface=choice))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","refine","score","choice-prepare","choice-score"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--states",type=Path,default=Path("results/v26_h200/test-states.json"))
    p.add_argument("--reference",type=Path,default=REFERENCE)
    args=p.parse_args()
    if args.phase=="prepare":
        prepare(args.root,read(args.states))
    elif args.phase=="choice-prepare":
        prepare(args.root,read(args.states))
        inputs,opts=choice_inputs(read(args.root/"go1-cases.json"))
        write(args.root/"go1-option-requests.json",inputs)
        write(args.root/"go1-options.json",opts)
    elif args.phase=="choice-score":
        choice_score(args.root,read(args.root/"go1-cases.json"),read(args.root/"go1-option-inference.json"),
                     read(args.root/"go1-options.json"),args.reference)
    elif args.phase=="refine":
        refine(args.root,read(args.root/"go1-cases.json"),read(args.root/"go1-first.json"))
    else:
        score(args.root,read(args.root/"go1-cases.json"),read(args.root/"go1-first.json"),read(args.root/"go1-post.json"),args.reference)
