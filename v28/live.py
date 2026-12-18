"""Two live environment changes with measured deployment delays and fenced feedback."""

import argparse
from dataclasses import asdict,replace
import math
from pathlib import Path

import numpy as np

from v28.physics import discrepancy,evaluate,prediction
from v28.plant import CAP,DT,NOMINAL,Case,Motor,draw,evolve
from v28.study import actuator,estimate_goal,inverse,profile,read,req,split_program,write

METHODS=("A","K","F","G","G_previous","G_related","H")


def segment(case,motor,q,v,start,ticks,method,answer=None,memo=None,trace=False):
    q,v=np.array(q),np.array(v)
    alias="E" if method=="F" else "G" if method.startswith("G_") else method
    raw=answer.get("raw") if answer is not None else None
    _,program,status=split_program(raw,case,alias,memo)
    # Replay measured generation latency, during which the motor keeps operating.
    delay=0 if answer is None else min(ticks,math.ceil(answer["latency_s"]/DT))
    p=case.physics
    goal=np.asarray(case.goal)
    frames=[]
    errors=[]
    n=0
    fallback=None
    for step in range(ticks):
        t=start+DT*step
        original=motor.command(case,q,v)
        action=original
        if method=="H":
            action=inverse(case,p,q,v,t,original,"complete")
        elif method!="A" and step>=delay and program is not None and fallback is None:
            try:
                proposed=actuator(case,p,q,v,t,original,alias,program,memo)
                if not np.isfinite(proposed).all():
                    raise ValueError("Invalid command")
                action=np.clip(proposed,-CAP[case.system],CAP[case.system])
                if step==delay:
                    intent=estimate_goal(case,q,v)
                    pre=prediction(case,p,q,v,t,original,profile(alias))
                    post=prediction(case,p,q,v,t,action,profile(alias))
                    if float(np.abs(post-intent).mean())>float(np.abs(pre-intent).mean())+.008:
                        action=original
                        fallback="modeled regression"
            except (FloatingPointError,ValueError,OverflowError):
                action=original
                fallback="invalid execution"
        n+=int(np.max(abs(action-original))>1e-5)
        q0,v0=q,v
        q,v=evolve(case,p,q,v,t,action)
        error=float(np.mean(abs(v-goal)))
        errors.append(error)
        if trace:
            mode=profile(alias)
            _,quantities,_=evaluate(case,p,q0,v0,t,original,mode)
            frames.append(dict(t=t,q=q.tolist(),v=v.tolist(),u=action.tolist(),original=original.tolist(),
                               predicted=prediction(case,p,q0,v0,t,action,mode).tolist(),error=error,
                               grade=quantities.get("grade_force",0.),drag=quantities.get("drag_force",0.),
                               friction=quantities.get("friction_force",0.),program=raw if step>=delay else None,
                               modeled=mode,true_angle=case.physics.get("angle",0.),waiting=step<delay,
                               program_active=program is not None and step>=delay and fallback is None))
    return dict(id=case.id,method=method,final_q=q.tolist(),final_v=v.tolist(),goal=case.goal,
                delay_seconds=delay*DT,measured_decode_s=answer["latency_s"] if answer is not None else 0.,
                tracking_mae=float(np.mean(errors)),final_mae=float(np.mean(errors[-20:])),
                changed=n,status=status,fallback=fallback,frames=frames)


def prepare(folder,motor):
    examples=[]
    commands=[]
    for seed in (17,29,43):
        for i in (0,3,6,9):
            c=draw("block",seed,i,cohort=8,profile="slope")
            nominal=replace(c,physics=NOMINAL["block"].copy())
            before=segment(nominal,motor,c.q,c.v,0.,28,"A",trace=True)
            examples.append(dict(stage1_case=asdict(c),prefix=before))
            for name in ("K","E"):
                commands.append(req(c,motor,name,np.asarray(before["final_q"]),np.asarray(before["final_v"]),
                                    start1(),identifier=c.id))
    write(folder/"live-examples.json",examples)
    write(folder/"live-stage1-requests.json",commands)


def start1():
    return 28*DT


def observed_memo(case,motor,q,v,time,source):
    action=motor.command(case,q,v)
    _,observed=evolve(case,case.physics,q,v,time,action)
    pred=prediction(case,case.physics,q,v,time,action,"omit_one")
    delta=discrepancy(case,case.physics,q,v,time,action,observed,"omit_one")
    return dict(origin=source,time=time,original=action.tolist(),observed_velocity=observed.tolist(),
                predicted_velocity=pred.tolist(),disturbance_actuator=delta.tolist(),
                note="Observed outcome of an executed command under a named prior context.")


def stage2(folder,motor):
    batch=read(folder/"live-examples.json")
    first=read(folder/"live-stage1-inference.json")["answers"]
    output=[]
    prompts=[]
    t0=start1()
    duration=120
    t1=t0+duration*DT
    previous=[]
    for j,item in enumerate(batch):
        c=Case(**item["stage1_case"])
        before=item["prefix"]
        prefix={m:segment(c,motor,before["final_q"],before["final_v"],t0,duration,m,first.get(c.id+"/"+alias),
                          trace=(j<6))
                for m,alias in (("A","A"),("F","E"),("K","K"),("H","H"))}
        last=prefix["F"]
        related=observed_memo(c,motor,last["final_q"],last["final_v"],t1-DT,"earlier slope-only regime")
        changed=draw("block",c.seed,4+j%7,cohort=8,profile="composition")
        nextp=changed.physics.copy()
        nextp["angle"]=c.physics["angle"]
        second=replace(c,id=c.id+"-event2",physics=nextp,shift="live_added_drag_friction_mass")
        q=np.asarray(last["final_q"])
        v=np.asarray(last["final_v"])
        current=observed_memo(second,motor,q,v,t1,"first executed nominal command after second change")
        q,v=evolve(second,nextp,q,v,t1,motor.command(second,q,v))
        pastmemo=previous[(j-1)%len(previous)] if previous else None
        previous.append(dict(current,origin="previous matched episode with a different block"))
        output.append(dict(case=asdict(second),q=q.tolist(),v=v.tolist(),time=t1+DT,prefix=prefix,
                           nominal=item["prefix"],memo={"G":current,"G_related":related,"G_previous":pastmemo}))
        for name,alias,tag in (("F","E",None),("K","K",None),("G","G",current),("G_related","G",related),
                              ("G_previous","G",pastmemo)):
            if name=="G_previous" and pastmemo is None:
                continue
            item=req(second,motor,alias,q,v,t1+DT,identifier=second.id,memo=tag)
            item["key"]=second.id+"/"+name
            prompts.append(item)
    write(folder/"live-transition-pairs.json",output)
    write(folder/"live-stage2-requests.json",prompts)


def finish(folder,motor):
    previous=read(folder/"live-transition-pairs.json")
    second=read(folder/"live-stage2-inference.json")["answers"]
    before=motor.hash
    out=[]
    for j,item in enumerate(previous):
        c=Case(**item["case"])
        ending={}
        for m in METHODS:
            one=second.get(c.id+"/"+m)
            if one is None and m not in ("A","H"):
                continue
            ending[m]=segment(c,motor,item["q"],item["v"],item["time"],120,m,one,item["memo"].get(m),trace=(j<6))
        out.append(dict(id=c.id,nominal=item["nominal"],first=item["prefix"],second=ending,
                        first_angle=c.physics["angle"],second_environment=c.physics))
    write(folder/"live-scores.json",dict(motor_hash=before,rows=out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","stage2","finish"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--motor",type=Path,required=True)
    a=p.parse_args()
    motor=Motor(a.motor)
    {"prepare":prepare,"stage2":stage2,"finish":finish}[a.phase](a.out,motor)
    assert Motor(a.motor).hash==motor.hash
