"""Generate matched requests and score physical decisions against actual rollouts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from v27.physics import ACTION_NAME, execute, queried_fields
from v27.plant import (ACTION_UNIT, CAP, DT, FAMILIES, GOAL_UNIT, SCENARIO_SEEDS,
                       Case, Motor, fit, make_case, step)

FIRST=("A","B","C","D","F","I","J","K","L","N")
SECOND=("E","F","I","J","L","N")
ALL=("A","B","C","D","E","F","G","H","I","J","K","L","N","Gm")
PROFILES={"J":"wrong","L":"missing","N":"numeric"}
ROLE=("You evaluate a proposed physical actuator command for a simulated system. Return only JSON. "
      "Use the supplied information and local objective to decide. Commands and observed physical outcomes differ. "
      "Preserve adequate commands. Make a correction only when it helps match the objective. "
      'Return {"decision":"correct","value": NUMBER} or {"decision":"preserve"} or '
      '{"decision":"abstain"} or {"decision":"ask","quantity":"actuator_limits"}. '
      "The value is the new actuator command in the original command's units. "
      'Optionally add "prediction": NUMBER for the expected outcome in the displayed outcome units. '
      "Treat incomplete effects as unknown unless previous measured evidence estimates them. "
      "There is no additional hidden state you can assume.")


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def replay(case,motor):
    """Observe a single earlier nominal command in the same physical episode."""
    p=case.physical.copy()
    if case.system=="impact":
        # Match a previous event in the same surface/contact regime.
        p["v"]=max(.05,p["v"]-.17)
        earlier=motor.action(case,p)
        _,observed=step(case,p,earlier)
        current=case.physical
        time="previous matched contact event"
    else:
        earlier=motor.action(case,p)
        current,observed=step(case,p,earlier)
        time="-0.02 s"
    e=execute(case,p,earlier)["predicted"]["value"]
    memo=dict(sample_id=case.name+"-prior",time=time,status="OBSERVED_AFTER_EXECUTION",
              issued_command=round(earlier,5),command_unit=ACTION_UNIT.get(case.system,"N"),
              modeled_outcome=round(e,5),observed_outcome=round(observed,5),
              observed_minus_modeled=round(observed-e,5),unit=GOAL_UNIT.get(case.system,"m/s^2"))
    return Case(case.name,case.system,case.seed,current,case.hidden,case.episode),memo


def dataset(path,count,motor_path,train=False,cohort=0):
    if train or not motor_path.exists():
        motor_path.parent.mkdir(parents=True,exist_ok=True)
        stats=fit(motor_path)
        write(path.parent/"nominal-fit.json",stats)
    motor=Motor(motor_path)
    selected=[]
    for sj,seed in enumerate(SCENARIO_SEEDS):
        rng=np.random.default_rng(270001+seed+17777*cohort)
        for kind in FAMILIES:
            for i in range(count):
                case=make_case(kind,rng,seed,i+count*sj+215*cohort)
                shifted,memory=replay(case,motor)
                selected.append({"case":asdict(shifted),"memory":memory,
                                 "original":motor.action(shifted,shifted.physical)})
    write(path,dict(cases=selected,motor_hash=motor.sha))


def request(key,content):
    return dict(key=key,messages=[{"role":"system","content":ROLE},
                                 {"role":"user","content":json.dumps(content,separators=(",",":"))}])


def known_assistance(query,case):
    return {
        "actuator_limits":{"range":[-CAP[case.system],CAP[case.system]],"unit":ACTION_UNIT.get(case.system,"N")},
        "sampling_interval":{"value":DT,"unit":"s"},
        "input_uncertainty":"Contact parameters are estimates; no further independent measurement was taken.",
    }.get(query,"The requested quantity is unavailable.")


def decision(reply,case,reference):
    command=reference
    result=reply if isinstance(reply,dict) else {}
    valid=False
    bounded=False
    status=result.get("decision","invalid")
    unit=ACTION_UNIT.get(case.system,"N")
    expected=ACTION_NAME.get(case.system,"applied_force")
    if result.get("unit",unit)!=unit or result.get("quantity",expected)!=expected and status!="ask":
        status="invalid"
    if status=="correct":
        value=result.get("value")
        if type(value) in (float,int) and np.isfinite(value):
            command=float(np.clip(value,-CAP[case.system],CAP[case.system]))
            bounded=(command!=value)
            valid=True
        else:
            status="invalid"
    elif status in ("preserve","abstain","ask"):
        valid=True
    prediction=result.get("prediction")
    if type(prediction) not in (float,int) or not np.isfinite(prediction) or abs(prediction)>1000:
        prediction=None
    return {"action":command,"decision":status,"valid":valid,"bounded":bounded,"prediction":prediction,
            "requested":result.get("quantity") if status=="ask" else None}


def views(kind):
    representation="D" if kind in ("E","F","J","L","N") else kind
    return representation,PROFILES.get(kind,"base")


def initial(items):
    requests=[]
    for row in items:
        case=Case(**row["case"])
        for kind in FIRST:
            rep,mode=views(kind)
            view=queried_fields(case,case.physical,row["original"],rep,mode)
            if kind=="F":
                view["observed_past_experience"]=row["memory"]
            requests.append(request(case.name+"/"+kind,view))
    return requests


def second(items,answers):
    out=[]
    for row in items:
        case=Case(**row["case"])
        for kind in (*SECOND,"A","B","C","D","K"):
            first="D" if kind=="E" else kind
            old=decision(answers.get(case.name+"/"+first,{}).get("reply"),case,row["original"])
            if kind not in SECOND and old["decision"]!="ask":
                continue
            rep,mode=views(kind)
            view=queried_fields(case,case.physical,row["original"],rep,mode)
            view["previous_answer"]={"proposed_command":round(old["action"],6),"status":old["decision"]}
            if kind in SECOND:
                e=execute(case,case.physical,old["action"],mode)
                view["POST_CORRECTION_EVALUATION"]={
                    "proposal":round(old["action"],6),"estimated_outcome":round(e["predicted"]["value"],6),
                    "local_objective":round(case.goal,6),"outcome_unit":GOAL_UNIT.get(case.system,"m/s^2"),
                    "status":"PHYSICALLY_ESTIMATED",
                    "note":"Re-evaluation is a modeled effect, before actual execution. Preserve here keeps your previous proposal.",
                }
            if kind=="F":
                view["observed_past_experience"]=row["memory"]
            if old["requested"]:
                name=old["requested"] if isinstance(old["requested"],str) else ""
                view["available_information"]=known_assistance(name,case)
            out.append(request(case.name+"/"+kind,view))
    return out


def scorecase(case,motor,initial,physical,mode,observed_adjustment=None):
    p=case.physical.copy()
    diff=initial-motor.action(case,p)
    count=1 if case.system=="impact" else 10
    errors=[]
    measured=[]
    old_sha=motor.sha
    for _ in range(count):
        action=float(np.clip(motor.action(case,p)+diff,-CAP[case.system],CAP[case.system]))
        if physical:
            calc=execute(case,p,action,mode)
            estimate=calc["ideal_action"]["value"]
            if observed_adjustment is not None:
                shift=execute(case,p,action+1.,mode)["predicted"]["value"]-calc["predicted"]["value"]
                if abs(shift)>1e-5:
                    estimate-=observed_adjustment/shift
            action=float(np.clip(estimate,-CAP[case.system],CAP[case.system]))
        p,y=step(case,p,action)
        measured.append(y)
        errors.append(abs(y-case.goal))
    assert motor.sha==old_sha
    return measured,float(np.mean(errors))


def evaluated(items,motor,answers,post,size):
    scores=[]
    for row in items:
        case=Case(**row["case"])
        p=case.physical
        original=row["original"]
        before=execute(case,p,original)["predicted"]["value"]
        for kind in ALL:
            mode=PROFILES.get(kind,"base")
            first="D" if kind=="E" else kind
            r=decision(answers.get(case.name+"/"+first,{}).get("reply"),case,original)
            additional=post.get(case.name+"/"+kind,{}).get("reply")
            if case.name+"/"+kind in post:
                nxt=decision(additional,case,r["action"])
                if nxt["valid"] and nxt["decision"] in ("preserve","correct"):
                    if nxt["prediction"] is None:
                        nxt["prediction"]=r["prediction"]
                    r=nxt
                elif nxt["valid"] and nxt["decision"]=="abstain":
                    r=decision({"decision":"abstain"},case,original)
            physical=kind in ("G","Gm")
            shift=None
            if physical or kind=="H":
                input_action=original
                if physical:
                    calc=execute(case,p,original)
                    input_action=calc["ideal_action"]["value"]
                    if kind=="Gm":
                        shift=row["memory"]["observed_minus_modeled"]
                        gradient=execute(case,p,original+1.)["predicted"]["value"]-before
                        if abs(gradient)>1e-5:
                            input_action-=shift/gradient
                input_action=float(np.clip(input_action,-CAP[case.system],CAP[case.system]))
                r=dict(action=input_action,decision="deterministic",valid=True,bounded=False,prediction=None)
            action=r["action"]
            final=execute(case,p,action,mode)
            # Forward validation of all methods is for scoring. Only the post-pass variants see it.
            end,y=step(case,p,action)
            observed,closed=scorecase(case,motor,action,physical,mode,shift)
            err=abs(y-case.goal)
            scores.append(dict(id=case.name,seed=case.seed,system=case.system,episode=case.episode,
                               model=size,method=kind,original=original,goal=case.goal,
                               observed=y,first_error=err,closed_error=closed,closed_trace=observed,
                               changed=abs(action-original)>1e-5,estimated=final["predicted"]["value"],
                               estimate_error=abs(final["predicted"]["value"]-y),
                               prediction_error=None if r["prediction"] is None else abs(r["prediction"]-y),
                               observed_discrepancy=y-final["predicted"]["value"],
                               equation_dependencies=final["predicted"]["dependencies"],**r))
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("data","initial","second","score"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--motor",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--answers",type=Path)
    p.add_argument("--post",type=Path)
    p.add_argument("--size",default="3B")
    p.add_argument("--count",type=int,default=7)
    args=p.parse_args()
    if args.phase=="data":
        dataset(args.data,args.count,args.motor)
        return
    data=read(args.data)
    if args.phase=="initial":
        write(args.out,initial(data["cases"]))
    elif args.phase=="second":
        write(args.out,second(data["cases"],read(args.answers)["answers"]))
    else:
        motor=Motor(args.motor)
        assert motor.sha==data["motor_hash"]
        out=evaluated(data["cases"],motor,read(args.answers)["answers"],read(args.post)["answers"],args.size)
        assert motor.sha==Motor(args.motor).sha
        write(args.out,{"motor_hash":motor.sha,"rows":out})


if __name__=="__main__":
    main()
