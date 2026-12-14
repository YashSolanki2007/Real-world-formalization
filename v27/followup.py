"""Fresh scenarios separate physical option selection from free numeric generation."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from v27.physics import execute,queried_fields
from v27.plant import ACTION_UNIT,CAP,GOAL_UNIT,Case,Motor,step
from v27.study import dataset,read,request,scorecase,write

LABELS=("A","B","C","D")
ARMS=("raw_choice","grounded_choice","wrong_choice","grounded_memory_choice","explicit_scalar")
ROLE=("Choose one listed physical actuator command for the described simulation. The options are existing "
      "commands, all within the same actuator limit. Favor the option whose actual outcome will come closest "
      'to the local objective. Use only the supplied information. Return JSON only, {"option":"A"}, or the '
      "corresponding one-letter label. You can keep the existing neural command by choosing its label. "
      "A modeled outcome is a physical estimate prior to execution.")


def alternatives(case,original,prior):
    p=case.physical
    run=execute(case,p,original)
    approx=run["ideal_action"]["value"]
    slope=execute(case,p,original+1.)["predicted"]["value"]-run["predicted"]["value"]
    if abs(slope)<1e-5:
        slope=execute(case,p,approx+1.)["predicted"]["value"]-execute(case,p,approx)["predicted"]["value"]
    memory=approx-prior["observed_minus_modeled"]/slope if abs(slope)>1e-5 else approx
    values=np.clip([original,(original+approx)/2.,approx,memory],-CAP[case.system],CAP[case.system])
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(case.name.encode()).digest()[:8],"little"))
    return {LABELS[j]:float(values[index]) for j,index in enumerate(rng.permutation(4))}


def inputs(rows):
    requests=[]
    meta={}
    for row in rows:
        case=Case(**row["case"])
        p=case.physical
        orig=row["original"]
        past=row["memory"]
        opts=alternatives(case,orig,past)
        meta[case.name]=opts
        label=next(k for k,v in opts.items() if abs(v-orig)<1e-9)
        for arm in ARMS:
            mode="wrong" if arm=="wrong_choice" else "base"
            key=f"{case.name}/{arm}"
            if arm=="explicit_scalar":
                view=queried_fields(case,p,orig,"D")
                unit=ACTION_UNIT.get(case.system,"N")
                view["unit_reminder"]=f"Output a command in {unit}; do not return an outcome in {GOAL_UNIT.get(case.system,'m/s^2')}."
                item=request(key,view)
                item["messages"][0]["content"]=("Return only JSON. This output is an actuator command, not a state "
                    'prediction. Choose {"decision":"correct","corrected_command":NUMBER,'
                    f'"unit":"{unit}"}} or {{"decision":"preserve"}}. '
                    "If a supplied ideal actuator command will reach the objective, copying that physical command "
                    "is allowed. Use the unit label to distinguish the derived acceleration or speed from the actuator command.")
                requests.append(item)
                continue
            view=queried_fields(case,p,orig,"A")
            view.update(original_option=label,options={})
            for opt,val in opts.items():
                values={"command":round(val,5)}
                if arm!="raw_choice":
                    pred=execute(case,p,val,mode)["predicted"]["value"]
                    if arm=="grounded_memory_choice":
                        pred+=past["observed_minus_modeled"]
                    values["predicted_outcome"]=round(pred,5)
                    values["estimated_absolute_goal_error"]=round(abs(pred-case.goal),5)
                view["options"][opt]=values
            if arm=="grounded_memory_choice":
                view["observed_past_experience"]=past
            item=request(key,view)
            item["messages"][0]["content"]=ROLE
            requests.append(item)
    return requests,meta


def score(rows,metadata,answers,motor,size):
    scores=[]
    for row in rows:
        case=Case(**row["case"])
        baseline=row["original"]
        choices=metadata[case.name]
        actual={label:step(case,case.physical,action)[1] for label,action in choices.items()}
        predicted={label:execute(case,case.physical,val)["predicted"]["value"] for label,val in choices.items()}
        for method in (*ARMS,"math_choice","math_memory_choice","choice_oracle","nominal"):
            raw=answers.get(case.name+"/"+method,{}).get("reply")
            r=raw if isinstance(raw,dict) else {}
            bounded=False
            valid=True
            if method=="choice_oracle":
                label=min(actual,key=lambda k:abs(actual[k]-case.goal))
                action=choices[label]
            elif method in ("math_choice","math_memory_choice"):
                offset=row["memory"]["observed_minus_modeled"] if method=="math_memory_choice" else 0.
                label=min(choices,key=lambda k:(abs(predicted[k]+offset-case.goal),abs(choices[k]-baseline)))
                action=choices[label]
            elif method=="nominal":
                action=baseline
            elif method=="explicit_scalar":
                value=r.get("corrected_command")
                valid=(r.get("decision")=="preserve" or r.get("decision")=="correct" and type(value) in (int,float)
                       and np.isfinite(value) and r.get("unit")==ACTION_UNIT.get(case.system,"N"))
                action=float(np.clip(value,-CAP[case.system],CAP[case.system])) if valid and r.get("decision")=="correct" else baseline
                bounded=valid and r.get("decision")=="correct" and value!=action
            else:
                label=r.get("option")
                valid=isinstance(label,str) and label in choices
                action=choices[label] if valid else baseline
            _,y=step(case,case.physical,action)
            trace,closed=scorecase(case,motor,action,False,"base")
            scores.append(dict(id=case.name,model=size,system=case.system,seed=case.seed,method=method,
                               valid=valid,bounded=bounded,action=action,changed=abs(action-baseline)>1e-5,
                               first_error=abs(y-case.goal),closed_error=closed,actual=y,goal=case.goal,
                               is_best_option=abs(y-case.goal)<=min(abs(z-case.goal) for z in actual.values())+1e-6))
    return scores


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","score"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--motor",type=Path,required=True)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--answers",type=Path)
    p.add_argument("--size",default="3B")
    args=p.parse_args()
    if args.phase=="prepare":
        dataset(args.data,4,args.motor,cohort=1)
        requests,meta=inputs(read(args.data)["cases"])
        write(args.out,requests)
        write(args.metadata,meta)
    else:
        motor=Motor(args.motor)
        source=read(args.data)
        assert source["motor_hash"]==motor.sha
        result=score(source["cases"],read(args.metadata),read(args.answers)["answers"],motor,args.size)
        assert Motor(args.motor).sha==motor.sha
        write(args.out,dict(rows=result,motor_hash=motor.sha))
