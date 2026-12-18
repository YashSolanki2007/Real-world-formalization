"""Matched zero-shot environment interventions and continuous deployment of authored programs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from v25.physics import PhysicsError
from v28.correction import Compiler,pattern,type_terms
from v28.physics import base_inputs,discrepancy,evaluate,graph,prediction,program_source,schema,selected
from v28.plant import CAP,DIMENSIONS,DT,FAMILIES,HORIZON,NOMINAL,SEMANTICS,UNITS,Case,Motor,evolve,fit,make_cases,requested

FIRST=("B","C","D","R","E","K","L","J","P","Q","W","G","I")
METHODS=("A","B","C","D","R","E","F","G","H","I","J","K","L","P","Q","W","Hm")
PROFILES={"K":"stale","J":"wrong_structure","P":"omit_one","Q":"omit_many","W":"wrong_coefficient",
          "G":"omit_one","Hm":"omit_one"}
GRAMMAR=("R","E","F","G","J","K","L","P","Q","W")
ROOT_ROLE=("You write a mathematical correction of an existing frozen actuator controller for simulation. "
           "Use the local physical objective and measured quantities. Do not plan a task. "
           "A measured or predicted motion is not an actuator command. "
           "Preserve adequate motor commands. Use the physical effects of the updated environment to correct an inadequate one. "
           "Return only your requested correction. A reusable expression can adapt as its input measurements change.")


def write(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def profile(method):
    return PROFILES.get(method,"complete")


def active(case):
    n=DIMENSIONS[case.system]
    expected=np.asarray(case.goal)
    q,v=np.asarray(case.q),np.asarray(case.v)
    return q,v,expected,n


def fmt(x):
    return round(float(x),6)


def estimate_goal(case,q,v):
    return np.asarray(case.goal) if case.system=="impact" else v+DT*requested(case,v)


def memory(case,motor,kind="current"):
    q,v,_,_=active(case)
    sample_q=q-.04
    sample_v=v-.09
    p=case.physics if kind=="current" else NOMINAL[case.system]
    original=motor.command(case,sample_q,sample_v)
    # Historical feedback requests sampled one coarse tick before the arm rollout integrator was refined.
    _,observed=evolve(case,p,sample_q,sample_v,-DT,original,refined=False)
    predicted=prediction(case,p,sample_q,sample_v,-DT,original,"omit_one")
    d=discrepancy(case,p,sample_q,sample_v,-DT,original,observed,"omit_one")
    return dict(origin=kind,time=-DT,original=original.tolist(),predicted_velocity=predicted.tolist(),
                observed_velocity=observed.tolist(),disturbance_actuator=d.tolist(),
                note="Difference inferred from a previous observed response with the incomplete blueprint.")


def symbols(case,method):
    keep=schema(case.system).copy()
    if method not in ("R","B","C"):
        g,units=graph(case.system,profile(method))
        keep.update({r.name:units[r.name] for r in g.graph if r.mode!="UNKNOWN"})
    if method=="G":
        keep.update({f"observed_extra{i}":UNITS[case.system] for i in range(DIMENSIONS[case.system])})
    return keep


def law_names(case,mode):
    g,_=graph(case.system,mode)
    return "\n".join(line for line in program_source(case.system,mode).splitlines() if not line.startswith("INPUT"))


def symbol_values(case,p,q,v,t,u,method,memo=None,needs=None):
    initial=base_inputs(case,p,q,v,t,u,"complete")
    if method not in ("R","B","C"):
        if needs is None:
            _,values,_=evaluate(case,p,q,v,t,u,profile(method))
            initial.update(values)
        else:
            _,outs=graph(case.system,profile(method))
            derived=tuple(k for k in needs if k in outs)
            if derived:
                initial.update(selected(case,p,q,v,t,u,profile(method),derived))
        # Commands and measured inputs retain their original observations.
    if method=="G":
        initial.update({f"observed_extra{i}":val for i,val in enumerate(memo["disturbance_actuator"])})
    return initial


def describe(case,q,v,t,command,method,memo):
    p=case.physics
    system=case.system
    unit=UNITS[system]
    mode=profile(method)
    raw=base_inputs(case,p,q,v,t,command,"complete")
    model={"system":SEMANTICS[system],
           "measured":{k:[fmt(x),schema(system)[k]] for k,x in raw.items() if not k.startswith(("u","target_a","goal"))},
           "commanded":{f"u{i}":[fmt(x),unit] for i,x in enumerate(command)},
           "local_objective":{f"goal{i}":[fmt(x),"rad/s" if system=="arm" else "m/s"] for i,x in enumerate(case.goal)},
           "desired_acceleration_for_feedback":{
               f"target_a{i}":[fmt(x),"rad/s^2" if system=="arm" else "m/s^2"]
               for i,x in enumerate(requested(case,v))
           } if system!="impact" else {},
           "actuator_bounds":[-CAP[system],CAP[system]]}
    if method!="L":
        model["nominal_environment"]={k:fmt(x) for k,x in NOMINAL[system].items()}
        if method not in ("R","B"):
            model["nominal_relationships"]={
                "block":"applied force minus kinetic friction drives acceleration; the motor learned with zero incline and no drag",
                "spring":"applied force minus linear spring and damper drives acceleration",
                "impact":"an impulse changes momentum of the single controlled cart",
                "arm":"nominal link inertia, gravity, and damping determine joint response",
                "coupled":"each uncoupled cart has a support spring and passive damper",
            }[system]
    if method not in ("R","B"):
        mb,terms,units=evaluate(case,p,q,v,t,command,mode)
        model["current_blueprint"]=law_names(case,mode)
        model["blueprint_assigned_parameters"]={k:fmt(mb[k]) for k in NOMINAL[system]}
        if method!="C":
            g,_=graph(system,mode)
            model["executed_physics"]={x.name:dict(value=None if x.mode=="UNKNOWN" else fmt(terms[x.name]),
                                   unit=units[x.name],status=("UNKNOWN" if x.mode=="UNKNOWN" else "EXACTLY_COMPUTED"
                                   if x.mode=="EXACT" else "APPROXIMATELY_ESTIMATED"),depends=g.dependencies[x.name])
                                   for x in g.graph}
            model["decision_brief"]={
                f"u{i}":{"original_command":fmt(command[i]),"prediction":fmt(terms[f"predicted{i}"]),
                         "desired_outcome":fmt(case.goal[i] if system=="impact" else requested(case,v)[i])}
                for i in range(DIMENSIONS[system])}
    if method=="G":
        model["observed_past_experience"]=memo
    return model


def candidates(case,p,q,v,t,u):
    h=inverse(case,p,q,v,t,u,"complete")
    options=[u,.5*(u+h),h]
    rng=np.random.default_rng(17+int.from_bytes(hashlib.sha256(case.id.encode()).digest()[:6],"big"))
    return {l:list(map(float,options[i])) for l,i in zip("ABC",rng.permutation(3))}


def req(case,motor,method,q=None,v=None,time=0.,identifier=None,memo=None,prior=None):
    if q is None: q=np.asarray(case.q)
    if v is None: v=np.asarray(case.v)
    command=motor.command(case,q,v)
    dim=DIMENSIONS[case.system]
    asked=describe(case,q,v,time,command,method,memo)
    risk=None
    if method in GRAMMAR:
        names=symbols(case,method)
        risk=pattern(names,UNITS[case.system],dim)
        asked["language"]={
            "statement":"u0 KEEP, u0 ADD expression, u0 SET expression, or u0 SCALE factor",
            "multi_actuator":"Issue one statement for each available actuator in order. Use a semicolon between statements.",
            "valid_algebra":"An expression is a signed sum of named actuator-unit terms and allowed products. "
                "Scalar multipliers are permitted. Can add a guard, for example u0 IF v0 < goal0 THEN ADD expression.",
            "actuator_terms":type_terms(names,UNITS[case.system]),
            "note":"KEEP takes no value. SET replaces the entire command. ADD preserves the original contribution "
                   "and adjusts it for the changed environment. Favor a short expression that accounts for each "
                   "force or torque only once. Compare the desired outcome to the prediction for the original command. "
                   "Output a single line.",
        }
    elif method=="I":
        opts=candidates(case,case.physics,q,v,time,command)
        asked["options"]={k:{"command":v0,"estimated_velocity":prediction(case,case.physics,q,v,time,np.asarray(v0),"complete").tolist()}
                          for k,v0 in opts.items()}
        asked["output"]="Return a single letter, A or B or C, for the selected option."
        risk=r"[ABC]"
    else:
        asked["output"]='Return only JSON with field "command" as a list of new actuator values, or {"keep":true}.'
    if prior:
        asked["verification_of_previous_program"]=prior
    key=(identifier or case.id)+"/"+method
    return dict(key=key,seed=case.seed,grammar=risk,messages=[dict(role="system",content=ROOT_ROLE),
                dict(role="user",content=json.dumps(asked,separators=(",",":")))])


def split_program(raw,item,method,memo=None):
    if raw is None:
        return None,None,"missing"
    n=DIMENSIONS[item.system]
    if method in GRAMMAR:
        try:
            c=Compiler(raw.strip(),symbols(item,method),UNITS[item.system],n)
            return raw.strip(),c,"valid"
        except (ValueError,OverflowError,TypeError,RecursionError):
            return raw,None,"invalid"
    if method=="I":
        return raw,raw.strip() if raw.strip() in "ABC" and len(raw.strip())==1 else None,"selection"
    if method in ("B","C","D"):
        try:
            value=json.loads(raw)
            if value.get("keep") is True:
                return raw,"keep","valid"
            x=np.asarray(value.get("command"),dtype=float)
            if x.shape==(n,) and np.isfinite(x).all():
                return raw,x,"valid"
        except (ValueError,TypeError,AttributeError,OverflowError):
            pass
    return raw,None,"invalid"


def actuator(case,p,q,v,t,original,method,compiled,memo):
    if compiled is None or isinstance(compiled,str) and compiled=="keep":
        return original
    if method in GRAMMAR:
        data=symbol_values(case,p,q,v,t,original,method,memo,compiled.dependencies)
        return compiled(data)
    if method=="I":
        return np.asarray(candidates(case,p,q,v,t,original)[compiled])
    # A free numeric readout is translated into a fixed offset in rollout, at the initial state.
    return np.asarray(compiled,dtype=float)


def inverse(case,p,q,v,t,original,mode):
    data,x,_=evaluate(case,p,q,v,t,original,mode)
    a=requested(case,v)
    if case.system=="arm":
        out=np.array([[x["m00"],x["m01"]],[x["m01"],x["m11"]]])@a+np.array([x["modeled_load0"],x["modeled_load1"]])
    elif case.system=="impact":
        target=case.goal[0]
        m=data["mass"]
        n=data["mass_b"]
        coeff=data["contact"]*(1.+data["restitution"])*n/(m+n)
        pre=(target-coeff*data["other_v"])/(1-coeff) if target>data["other_v"] else target
        out=np.asarray([m*(pre-v[0])-x["external_impulse"]])
    elif case.system=="block" and abs(v[0])<1e-7 and abs(a[0])>1e-7:
        slope=0. if mode=="stale" else x["grade_force"]
        kinetic=data["mu"]*x["normal_load"]
        parallel=data["mass"]*a[0]+np.sign(a[0])*kinetic
        if abs(parallel)<=x["static_limit"]:
            parallel=np.sign(a[0])*(x["static_limit"]+1e-5)
        out=np.asarray([slope+parallel])
    else:
        masses=np.array([data["mass"],data.get("mass_b",0.)])[:len(a)]
        out=masses*a+np.array([x[f"modeled_load{i}"] for i in range(len(a))])
    return np.clip(out,-CAP[case.system],CAP[case.system])


def assess_initial(case,motor,method,decoded,memo):
    text,compiled,status=decoded
    q,v,_,_=active(case)
    u=motor.command(case,q,v)
    mode=profile(method)
    y0=prediction(case,case.physics,q,v,0.,u,mode)
    if compiled is None:
        return dict(program=text,valid=False,offer=u.tolist(),before=y0.tolist(),after=y0.tolist(),
                    original=u.tolist(),bad=True,status=status)
    try:
        offer=actuator(case,case.physics,q,v,0.,u,method,compiled,memo)
        if not np.isfinite(offer).all():
            raise PhysicsError("nonfinite action")
        y=prediction(case,case.physics,q,v,0.,np.clip(offer,-CAP[case.system],CAP[case.system]),mode)
    except (ValueError,FloatingPointError,OverflowError):
        return dict(program=text,valid=False,offer=u.tolist(),before=y0.tolist(),after=y0.tolist(),
                    original=u.tolist(),bad=True,status="execution error")
    goal=estimate_goal(case,q,v)
    err0=float(np.abs(y0-goal).mean())
    err=float(np.abs(y-goal).mean())
    exceeded=bool(np.max(np.abs(offer))>CAP[case.system]+1e-8)
    return dict(program=text,valid=True,offer=offer.tolist(),before=y0.tolist(),after=y.tolist(),
                objective=goal.tolist(),original=u.tolist(),before_error=err0,after_error=err,exact_bound=exceeded,
                bad=exceeded or err>err0+1e-4,status="valid")


def revisions(cases,motor,records,methods):
    requests=[]
    reports={}
    for pre in cases:
        c=Case(**pre)
        for method in ("F","G","J","K","L","P","Q","W"):
            if method not in methods: continue
            key=c.id+"/"+method
            before="E" if method=="F" else method
            m=memory(c,motor) if method=="G" else None
            initial=records["answers"].get(c.id+"/"+before,{}).get("raw")
            check=assess_initial(c,motor,method,split_program(initial,c,method,m),m)
            reports[key]=check
            # Re-evaluate every proposal. Generate at most one revision for a material remaining error.
            if check["bad"] or check.get("after_error",0.)>(.014 if c.system!="impact" else .07):
                requests.append(req(c,motor,method,memo=m,prior={
                    "program":check["program"],"predicted_before":check["before"],"predicted_after":check["after"],
                    "target":check.get("objective"),"actuator_limit_violation":check.get("exact_bound",False),
                    "note":"The predicted result refers to the prior candidate. Write a complete revised reusable program.",
                }))
    return requests,reports


def construct(cases,motor,methods):
    output=[]
    for x in cases:
        c=Case(**x)
        for method in FIRST:
            if method not in methods: continue
            memo=memory(c,motor) if method=="G" else None
            output.append(req(c,motor,method,memo=memo))
    return output


def roll_group(cases,motor,records,post,reports,methods,horizon,trace=False):
    rows=[]
    tracks=[]
    for val in cases:
        c=Case(**val)
        for method in methods:
            first=method if method!="F" else "E"
            a=records.get(c.id+"/"+first,{}).get("raw")
            revised=post.get(c.id+"/"+method,{}).get("raw")
            if method not in ("A","H","Hm") and c.id+"/"+first not in records:
                continue
            m=memory(c,motor) if method in ("G","Hm") else None
            orig=split_program(a,c,method,m)
            provisional=reports.get(c.id+"/"+method)
            code=orig
            fallback=None
            if revised is not None:
                new=split_program(revised,c,method,m)
                review=assess_initial(c,motor,method,new,m)
                if (review["valid"] and not review.get("exact_bound",False)
                        and (not provisional or provisional["bad"] or review["after_error"]<=provisional["after_error"])):
                    code=new
            if provisional and method in GRAMMAR and code[1] is not None:
                check=assess_initial(c,motor,method,code,m)
                if check.get("exact_bound",False):
                    code=(code[0],None,"bound")
                    fallback="exact actuator bound"
                elif not check["valid"]:
                    code=(code[0],None,"execution")
                    fallback="execution failure"
                elif check["after_error"]>check["before_error"]+(.008 if c.system!="impact" else .045):
                    # This opts out after a clear modeled regression. No numerical correction substitutes for it.
                    code=(code[0],None,"predicted regression")
                    fallback="conservative modeled-regression fallback"
            observed,track=roll(c,motor,method,code,m,horizon,trace)
            observed.update(revised=revised is not None,generation_syntax=orig[1] is not None or method in ("A","H","Hm"),
                            generated_program=code[0],pre_verification=provisional,fallback=fallback)
            rows.append(observed)
            if track: tracks.append(dict(id=c.id,method=method,system=c.system,rows=track,goal=c.goal))
    return rows,tracks


def roll(case,motor,method,decoded,memo,horizon,trace=False,nominal=False):
    q,v,goal,n=active(case)
    p=NOMINAL[case.system] if nominal else case.physics
    program,compiled,status=decoded
    # With cubic springs, the constant-velocity reference can exceed the actuator's
    # feasible force over two seconds. A one-second shared window keeps it feasible.
    depth=1 if case.system=="impact" else min(horizon,40) if case.system=="spring" else horizon
    eval_seconds=0.
    squared=[]
    actual_err=[]
    prediction_err=[]
    effort=[]
    actions=[]
    path=[]
    bound_count=0
    changed=0
    first=None
    difference=None
    unsupported=0
    mode=profile(method)
    # Cached numeric/candidate handoffs use a single recorded offset just like V27.
    for tick in range(depth):
        t=tick*DT
        original=motor.command(case,q,v)
        start=perf_counter()
        try:
            if method in ("H","Hm"):
                u=inverse(case,p,q,v,t,original,mode)
                if method=="Hm":
                    u=u-np.asarray(memo["disturbance_actuator"])
            elif method=="A" or compiled is None:
                u=original
            elif method in GRAMMAR:
                u=actuator(case,p,q,v,t,original,method,compiled,memo)
            else:
                if difference is None:
                    difference=actuator(case,p,q,v,t,original,method,compiled,memo)-original
                u=original+difference
            if not np.isfinite(u).all():
                raise ValueError("nonfinite")
            within=np.clip(u,-CAP[case.system],CAP[case.system])
            if np.any(abs(u-within)>1e-8):
                bound_count+=1
            u=within
        except (ValueError,FloatingPointError,OverflowError):
            u=original
            unsupported+=1
        eval_seconds+=perf_counter()-start
        if tick==0 or trace:
            predicted=prediction(case,p,q,v,t,u,mode)
        q0,v0=q,v
        q,v=evolve(case,p,q,v,t,u)
        changed+=int(np.max(abs(u-original))>1e-5)
        err=float(np.mean(abs(v-goal)))
        actual_err.append(err)
        squared.append(float(np.mean((v-goal)**2)))
        effort.append(float(np.linalg.norm(u)))
        actions.append(float(np.linalg.norm(u-original)))
        if tick==0:
            outcome=(v-v0)/DT if case.system!="impact" else v
            wanted=requested(case,v0) if case.system!="impact" else goal
            predicted_orig=prediction(case,p,q0,v0,t,original,mode)
            expected_acc=(predicted-v0)/DT if case.system!="impact" else predicted
            first=dict(actual=float(np.mean(abs(outcome-wanted))),model=float(np.mean(abs(expected_acc-outcome))),
                       before_predict=predicted_orig.tolist(),after_predict=predicted.tolist(),
                       first_command=u.tolist(),original=original.tolist())
        if trace:
            _,physics,_=evaluate(case,p,q0,v0,t,original,mode)
            path.append(dict(t=t,q=q.tolist(),v=v.tolist(),u=u.tolist(),original=original.tolist(),predicted=predicted.tolist(),
                             err=err,physics={k:val for k,val in physics.items() if k in ("grade_force","drag_force","friction_force",
                                                                                      "modeled_load0","coupling_force","predicted0")},
                             program=program,program_active=compiled is not None,status=mode))
    finish=float(np.mean(actual_err[-min(20,len(actual_err)):]))
    return dict(id=case.id,seed=case.seed,system=case.system,shift=case.shift,method=method,
                tracking_mae=float(np.mean(actual_err)),tracking_rmse=float(np.sqrt(np.mean(squared))),
                final_mae=finish,success=bool(finish<(.15 if case.system=="impact" else .24)),first=first,
                control_effort=float(np.mean(effort)),correction=float(np.mean(actions)),
                modified=changed,ticks=depth,bounds=bound_count,runtime_invalid=unsupported,
                executed=compiled is not None or method in ("A","H","Hm"),status=status,
                dependencies=sorted(compiled.dependencies) if isinstance(compiled,Compiler) else [],
                runtime_s=eval_seconds),path


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("phase",choices=("prepare","initial","revise","score","nominal"))
    arg.add_argument("--data",type=Path,required=True)
    arg.add_argument("--motor",type=Path,required=True)
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--first",type=Path)
    arg.add_argument("--post",type=Path)
    arg.add_argument("--review",type=Path)
    arg.add_argument("--systems",nargs="+",default=FAMILIES)
    arg.add_argument("--methods",nargs="+",default=METHODS)
    arg.add_argument("--count",type=int,default=36)
    arg.add_argument("--cohort",type=int,default=0)
    arg.add_argument("--horizon",type=int,default=HORIZON)
    arg.add_argument("--trace",action="store_true")
    a=arg.parse_args()
    if a.phase=="prepare":
        if not a.motor.exists():
            write(a.motor.parent/"nominal-fit.json",fit(a.motor))
        write(a.out,make_cases(a.count,a.systems,a.cohort))
        return
    motor=Motor(a.motor)
    rows=[x for x in read(a.data) if x["system"] in a.systems]
    if a.phase=="initial":
        write(a.out,construct(rows,motor,a.methods))
    elif a.phase=="revise":
        out,reports=revisions(rows,motor,read(a.first),a.methods)
        write(a.out,out)
        write(a.review,reports)
    elif a.phase=="score":
        ans=read(a.first)["answers"]
        post=read(a.post)["answers"] if a.post else {}
        review=read(a.review) if a.review else {}
        out,trace=roll_group(rows,motor,ans,post,review,a.methods,a.horizon,a.trace)
        assert Motor(a.motor).hash==motor.hash
        write(a.out,dict(motor_hash=motor.hash,rows=out,traces=trace))
    else:
        out=[roll(Case(**row),motor,"A",(None,None,"nominal"),None,a.horizon,nominal=True)[0] for row in rows]
        write(a.out,dict(motor_hash=motor.hash,rows=out))


if __name__=="__main__":
    main()
