"""Common real-simulator rollouts shared by teacher, references and neural policies."""
import time

import numpy as np

from v52.physics import DT,PAIRS
from .cases import STEPS,scene_hash
from .expert import contact_policy,geometric,gradient,planner
from .interface import compile,execute,enforce,Temporal,RULES

WINDOW=4
SCORED=8


def observation_history(x,a,t):
    slices=np.maximum(0,t-np.arange(WINDOW-1,-1,-1))
    prev=np.maximum(0,slices-1)
    return x[:,slices],a[:,prev]*(slices[None,:,None]>0)


def play(sim,case,controller="expert",policy=None,mode="normal",capture=(),steps=STEPS,explore=0.,rng_seed=1984):
    started=time.perf_counter()
    n=len(case.ids)
    x=np.zeros((n,steps+1,5,6),np.float32)
    eyes=np.zeros_like(x)
    a=np.zeros((n,steps,2),np.float32)
    raw=a.copy()
    target=a.copy()
    contact=np.zeros((n,steps,len(PAIRS)),np.uint8)
    metrics=np.zeros((n,steps+1,4),np.float32)
    semantic=np.zeros((n,steps+1,RULES,16),np.float32)
    jac=np.zeros((n,steps+1,RULES,5,6),np.float32) if capture else None
    latch=np.zeros((n,steps,3,RULES),np.uint8)
    phase_marks=[]
    latencies=[]
    forecasts=[]
    planned_steps=0
    x[:,0]=case.state
    eyes[:,0]=case.state
    monitors=Temporal.empty(n)
    prediction=Temporal.empty(n)
    current=-1
    rng=np.random.default_rng(rng_seed+int(case.ids[0]))
    def set_score(snap,t):
        # Score using the currently active program and realized observations.
        metrics[:,t,0]=snap.terminal_cost
        metrics[:,t,1]=snap.success
        metrics[:,t,2]=snap.safety
        active=snap.mask & (snap.records[0,:,8]<.9)
        metrics[:,t,3]=snap.records[:,active,3].max(axis=1) if active.any() else 0
        semantic[:,t]=snap.records
        if jac is not None: jac[:,t]=snap.jacobians
    for t in range(steps):
        phase,src,reg=case.phase(t)
        actual=x[:,t]
        if phase!=current:
            if current>=0: phase_marks[-1]["end"]=t
            spec=compile(src)
            phase_marks.append({"start":t,"end":steps,"source":src,"regions":reg})
            monitors=Temporal.empty(n)
            prediction=Temporal.empty(n)
            if policy is not None and hasattr(policy,"start_phase"): policy.start_phase(t)
            current=phase
        seen=contact[:,t-1,3].astype(bool) if t and phase_marks[-1]["start"]!=t else None
        pos=eyes[:,t]
        if case.physics=="noise":
            pos=actual.copy()
            pos[:,:4,:2]+=rng.normal(0,.009,(n,4,2))
            pos[:,:4,2:4]+=rng.normal(0,.032,(n,4,2))
            eyes[:,t]=pos
        if policy is not None:
            hist,prior=observation_history(eyes,a,t)
            now=time.perf_counter()
            u,prediction=policy(hist,prior,case.geometry,reg,spec,t,prediction,seen,mode)
            latencies.append(time.perf_counter()-now)
        else:
            features=execute(spec,pos,case.geometry,reg,t,prediction,seen)
            prediction=features.temporal
            if controller in ("expert","analytical"):
                u,budget=planner(sim,case,pos,reg,spec,features,t,approximate=controller=="analytical")
                planned_steps+=budget
            elif controller=="geometric": u=geometric(pos,case.geometry,features)
            elif controller=="gradient": u=gradient(pos,features)
            elif controller=="contact": u=contact_policy(pos,case.geometry,features)
            else: raise ValueError("Unknown controller")
        latch[:,t]=np.stack((prediction.seen,prediction.guard,prediction.failures),axis=1)
        fixed=np.asarray([0 if q is None else q for q in spec.program.fixed],np.float32)
        mask=np.asarray([q is not None for q in spec.program.fixed])
        commanded=enforce(u,fixed,mask)
        target[:,t]=commanded
        raw[:,t]=u
        if explore:
            injected=(rng.random(n)<.14)[:,None]
            commanded=enforce(commanded+injected*rng.normal(0,explore,(n,2)),fixed,mask)
        if case.physics=="motor_noise":
            commanded=enforce(.8*commanded+rng.normal(0,.13,(n,2)),fixed,mask)
        a[:,t]=commanded
        disturbance=None
        if case.physics=="disturbance" and (30<=t<34 or 73<=t<76):
            disturbance=np.zeros((n,5,2),np.float32)
            disturbance[:,1:4]=rng.normal(0,2.1,(n,3,2))
        if t==phase_marks[-1]["start"]:
            pre=execute(spec,actual,case.geometry,reg,t,monitors,derivatives=False)
            phase_marks[-1]["initial_cost"]=pre.terminal_cost.copy()
            phase_marks[-1]["initial_value"]=pre.records[:,0,0].copy()
        x[:,t+1],contact[:,t]=sim(actual,case.geometry,case.hidden,commanded,disturbance)
        eyes[:,t+1]=x[:,t+1]
        after=execute(spec,x[:,t+1],case.geometry,reg,t+1,monitors,contact[:,t,3].astype(bool),
                      derivatives=bool(capture))
        if policy is not None and hasattr(getattr(policy,"model",None),"world") and controller!="G":
            # Diagnostics predict the selected, applied action to compare like
            # with like. These predictions are never used by the simulator.
            import torch
            with torch.inference_mode():
                predicted_next=policy.model.world.predict(hist,prior,case.geometry,commanded).float().cpu().numpy()
            forecast=execute(spec,predicted_next,case.geometry,reg,t+1,monitors,derivatives=False)
            before=execute(spec,actual,case.geometry,reg,t,monitors,derivatives=False)
            pc=before.terminal_cost-forecast.terminal_cost
            ac=before.terminal_cost-after.terminal_cost
            forecasts.append(np.stack((np.abs(x[:,t+1,1:4,:2]-predicted_next[:,1:4,:2]).mean((1,2)),
                  np.abs(x[:,t+1,1:4,2:4]-predicted_next[:,1:4,2:4]).mean((1,2)),
                  np.abs(np.angle(np.exp(1j*(x[:,t+1,1:4,4]-predicted_next[:,1:4,4])))).mean(1),
                  pc,ac,np.abs(pc-ac)),axis=1))
        monitors=after.temporal
        set_score(after,t+1)
    rows=[]
    views={}
    elapsed=time.perf_counter()-started
    predicted_quality=np.stack(forecasts,axis=1) if forecasts else None
    for i in range(n):
        phases=[]
        for marker in phase_marks:
            start,end=marker["start"],marker["end"]
            ok=metrics[i,start+1:end+1,1].astype(bool)
            err=metrics[i,start+1:end+1,0]
            initial=marker["initial_cost"][i]
            hits=np.flatnonzero(np.convolve(ok,np.ones(SCORED,dtype=int),mode="valid")==SCORED)
            response=np.flatnonzero(err<initial-max(.002,.1*initial))
            end_result=err[-SCORED:]
            achieved=semantic[i,end-SCORED+1:end+1,0]
            after_values=semantic[i,start+1:end+1,0]
            sign=np.sign(achieved[:,1].mean()-marker["initial_value"][i])
            overshoot=np.maximum(0,sign*(after_values[:,0]-after_values[:,1])).max()
            phases.append({"start":start,"end":end,"success":int(ok[-SCORED:].sum()>=SCORED-1),
                           "settle_seconds":float(hits[0]*DT) if len(hits) else None,
                           "response_seconds":float((response[0]+1)*DT) if len(response) else None,
                           "target":float(achieved[:,1].mean()),"value":float(achieved[:,0].mean()),
                           "mean_signed_error":float(achieved[:,2].mean()),
                           "violation":float(end_result.mean()),"overshoot":float(overshoot)})
        active_fixed=[]
        raw_values=[]
        for marker in phase_marks:
            desired=compile(marker["source"]).program.fixed
            for axis,value in enumerate(desired):
                if value is not None:
                    k=slice(marker["start"],marker["end"])
                    active_fixed.extend(abs(a[i,k,axis]-value))
                    raw_values.extend(abs(raw[i,k,axis]-value))
        contact_object=np.flatnonzero([p[0] in (1,2,3) and p[1] in (1,2,3) for p in PAIRS])
        seq=metrics[i,1:,1].astype(bool)
        recovered=bool(seq[-SCORED:].sum()>=SCORED-1 and np.any(seq[:-SCORED]) and np.any(~seq[-2*SCORED:-SCORED]))
        last=phases[-1]
        end_program=compile(phase_marks[-1]["source"]).program
        anchor=next((end_program.nodes[q.node] for q in end_program.rules if q.kind=="terminal"),None)
        pos_error=None
        if anchor and anchor.op=="inside":
            who,target_region=[end_program.nodes[j].identity for j in anchor.args]
            pos_error=float(np.linalg.norm(x[i,-1,who,:2]-phase_marks[-1]["regions"][i,target_region,:2]))
        final_rows=semantic[i,-1]
        pref=(final_rows[:,8]==1)&(final_rows[:,5]>0)
        label={"scene":scene_hash(case,i),"id":int(case.ids[i]),"suite":case.suite,"family":case.name,
               "physics":case.physics,"success":int(all(q["success"] for q in phases)),
               "post_edit_success":last["success"],"satisfaction":float(metrics[i,1:,1].mean()),
               "terminal_violation":last["violation"],"terminal_position_error":pos_error,
               "end_effector_travel":float(np.linalg.norm(np.diff(x[i,:,0,:2],axis=0),axis=1).sum()),
               "terminal_preference_value":float(final_rows[pref,0].sum()) if pref.any() else None,
               "violation_seconds":float(DT*(metrics[i,1:,1]==0).sum()),
               "persistent_safety_failure":int(metrics[i,1:,2].any()),
               "contact_steps":int(contact[i,:,:4].any(1).sum()),
               "object_object_contacts":int(contact[i,:,contact_object].sum()),
               "rotation_change_rad":float(np.abs(np.angle(np.exp(1j*(x[i,-1,1:4,4]-x[i,0,1:4,4])))).max()),
               "completion_seconds":last["settle_seconds"],"recovered":int(recovered),
               "target_first":last["target"],"achieved_first":last["value"],
               "raw_fixed_error":float(np.mean(raw_values)) if raw_values else None,
               "enforced_fixed_error":float(np.mean(active_fixed)) if active_fixed else None,
               "unrelated_object_c_displacement":float(np.linalg.norm(x[i,-1,3,:2]-x[i,0,3,:2])),
               "elapsed_ms_per_step":elapsed*1000/(steps*n),"planned_steps":planned_steps//n,
               "phases":phases}
        if predicted_quality is not None:
            keys=("one_step_position_mae","one_step_velocity_mae","one_step_rotation_mae",
                  "predicted_objective_improvement","actual_objective_improvement","objective_improvement_mae")
            label.update(zip(keys,map(float,predicted_quality[i].mean(0))))
        rows.append(label)
        if i in capture:
            views[i]={"states":x[i].tolist(),"geometry":case.geometry[i].tolist(),"action":a[i].tolist(),
                "raw":raw[i].tolist(),"records":semantic[i].tolist(),"jac":jac[i].tolist(),
                "contact":contact[i].tolist(),
                "phases":[{"start":m["start"],"source":m["source"],"regions":m["regions"][i].tolist()} for m in phase_marks],
                "row":label,"dt":DT}
    data={"states":x,"observation":eyes,"action":a,"target":target,"latch":latch,"records":semantic,
          "contact":contact,"raw":raw,"jacobians":jac,"elapsed":elapsed,"planning_steps":planned_steps,
          "network_time":float(sum(latencies))}
    return rows,views,data
