"""Closed-loop V5 evaluation. The policy only receives public observation history."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.evaluate import Estimator,nominal_design
from v5.physics import DT,MAX_FORCE,SETTLE,STEPS,arrays,dynamics,expert,history,resistance
from v5.train import frozen_hash

from .cases import suites,PRIMARY
from .data import RESULT
from .graph import ProgramBank
from .model import ActivePolicy,Observation,intervention_values
from .runtime import Execution,force_assign

CAUSAL=("normal","final_only","shuffled","incorrect","no_edges","no_identity","no_sensitivity","irrelevant")


def load(path,device="cpu"):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    config=checkpoint["config"]
    if config["architecture"]=="F":
        from .interleaved import Interleaved
        model=Interleaved(config["base_architecture"],config["base_width"],config["width"]).to(device)
    else:
        model=ActivePolicy(config["architecture"],config["width"]).to(device)
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    if checkpoint["weight_hash"]!=frozen_hash(model): raise ValueError("Checkpoint digest differs")
    return model.eval(),config,checkpoint["weight_hash"]


def choose_set(groups,names):
    return {k:v for k,v in groups.items() if k in names}


def collect_features(features,rules):
    return features[np.arange(len(features))[:,None],rules]


def design_bank(tickets,irrelevant=False):
    members=list(tickets)
    phases=sorted({0,*[k for t in tickets for k,_ in t.edits]})
    entries={}
    for k in phases:
        if k: members=[dict(t.edits).get(k,x) for t,x in zip(tickets,members)]
        src=[t.source+("\nLET unused_noise = abs(position.y) + square(position.x)" if irrelevant else "") for t in members]
        program=ProgramBank(src)
        entries[k]=(tuple(members),program.batch(np.arange(len(members))),program)
    return entries


def prior(tickets):
    # Published values only, and no realized future disturbance.
    p=np.zeros((len(tickets),8),np.float32)
    for i,t in enumerate(tickets):
        p[i,:2]=(1.12,.73)
        if t.observable in ("partial","full"): p[i,0]=t.physical[0]
        if t.observable=="full":
            p[i,1]=t.physical[1]
            p[i,4:6]=t.physical[4:6]
        p[i,2]=max(0,t.described)
    return p


def gradient_control(s,ph,info,fixed=None,features=None):
    valid=(info[...,13]>0)
    g=info[...,4:6]*valid[...,None]
    err=info[...,9]*valid
    if fixed is not None:
        values=features[np.arange(len(s))[:,None],fixed,0]
        drift=(values+ph[:,4:6]-resistance(s[:,2:],ph))/ph[:,:1]
        assigned=(fixed>0)
        err=err-np.einsum("bki,bi->bk",g,drift*assigned)/3.6
        g=g*(~assigned[:,None])
    gram=np.einsum("bki,bkj->bij",g,g)+np.eye(2,dtype=np.float32)[None]*.045
    rhs=np.einsum("bki,bk->bi",g,err)
    delta=np.linalg.solve(gram,rhs[...,None])[...,0]
    return 3.6*ph[:,:1]*np.clip(delta,-2.,2.)+resistance(s[:,2:],ph)-ph[:,4:6]


@torch.inference_mode()
def rollout(tickets,model=None,controller="neural",mode="normal",capture=(),steps=STEPS):
    n=len(tickets)
    solver=Execution() if model is None else model.executor
    true=arrays(tickets)
    phase=design_bank(tickets,irrelevant=mode=="irrelevant")
    states=np.zeros((n,steps+1,4),np.float32)
    actions=np.zeros((n,steps,2),np.float32)
    raw=np.zeros_like(actions)
    stats=np.zeros((n,steps,2,14),np.float32)
    states[:,0]=true["initial"]
    views={i:[] for i in capture}
    time_spent=[]
    physical=[]
    phase_start={}
    forecast_mode=model is not None and model.arch=="F"
    base=prior(tickets) if controller in ("gradient","v5_estimator") else None
    estimation=Estimator(base) if base is not None else None
    for step in range(steps):
        if step in phase:
            target,batch,graphs=phase[step]
            code,literal,fixed,rules=batch
            expert_context=arrays(target) if controller=="expert" else None
            conventional=nominal_design(target) if controller=="v5_estimator" else None
        time_input=np.full(n,step*DT,np.float32)
        state=states[:,step]
        if model is not None:
            observation=Observation(history(states,actions,step),state,time_input,batch)
            pred,computed=model(observation,mode,collect=True)
            proposed=MAX_FORCE*pred.float().cpu().numpy()
            time_spent.append((model.perf["exec_ms"],model.perf["neural_ms"]))
        else:
            computed=solver(code,literal,state,time_input)
            info=collect_features(computed,rules)
            if controller=="expert":
                proposed=expert(state,expert_context,step)
                new_axis=np.asarray([t.suite=="axis_swap" for t in target])
                if new_axis.any():
                    proposed[new_axis]=gradient_control(state,expert_context["physical"],info,fixed,computed)[new_axis]
            elif controller=="v5_estimator": proposed=expert(state,conventional,step,estimation.physical())
            else: proposed=gradient_control(state,estimation.physical(),info,fixed,computed)
        raw[:,step]=proposed
        if step in phase:
            phase_start[step]=collect_features(computed,rules)[:,0,0].copy()
        action=force_assign(proposed,computed,fixed)
        actions[:,step]=action
        # The true physical simulator is touched after the selected action only.
        nxt=dynamics(state,action,true["physical"],step)
        states[:,step+1]=nxt
        if estimation is not None: estimation.update(state,action,nxt)
        follower=solver(code,literal,nxt,time_input+DT)
        stats[:,step]=collect_features(follower,rules)[:,:2]
        if forecast_mode:
            forecast=model.predict_state(observation,action).float().cpu().numpy()
            simulated=solver(code,literal,forecast,time_input+DT)
            pred_req=collect_features(simulated,rules)
            now_req=collect_features(computed,rules)
            truth_req=collect_features(follower,rules)
            width=(rules>0).sum(axis=1).clip(1)
            pred_change=(np.abs(now_req[...,9])-np.abs(pred_req[...,9])).sum(axis=1)/width
            real_change=(np.abs(now_req[...,9])-np.abs(truth_req[...,9])).sum(axis=1)/width
            physical.append(np.stack((np.abs(nxt[:,:2]-forecast[:,:2]).mean(axis=1),
                                      np.abs(nxt[:,2:]-forecast[:,2:]).mean(axis=1),
                                      pred_change,real_change),axis=1))
        shown=intervention_values(computed,code,mode if not forecast_mode else "normal") if capture else None
        for i in capture:
            g=graphs.graphs[i]
            nodes=[{"op":v.op,"value":float(computed[i,j,0]),"known":bool(computed[i,j,2]),
                    "parents":list(v.parents),"axis":v.axis,"gradient":computed[i,j,4:6].tolist(),
                    "provided":float(shown[i,j,0]),"provided_known":bool(shown[i,j,2])}
                   for j,v in enumerate(g.nodes) if j and v.op in ("MUL","ADD","SUB","ABS","DOT","LET","REQUIRE","FIX","DELEGATE")]
            views[i].append({"tick":step,"source":target[i].source,"state":state[i].tolist(),
                             "evaluated_nodes":nodes,"action":action[i].tolist(),"raw":proposed[i].tolist(),
                             "values":computed[i,rules[i]].tolist()})
            if forecast_mode:
                views[i][-1].update({"predicted_next_state":forecast[i].tolist(),
                                      "actual_next_state":nxt[i].tolist(),
                                      "predicted_next_objective":float(pred_req[i,0,0]),
                                      "actual_next_objective":float(truth_req[i,0,0])})
    rows=[]
    forecast_array=np.stack(physical,axis=1) if physical else None
    for i,t in enumerate(tickets):
        active=np.any(stats[i,:,:,13]>0,axis=1)
        ok=active&np.all(stats[i,:,:,10]<=1e-6,axis=1)
        changes=[0,*[k for k,_ in t.edits if k<steps],steps]
        phase_rows=[]
        masks=[]
        actual_state=states[i,1:]
        for a,b in zip(changes,changes[1:]):
            settle=a+(min(SETTLE,b-1) if len(changes)==2 else max(1,(b-a)//2))
            considered=np.arange(settle,b)
            masks.extend(considered.tolist())
            good=ok[a:b]
            settle_hits=np.flatnonzero(np.convolve(good.astype(int),np.ones(8,dtype=int),"valid")==8) if len(good)>=8 else []
            target=stats[i,a:b,0,8]
            trace=stats[i,a:b,0,0]
            initial=phase_start[a][i]
            direction=np.sign(target[0]-initial)
            crossing=np.flatnonzero((trace-initial)*direction>max(.02,.1*abs(target[0]-initial)))
            phase_rows.append({"step":a,"target":float(target[-1]),"objective_final":float(trace[-1]),
                   "objective_mean":float(np.mean(stats[i,considered,0,0])),
                   "mean_y":float(actual_state[considered,3].mean()),
                   "first_directed_response_s":None if not len(crossing) else float((crossing[0]+1)*DT),
                   "settling_s":None if not len(settle_hits) else float(settle_hits[0]*DT),
                   "overshoot":float(np.maximum(0,direction*(trace-target)).max()),
                   "satisfaction":float(ok[considered].mean()),"success":int(ok[considered].mean()>=.95)})
        checked=stats[i,masks]
        use=checked[...,13]>0
        applied=[]; predicted=[]
        for tick in range(steps):
            target=t
            for k,v in t.edits:
                if k<=tick: target=v
            if target.fixed_axis>=0:
                applied.append(abs(actions[i,tick,target.fixed_axis]-target.fixed))
                predicted.append(abs(raw[i,tick,target.fixed_axis]-target.fixed))
        rows.append({"id":t.eid,"test":t.suite,"variant":t.variant,
            "post_success":phase_rows[-1]["success"],"success":int(all(s["success"] for s in phase_rows)),
            "satisfaction":float(ok[masks].mean()),"mae":float(np.abs(checked[...,9][use]).mean()) if use.any() else None,
            "violation":float(checked[...,10].max(axis=1).mean()),"violation_seconds":float((~ok[masks]).sum()*DT),
            "goal":phase_rows[-1]["target"],"achieved":phase_rows[-1]["objective_mean"],
            "overshoot":phase_rows[-1]["overshoot"],"settling_s":phase_rows[-1]["settling_s"],
              "response_s":phase_rows[-1]["first_directed_response_s"],
            "unrelated_y_change":float(phase_rows[-1]["mean_y"]-phase_rows[0]["mean_y"]) if len(phase_rows)>1 else None,
            "fixed_mae":float(np.mean(applied)) if applied else None,
            "raw_fixed_mae":float(np.mean(predicted)) if predicted else None,
            "max_velocity":float(np.abs(states[i,:,2:]).max()),"segments":phase_rows})
        if forecast_mode:
            prediction=forecast_array[i,masks]
            rows[-1].update({"predicted_position_mae":float(prediction[:,0].mean()),
                             "predicted_velocity_mae":float(prediction[:,1].mean()),
                             "predicted_objective_improvement":float(prediction[:,2].mean()),
                             "actual_objective_improvement":float(prediction[:,3].mean()),
                             "objective_improvement_mae":float(np.abs(prediction[:,2]-prediction[:,3]).mean())})
    traces={i:{"initial":tickets[i].initial,"suite":tickets[i].suite,"variant":tickets[i].variant,
               "rows":views[i],"summary":rows[i]} for i in capture}
    return rows,traces,(states,actions,stats),time_spent


def equivalence(tickets,rows,arrays,state_executor,current_model=None):
    trajectory,actions,info=arrays
    pairs=[]
    for i,t in enumerate(tickets):
        base_name="baseline" if t.suite=="novel_equivalence" else "original"
        if t.variant==base_name: continue
        j=next(k for k,x in enumerate(tickets) if x.eid==t.eid and x.variant==base_name)
        probes=np.concatenate([trajectory[j,1::4],trajectory[i,1::4]])
        bank=ProgramBank([t.source,tickets[j].source])
        code,literals,fix,rules=bank.batch(np.repeat([0,1],len(probes)))
        d=state_executor(code,literals,np.tile(probes,(2,1)),np.zeros(len(probes)*2,np.float32))
        fn=collect_features(d,rules).reshape(2,len(probes),rules.shape[1],14)
        columns=[0,8,9,10,11,12]
        error=float(np.max(np.abs(np.sort(fn[0][:,:,columns],axis=1)-np.sort(fn[1][:,:,columns],axis=1))))
        pairs.append({"id":t.eid,"variant":t.variant,"interpreter_max_error_shared_states":error,
                      "action_mae_newtons":float(np.abs(actions[i]-actions[j]).mean()),
                      "closed_loop_velocity_mae":float(np.abs(trajectory[i,:,2:]-trajectory[j,:,2:]).mean()),
                      "both_succeeded":rows[i]["success"]*rows[j]["success"]})
    return pairs


def latency(model,ticket):
    st=np.asarray(ticket.initial,np.float32)[None]
    start=time.perf_counter()
    from .graph import compile_graph
    compile_graph.cache_clear()
    program=ProgramBank([ticket.source])
    cold=(time.perf_counter()-start)*1e6
    other=program.batch(np.array([0]))
    ob=Observation(np.zeros((1,48),np.float32),st,np.zeros(1,np.float32),other)
    runs=[]
    for _ in range(64):
        start=time.perf_counter()
        raw,dyn=model(ob,collect=True)
        force_assign(raw.detach().float().cpu().numpy()*MAX_FORCE,dyn,other[2])
        runs.append((model.perf["exec_ms"]*1e3,model.perf["neural_ms"]*1e3,(time.perf_counter()-start)*1e6))
    exec_t,neural,total=np.median(runs[8:],axis=0)
    return {"cold_compile_us":cold,"execution_us":float(exec_t),"neural_and_marshalling_us":float(neural),
            "total_us":float(total),"p95_us":float(np.percentile([r[2] for r in runs[8:]],95)),"batch":1}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--cases",type=int,default=24)
    p.add_argument("--device",default="cpu")
    p.add_argument("--label",default="full")
    p.add_argument("--only",default="")
    p.add_argument("--groups",default="")
    p.add_argument("--no-baselines",action="store_true")
    p.add_argument("--causal",action="store_true")
    p.add_argument("--capture",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(3)
    art=Artifacts(args.out)
    planned=suites(args.cases)
    if args.groups: planned=choose_set(planned,args.groups.split(","))
    records={}; elapsed={}; eq={}; traces={}
    controllers=[] if args.no_baselines else ["expert","gradient","v5_estimator"]
    for file in sorted((args.out/"checkpoints").glob("*.pt")):
        if not args.only or file.stem in args.only.split(","): controllers.append(file)
    for controller in controllers:
        start=time.perf_counter()
        if isinstance(controller,Path):
            m,config,weights=load(controller,args.device)
            name=controller.stem; kind="neural"
            lat=latency(m,planned[next(iter(planned))][0])
            if "v5_topology" in planned:
                demanding=max(planned["v5_topology"],key=lambda t:t.depth)
                deep=latency(m,demanding)
                lat.update({f"deep_{k}":v for k,v in deep.items()})
        else: name=kind=controller; m=None; lat={}
        records[name]=[]; eq[name]=[]; traces[name]={}
        for group,tickets in planned.items():
            if kind=="v5_estimator" and group in ("novel_static","novel_mid_episode","axis_swap","novel_equivalence"):
                continue
            show=(0,) if args.capture and group in ("v5_topology","novel_static","novel_mid_episode","axis_swap","numerical") else ()
            rows,media,trajectory,timing=rollout(tickets,m,kind,capture=show)
            records[name].extend({**r,"suite":group,"model":name,"intervention":"normal"} for r in rows)
            if media: traces[name][group]=media[0]
            if args.capture and group=="novel_mid_episode" and m is not None and m.arch in "DE":
                _,original,_,_=rollout([replace(tickets[0],edits=())],m,kind,capture=(0,))
                traces[name]["original_unchanged"]=original[0]
            if group in ("v5_equivalence","novel_equivalence"):
                eq[name].extend(equivalence(tickets,rows,trajectory,m.executor if m else Execution(),m))
        if args.causal and m is not None and m.arch in "DE":
            interventions=CAUSAL[1:] if m.arch=="D" else ("no_sensitivity",)
            for variant in interventions:
                for group in PRIMARY:
                    if group not in planned: continue
                    show=(0,) if args.capture and group=="novel_mid_episode" and variant in ("incorrect","no_sensitivity") else ()
                    rows,media,_,_=rollout(planned[group],m,kind,mode=variant,capture=show)
                    records[name].extend({**r,"suite":group,"model":name,"intervention":variant} for r in rows)
                    if media: traces[name][group+"-"+variant]=media[0]
        if m is not None and m.arch=="F":
            for variant in ("initial","current_only"):
                for group in PRIMARY:
                    if group not in planned: continue
                    show=(0,) if args.capture and group=="novel_mid_episode" and variant=="initial" else ()
                    rows,media,_,_=rollout(planned[group],m,kind,mode=variant,capture=show)
                    records[name].extend({**r,"suite":group,"model":name,"intervention":variant} for r in rows)
                    if media: traces[name][variant]=media[0]
        if m is not None and weights!=frozen_hash(m): raise ValueError("Evaluation altered neural weights")
        elapsed[name]={"wall_seconds":time.perf_counter()-start,**lat}
        art.json(f"evaluation/{args.label}-{name}.json",{"rows":records[name],"equivalence":eq[name],
                                                   "traces":traces[name],"latency":elapsed[name],
                                                   "frozen_weight_check":True})
        print(f"{args.label} {name} {len(records[name])} episodes, {elapsed[name]['wall_seconds']:.1f}s",flush=True)
    stamp=f"evaluation/completion-{args.label}.json"
    old=json.loads((args.out/stamp).read_text()) if (args.out/stamp).is_file() else {}
    previous=old.get("models",[]) if old.get("cases_per_cell")==args.cases else []
    art.json(stamp,{"models":list(dict.fromkeys([*previous,*map(str,controllers)])),"cases_per_cell":args.cases})
if __name__=="__main__": main()
