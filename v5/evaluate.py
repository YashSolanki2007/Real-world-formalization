"""Common closed-loop tests. Neural execution applies only universal actuator bounds."""
from dataclasses import replace
import time

import numpy as np
import torch

from .dsl import pack,parse,tokens
from .physics import (DT,MAX_FORCE,SETTLE,STEPS,arrays,assign,compile_tokens,dynamics,
                      expert,history,numeric)

def nominal_design(tickets):
    d=arrays(tickets)
    phy=d["physical"]
    phy[:,6:8]=0
    phy[:,2]=d["described"]
    phy[:,3]=0
    phy[:,0]=np.where(d["visible"][:,0]>0,phy[:,0],1.12)
    phy[:,1]=np.where(d["visible"][:,1]>0,phy[:,1],.73)
    phy[:,4:6]*=d["visible"][:,2:3]
    d["goal"]=numeric(tickets,True)[:,20:22]
    return d

class Estimator:
    """Per-episode ridge initialization plus recursive least squares on observed transitions."""
    def __init__(self,prior):
        pop=len(prior)
        self.estimate=np.repeat(np.eye(3)[None,None],pop,axis=0)
        self.estimate=np.repeat(self.estimate,2,axis=1)*2.0
        m=prior[:,0:1]
        self.theta=np.stack((np.broadcast_to(1/m,(pop,2)),
                            np.broadcast_to(-prior[:,1:2]/m,(pop,2)),prior[:,4:6]/m),axis=-1)
        self.prior=prior
    def update(self,state,action,result):
        phi=np.stack((action,state[:,2:4],np.ones_like(action)),axis=-1)
        adj=np.einsum("naij,naj->nai",self.estimate,phi)
        step=adj/(.995+np.einsum("nai,nai->na",phi,adj))[...,None]
        innovation=(result[:,2:4]-state[:,2:4])/DT-np.einsum("nai,nai->na",self.theta,phi)
        self.theta+=step*innovation[...,None]
        self.estimate=(self.estimate-adj[...,None]*step[...,None,:])/.995
    def physical(self):
        phy=self.prior.copy()
        inv=np.clip(self.theta[...,0],.28,2)
        phy[:,0]=1/inv.mean(1)
        phy[:,1]=np.clip(np.mean(-self.theta[...,1]/inv,axis=1),.12,2)
        phy[:,4:6]=np.clip(self.theta[...,2]/inv,-1.5,1.5)
        return phy

def device_array(array,device):
    return torch.from_numpy(np.asarray(array)).to(device)

def changed_program(source,variant,rng,index):
    if variant=="number":
        return "\n".join(row.replace(", 0.",", 1.",1) if row.startswith("REQUIRE") else row
                         for row in source.splitlines())
    if variant=="remove_definition":
        return "\n".join(row for row in source.splitlines() if not row.startswith(("DESCRIBE","DEFINE","LET")))
    if variant=="clause_mask":
        lines=source.splitlines()
        first=next((i for i,x in enumerate(lines) if x.startswith("REQUIRE")),None)
        if first is not None: lines.pop(first)
        return "\n".join(lines)
    if variant=="as_preference":
        return source.replace("REQUIRE","PREFER")
    return source

def token_bank(cases,intervention):
    rng=np.random.default_rng(32872)
    components=[]
    for i,t in enumerate(cases):
        incoming=cases[(i+len(cases)//2+1)%len(cases)] if intervention=="swap_program" else t
        src=changed_program(incoming.source,intervention,rng,i)
        if intervention=="remove_definition":
            original=tokens(parse(incoming.source))
            from .dsl import VOCAB
            ids=original[:,0]
            remove=set()
            starts=[j for j,x in enumerate(ids) if x in {VOCAB["DEFINE"],VOCAB["DESCRIBE"],VOCAB["LET"]}]
            for j in starts:
                next_top=[k for k in range(j+1,len(ids)) if ids[k] in {VOCAB[z] for z in
                    ("DEFINE","DESCRIBE","LET","REQUIRE","PREFER","FIX","PREDICT","OBSERVE","PARAMETER")}]
                remove.update(range(j,min(next_top) if next_top else len(ids)))
            value=original[[j for j in range(len(ids)) if j not in remove]]
        else:
            value=tokens(parse(src))
        if intervention=="null":
            value=value[:1]
        if intervention=="shuffle":
            value=np.concatenate((value[:1],rng.permutation(value[1:])),axis=0)
        components.append(value)
    return pack(components)

def preserve_training_state(model):
    return {k:t.detach().cpu().numpy().copy() for k,t in model.state_dict().items()}

@torch.inference_mode()
def run(cases,architecture,model=None,device="cpu",intervention="none",enforce=False,
        steps=STEPS,capture=False):
    start=time.perf_counter()
    true=arrays(cases)
    deterministic=architecture in ("expert","feedback","estimator")
    formal=architecture in "CDE" and not deterministic
    if model is not None: model.eval()
    n=len(cases)
    states=np.zeros((n,steps+1,4),np.float32)
    actions=np.zeros((n,steps,2),np.float32)
    raw=np.zeros_like(actions)
    labels=np.zeros_like(actions)
    asked=np.zeros((n,steps,2),np.float32)
    states[:,0]=true["initial"]
    current=list(cases)
    banks={}
    for k in sorted({0,*[i for row in cases for i,_ in row.edits]}):
        if k:
            current=[dict(x.edits).get(k,t) for x,t in zip(cases,current)]
        d=arrays(current)
        if deterministic:
            ctx=nominal_design(current) if architecture!="expert" else d
        elif formal:
            i,v=token_bank(current,intervention)
            z=[]
            pad=[]
            for start_ix in range(0,len(i),256):
                piece=slice(start_ix,start_ix+256)
                h,m=model.formal(device_array(i[piece],device),device_array(v[piece],device))
                z.append(h); pad.append(m)
            ctx=torch.cat(z),torch.cat(pad)
        else:
            inp=current
            if intervention=="swap_program": inp=[current[(j+len(current)//2+1)%len(current)] for j in range(n)]
            vec=numeric(inp,architecture=="F")
            if intervention in ("null","shuffle","remove_definition","clause_mask","number","as_preference"):
                if intervention=="shuffle": np.random.default_rng(192).shuffle(vec,axis=1)
                elif intervention=="number": vec[:,2]+=1.
                elif intervention=="as_preference": vec[:,3]*=2
                elif intervention in ("clause_mask","remove_definition"): vec[:,[0,1,2,3,20,22,23]]=0
                else: vec[:]=0
            ctx=device_array(vec,device)
        banks[k]=d,ctx
    predictor=Estimator(banks[0][1]["physical"]) if architecture=="estimator" else None
    rng=np.random.default_rng(721982)
    for tick in range(steps):
        if tick in banks: desired,ctx=banks[tick]
        labels[:,tick]=expert(states[:,tick],desired,tick)
        asked[:,tick]=desired["goal"]
        if deterministic:
            if predictor is not None:
                result=expert(states[:,tick],ctx,tick,predictor.physical())
            else:
                result=expert(states[:,tick],ctx,tick)
        else:
            x=history(states,actions,tick)
            if intervention=="no_history": x=np.tile(x[:,-6:],(1,x.shape[1]//6))
            if intervention=="shuffle_obs": x=x[rng.permutation(n)]
            owned=device_array(x,device)
            if formal: prediction=model.by_encoding(owned,ctx)
            else: prediction=model(owned,ctx)
            result=MAX_FORCE*prediction.float().cpu().numpy()
        raw[:,tick]=result
        result=np.clip(result,-MAX_FORCE,MAX_FORCE)
        if enforce: result=assign(result,desired["axis"],desired["fixed"])
        actions[:,tick]=result
        states[:,tick+1]=dynamics(states[:,tick],result,true["physical"],tick)
        if predictor is not None:
            predictor.update(states[:,tick],result,states[:,tick+1])
    if device=="cuda": torch.cuda.synchronize()
    runtime=time.perf_counter()-start
    rows=[]
    all_traces={}
    time_axis=np.arange(steps)*DT
    for j,t in enumerate(cases):
        violation=np.zeros(steps,np.float32)
        p=parse(t.source)
        intervals=[(0,t),*t.edits]
        mask=np.zeros(steps,bool)
        segment=[]
        d=states[j,1:,2:4]-asked[j]
        for (a,case),b in zip(intervals,[k for k,_ in intervals[1:]]+[steps]):
            if a>=steps: break
            b=min(b,steps)
            if a: p=parse(case.source)
            env={"velocity":states[j,a+1:b+1,2:4],"position":states[j,a+1:b+1,:2],
                 "force":actions[j,a:b],"time":time_axis[a:b]}
            for _,values in p.values("REQUIRE",env):
                actual,target,*margin=values
                violation[a:b]=np.maximum(violation[a:b],np.maximum(0,np.abs(actual-target)-(margin[0] if margin else .13)))
            ss=a+min(SETTLE,max(1,(b-a)//2)) if len(intervals)>1 else min(SETTLE,b-1)
            mask[ss:b]=True
            post=states[j,ss+1:b+1,2:4]
            hit=np.flatnonzero(np.all(np.abs(d[a:b])<.15,axis=1))
            first=next((index for index in hit if np.all(np.abs(d[a+index:min(a+index+8,b)])<.15)),None)
            segment.append({"target":list(case.goal),"achieved":post.mean(0).tolist(),
                  "settle_s":None if first is None else float(first*DT),
                  "overshoot_x":float(np.max(np.maximum(0,np.sign(case.goal[0]-states[j,a,2])*d[a:b,0]))),
                  "overshoot_y":float(np.max(np.maximum(0,np.sign(case.goal[1]-states[j,a,3])*d[a:b,1])))})
        actual=states[j,1:,2:4]
        fixed=t.fixed_axis
        fixed_res=None if fixed<0 else float(np.abs(raw[j,:,fixed]-t.fixed).mean())
        achieved=actual[mask].mean(0)
        target=asked[j,mask].mean(0)
        err=np.abs(achieved-target)
        xy=d[mask] if fixed<0 else d[mask][:,[1-fixed]]
        track=np.all(violation[mask]<1e-6) or np.mean(violation[mask]<=1e-6)>=.95
        fixed_fraction=None if fixed<0 else float(np.mean(np.abs(actions[j,:,fixed]-t.fixed)<.05))
        item={"id":t.eid,"test":t.suite,"variant":t.variant,"architecture":architecture,
              "intervention":intervention,"assignment_enforced":enforce,
              "tokens":len(tokens(parse(t.source))),"expr_depth":t.depth,"observable":t.observable,
              "target_x":float(target[0]),"target_y":float(target[1]),"achieved_x":float(achieved[0]),
              "achieved_y":float(achieved[1]),"steady_error_x":float(err[0]),"steady_error_y":float(err[1]),
              "relative_x":float(err[0]/abs(target[0])) if abs(target[0])>=.1 else None,
              "relative_y":float(err[1]/abs(target[1])) if abs(target[1])>=.1 else None,
              "mae":float(np.abs(xy).mean()),"rmse":float(np.sqrt(np.square(xy).mean())),
              "satisfaction":float(np.mean(violation[mask]<=1e-6)),
              "violation_magnitude":float(violation[mask].mean()),
              "violation_seconds":float(DT*np.sum(violation[mask]>1e-6)),
              "success":int(track and (fixed_fraction is None or fixed_fraction>=.95)),
              "tracking_success":int(track),"raw_fixed_mae":fixed_res,"fixed_fraction":fixed_fraction,
              "action_mse":float(np.square(raw[j]-labels[j]).mean()),
              "action_mean_x":float(raw[j,:,0].mean()),"action_mean_y":float(raw[j,:,1].mean()),
              "action_rms":float(np.sqrt(np.square(actions[j]).mean())),
              "saturation":float(np.mean(np.abs(actions[j])>=MAX_FORCE-.01)),
              "segments":segment,"physics":list(t.physical),"tokens_present":len(tokens(parse(t.source))),
              "infer_and_sim_us_step":float(runtime*1e6/(n*steps))}
        rows.append(item)
        if capture:
            all_traces[j]={"case":t.source,"phases":[[a,c.source] for a,c in intervals],
                           "physics":list(t.physical),"row":item,"state":states[j,1:].tolist(),
                           "raw":raw[j].tolist(),"action":actions[j].tolist(),
                           "goal":asked[j].tolist(),"violation":violation.tolist(),"dt":DT}
    return rows,all_traces,raw
