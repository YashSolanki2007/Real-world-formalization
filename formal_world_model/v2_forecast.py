"""Independent observable dynamics diagnostics and history intervention tests."""
from collections import defaultdict

import numpy as np
import torch

from .v2_data import task_program
from .v2_environment import make_world
from .v2_protocol import DELIVER, OUTCOMES, PLACE, formal_tables, simulation_scope
from .v2_rollout import projected, tensors


def collect(cases, transitions=24, seed=7705):
    rng=np.random.default_rng(seed)
    steps=[]; sequences=[]
    for case in cases:
        program=task_program(case["task"],case.get("new_rule"))
        with simulation_scope("data"):
            world=make_world(case["seed"],case["noise"],held_out=case["held"],radius=case["radius"],
                             independent_movement=case.get("independent_movement",False))
            observation=world.observable()
            history=[]
            records=[]
            for i in range(transitions):
                action=world.teacher(program) if rng.random()<.63 else int(rng.integers(7))
                following,event=world.step(action,program,uniform=rng.random())
                record=(observation,tuple(history[-32:]),program,action,event,following,case["seed"])
                records.append(record)
                steps.append(record)
                history.append((action+1,observation.surface[observation.agent]+1,event+1))
                observation=following
        for offset in (0,7,14):
            if len(records)>=offset+5:
                sequences.append(records[offset:offset+5])
    return steps,sequences


def calibration(probability,y,invalid):
    row=torch.arange(len(y),device=y.device)
    nll=-probability[row,y].clamp_min(1e-12).log()
    confidence,predicted=probability.max(dim=-1)
    correctness=(predicted==y).float()
    intervals=(confidence*10).long().clamp(0,9)
    ece=0.0
    for bin in range(10):
        members=intervals==bin
        if members.any():
            ece+=float(members.float().mean()*(correctness[members].mean()-confidence[members].mean()).abs())
    event_ids=torch.arange(OUTCOMES,device=y.device)
    collision=(event_ids<36)&(event_ids%2==1)
    delivery=(event_ids>=DELIVER)&(event_ids<PLACE)
    violation_prob=(probability*invalid).sum(-1)
    actual_violation=invalid[row,y].float()
    delivery_prob=probability[:,delivery].sum(-1)
    actual_delivery=delivery[y].float()
    ranked,indices=probability.sort(dim=-1,descending=True,stable=True)
    covered=(ranked.cumsum(-1)-ranked)<=.9
    has_actual=((indices==y[:,None])&covered).any(-1)
    return {"event_nll":float(nll.mean()),"event_accuracy":float(correctness.mean()),"ece10":ece,
            "prediction_set_90_coverage":float(has_actual.float().mean()),
            "prediction_set_mean_size":float(covered.float().sum(-1).mean()),
            "collision_brier":float((probability[:,collision].sum(-1)-collision[y].float()).square().mean()),
            "violation_brier":float((violation_prob-actual_violation).square().mean()),
            "violation_accuracy_50":float(((violation_prob>=.5)==actual_violation.bool()).float().mean()),
            "delivery_brier":float((delivery_prob-actual_delivery).square().mean()),
            "delivery_accuracy_50":float(((delivery_prob>=.5)==actual_delivery.bool()).float().mean()),
            "events":len(y)},nll.cpu().numpy()


@torch.inference_mode()
def diagnostics(core,cases,device):
    samples,windows=collect(cases)
    invalid=torch.as_tensor(np.stack([formal_tables(o,p)[2] for o,h,p,a,e,after,seed in samples]),device=device)
    y=torch.as_tensor([row[4] for row in samples],device=device)
    rows=[]
    loss_arrays={}
    for length,shuffle in ((0,False),(1,False),(4,False),(8,False),(16,False),(32,False),(32,True)):
        blocks=[]
        for offset in range(0,len(samples),384):
            shot=samples[offset:offset+384]
            o,h,p,a,*_=zip(*shot)
            data,_,_=tensors(o,h,p,"A",device)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=core.encode(data,length,shuffle)
                logits=core.dynamics(z,torch.as_tensor(a,device=device))
            blocks.append(logits.float().softmax(-1))
        values,loss=calibration(torch.cat(blocks),y,invalid)
        row_label="shuffled" if shuffle else str(length)
        rows.append({"history":row_label,**values})
        loss_arrays[row_label]=loss
    grouping=defaultdict(list)
    difference=loss_arrays["32"]-loss_arrays["1"]
    for sample,value in zip(samples,difference):
        grouping[sample[-1]].append(value)
    d=np.array([np.mean(x) for x in grouping.values()])
    picks=np.random.default_rng(8271).integers(0,len(d),(2000,len(d)))
    ci=[float(d.mean()),*np.quantile(d[picks].mean(1),(.025,.975)).tolist()]
    forecasts=[]
    obs=[w[0][0] for w in windows]
    histories=[w[0][1] for w in windows]
    programs=[w[0][2] for w in windows]
    for step in range(5):
        a=[w[step][3] for w in windows]
        data,_,_=tensors(obs,histories,programs,"A",device)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=core.encode(data,32)
            choices=core.dynamics(z,torch.as_tensor(a,device=device)).argmax(-1).tolist()
        histories=[(*h,(action+1,o.surface[o.agent]+1,event+1))[-32:]
                   for h,action,o,event in zip(histories,a,obs,choices)]
        obs=[projected(o,event,p) for o,event,p in zip(obs,choices,programs)]
        if step in (0,2,4):
            actual=[w[step][5] for w in windows]
            exact=lambda x,y: x.agent==y.agent and x.carrying==y.carrying and x.deposited==y.deposited
            forecasts.append({"horizon":step+1,"observable_exact":float(np.mean([exact(x,y) for x,y in zip(obs,actual)])),
                              "agent_accuracy":float(np.mean([x.agent==y.agent for x,y in zip(obs,actual)])),
                              "windows":len(windows)})
    return {"history":rows,"history32_minus_1_nll_ci":ci,"multistep_modal":forecasts}
