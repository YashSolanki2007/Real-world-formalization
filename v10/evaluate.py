"""V10 experimental cells on matched scenes using the V6 outcome scorer."""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v52.physics import Simulator
from v6.cases import evaluation,scene_hash
from v6.rollout import play
from v8.evaluate import annotate_views,stage_metrics
from v9.control import Controller
from .fixtures import RESULT,make
from .planner import Planner


SEEDS=(1741,2647,3571)


def run(out,mode,subset,select,stress=False):
    torch.set_num_threads(2)
    tests=make(out)
    tests["same_scene_no_impulse"]=[replace(c,physics="familiar") for c in tests["disturbance"]]
    tests["original"]=[c for c in evaluation("test",24) if c.suite in ("familiar","structural","structural_edit","axis_swap","robustness")]
    chosen={k:tests[k] for k in subset}
    art=Artifacts(out)
    sim=Simulator()
    candidates=[]
    if mode in ("nominal","all"):
        candidates.extend((("v9",0,lambda:Controller(teacher=True)),("one",0,lambda:Planner(1)),("two",0,lambda:Planner(2)),
                           ("two_immediate",0,lambda:Planner(2,immediate=True)),("two_open_clearance",0,lambda:Planner(2,clearance=False))))
    if mode in ("learned","all"):
        from .response import load
        for seed in SEEDS:
            for history in (False,True):
                label="history" if history else "current"
                home=out/"contact_stress" if stress else out
                model=load(home/"checkpoints"/f"{label}-{seed}.pt")
                candidates.append((f"stress_{label}" if stress else label,seed,lambda model=model:Planner(2,response=model,immediate=True)))
    for name,seed,policy_factory in candidates:
        if select and name not in select: continue
        for split,cases in chosen.items():
            start=time.perf_counter()
            all_rows=[]; logs=[]; clips={}
            controller=policy_factory()
            for c in cases:
                capture=split in ("coordination","edits") and seed in (0,1741)
                rows,views,data=play(sim,c,name,controller,capture=(0,) if capture else ())
                trace,metrics=stage_metrics(controller,data)
                for metric,index in zip(metrics,range(len(metrics))):
                    metric["early_replans"]=sum(int(machine.interruptions[index]) for machine in controller.transitions if hasattr(machine,"interruptions"))
                    if len(c.phases)>1:
                        edit_tick=c.phases[1][0]
                        metric["contact_at_edit"]=int(data["contact"][index,edit_tick-1,:3].any())
                if views: clips[c.name]=annotate_views(views,trace)[0]
                events=[event for machine in controller.transitions for event in getattr(machine,"events",())]
                assert all(e["candidate_predictions"]<=32 for e in events)
                assert not any(row["planned_steps"] for row in rows)
                assert all(row["enforced_fixed_error"] is None or row["enforced_fixed_error"]<1e-7 for row in rows)
                logs.extend({**e,"family":c.name,"episode":int(c.ids[e["episode_index"]])} for e in events)
                hashes={int(c.ids[i]):scene_hash(c,i) for i in range(len(c.ids))}
                all_rows.extend({**row,**m,"split":split,"controller":name,"seed":seed} for row,m in zip(rows,metrics))
                assert all(hashes[row["id"]]==row["scene"] for row in rows)
            ev={"rows":all_rows,"events":logs,"clips":clips,"cpu_seconds":time.perf_counter()-start}
            art.json(f"evaluation/{split}-{name}-{seed}.json",ev)
            print(name,seed,split,f"{sum(r['success'] for r in all_rows)}/{len(all_rows)}",f"{len(logs)} decisions",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--mode",choices=("nominal","learned","all"),default="nominal")
    p.add_argument("--splits",default="development,coordination,disturbance,edits,original")
    p.add_argument("--only",default="")
    p.add_argument("--stress",action="store_true")
    a=p.parse_args();run(a.out,a.mode,a.splits.split(","),a.only.split(",") if a.only else (),a.stress)
