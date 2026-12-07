"""Validate physical objective feasibility before training any policy."""
import argparse
from pathlib import Path

import numpy as np

from .artifacts import Artifacts
from .evaluate import run
from .media import render_trace
from .physics import CASE_SEEDS,STEPS,TESTS,Ticket,arrays,bank,compile_tokens,generate
from .dsl import parse,tokens

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    root=a.output
    artifacts=Artifacts(root)
    cases,dt=bank("test",16)
    va,_=bank("validation",96)
    train,_=bank("train",160)
    for pool in (cases,va,train): compile_tokens(pool)
    records,traces,_=run(cases+va,"expert",capture=True)
    aggregates={}
    for row in records:
        group=row["test"]+"-"+row["variant"]
        aggregates.setdefault(group,[]).append(row)
    metrics=[{"family":key,"episodes":len(rows),"mean_satisfaction":float(np.mean([r["satisfaction"] for r in rows])),
                     "mean_mae":float(np.mean([r["mae"] for r in rows])),
                     "saturation":float(np.mean([r["saturation"] for r in rows])),
                     "failed_episodes":sum(1-r["success"] for r in rows)} for key,rows in aggregates.items()]
    chosen={}
    for j,v in traces.items():
        row=v["row"]
        group=row["test"]+"-"+row["variant"]
        if group not in chosen and row["test"] in ("T1","T3","T5","T8","T9","T10"):
            chosen[group]=v
    for key,v in chosen.items():
        name=f"media/expert-{key}.trace.json"
        artifacts.json(name,v)
        render_trace(root/name)
    bad=[r for r in metrics if r["mean_satisfaction"]<.96]
    artifacts.json("expert_validation.json",{"families":metrics,"passed":not bad,"dt":.05,"steps":STEPS,
             "seed_families":CASE_SEEDS,"teacher_episodes":len(records),
             "control_steps":len(records)*STEPS,"failure_ids":[r["id"] for r in records if not r["success"]]})
    print(f"Expert gate evaluated {len(records)} episodes. Minimum family satisfaction {min(r['mean_satisfaction'] for r in metrics):.3f}.")
    if bad: raise RuntimeError(f"Expert feasibility failed {bad}")

if __name__=="__main__":
    main()
