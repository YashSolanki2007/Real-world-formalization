"""Validation-only refinement of the high-speed teacher family."""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from .gait import parse
from .sim import NOMINAL,UNFAMILIAR,Simulation
from .teacher import decode,process,search,simulate
from .train import read,write


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    root=a.out
    previous=read(root/"teacher.json")
    start=time.perf_counter()
    q_path=root/"teacher_fast_refinement.jsonl"
    low=[]
    with (root/"teacher_search.jsonl").open() as stream:
        for line in stream:
            record=json.loads(line)
            if record["stage"]=="selection_validation" and record.get("target") in (2.15,3.15):
                low.append(record)
    vectors=[np.array(min((row for row in low if row["target"]==target),key=lambda row:row["loss"])["candidate"])
             for target in (2.15,3.15)]
    best=[]
    sim=Simulation()
    with q_path.open("w") as log:
        with mp.get_context("fork").Pool(a.workers,initializer=process) as pool:
            for i,initial in enumerate(vectors):
                best.append(search(pool,3.15,initial,240,78109+i,log,8+i))
    high=min(best,key=lambda row:row[1][0])
    updated=deepcopy(previous)
    chosen=previous["gaits"][-1]
    changed=high[1][0]<chosen["selection_loss"]
    if changed:
        vector,(score,results)=high
        program,*gains=decode(vector,3.15,sim.limits)
        program=parse(program.document(),sim.limits)
        clear={}
        for control in ("teacher","cpg","pd"):
            clear[control]=[simulate(sim,program,gains,seed,physics,200,control) for seed,physics in
                             ((11361,NOMINAL),(11553,NOMINAL),(22181,UNFAMILIAR))]
        updated["gaits"][-1]={"program":program.document(),"gains":gains,"selection_loss":score,
                             "selection":results,"diagnostics":clear}
        updated["nominal_test_speeds"][-1]=float(np.mean([e["forward"] for e in clear["teacher"][:2]]))
    rows=[x for line in q_path.read_text().splitlines() for x in json.loads(line)["details"]]
    updated["total_simulator_interactions"]+=sum(r["steps"] for r in rows)+1800*changed
    updated["total_candidate_episodes"]+=len(rows)+9*changed
    elapsed=time.perf_counter()-start
    updated["development_wall_seconds"]+=elapsed
    updated["high_speed_refinement"]={"selected_by_validation":changed,"seconds":elapsed,
                                      "baseline_validation_loss":chosen["selection_loss"],
                                      "refined_validation_loss":high[1][0]}
    write(root/"teacher_pre_fast_refinement.json",previous)
    write(root/"teacher.json",updated)
    write(root/"formal_program_examples.json",[x["program"] for x in updated["gaits"]])
    print("REFINED",updated["nominal_test_speeds"],updated["total_simulator_interactions"],flush=True)


if __name__=="__main__":
    main()
