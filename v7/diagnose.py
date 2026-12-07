"""Matched contact and phase diagnostics on a small fixed V6 test subset."""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from v52.physics import Simulator
from v5.artifacts import Artifacts
from v6.cases import evaluation
from v6.data import RESULT as BASE
from v6.evaluate import load as old_load
from v6.interface import compile, execute
from v6.model import Frozen as OldFrozen
from v6.report import write_csv
from v6.rollout import play
from .formal import ENV_TYPES, compile_library, dot, normalize, physical_inputs
from .model import Frozen, RESULT, load


FIXTURES = {("familiar", "place_a"), ("structural", "midpoint"), ("structural", "weighted"),
            ("structural", "formation"), ("structural_edit", "midpoint"), ("dependency_edit", "place_a"),
            ("axis_swap", "feasible"), ("axis_swap", "infeasible")}
SCALING = BASE.with_name("active_blueprint_manipulation_v6_1_scaling")
CHANNEL = {}
index = 0
for name, typ in ENV_TYPES.items():
    size = 2 if typ == "vec2" else 1
    CHANNEL[name] = slice(index, index+size)
    index += size


def phase_metrics(case, rows, data):
    views = data["observation"]
    n = len(rows)
    hit = data["contact"][:, :, :3].astype(bool)
    for phase, (start, source) in enumerate(case.phases):
        stop = case.phases[phase+1][0] if phase+1 < len(case.phases) else hit.shape[1]
        ticks = np.arange(start, stop)
        steps = len(ticks)
        state = views[:, ticks]
        hist = np.stack((views[:, np.maximum(0, ticks-1)], state), axis=2).reshape(-1,2,5,6)
        geom = np.repeat(case.geometry, steps, axis=0)
        regions = np.repeat(case.phase(start)[2], steps, axis=0)
        goal = execute(compile(source),hist[:,-1],geom,regions,np.tile(ticks,n))
        env, proc = physical_inputs(hist,geom,goal.records,goal.jacobians,np.tile(ticks-start,n),True,compile_library())
        measured = env.reshape(n,steps,*env.shape[1:])
        procedure = proc.reshape(n,steps,*proc.shape[1:])
        req = goal.records.reshape(n,steps,*goal.records.shape[1:])
        pursuing = (req[...,3] > 0) & np.isin(req[...,8],(0.,.5)) & ~req[...,9].astype(bool)
        relevant = pursuing[...,None] & measured[...,CHANNEL["direction_valid"]][...,0].astype(bool)
        alignment = measured[...,CHANNEL["approach_alignment"]][...,0]
        lateral = measured[...,CHANNEL["lateral_offset"]][...,0]
        aligned = relevant & (alignment >= .76) & (lateral <= .065)
        phase_hit = hit[:,start:stop]
        relevant_hit = phase_hit[:,:,None,:] & relevant
        off_target = phase_hit & ~relevant.any(axis=2)
        productive = relevant_hit & (measured[...,CHANNEL["velocity_alignment"]][...,0] > .025)
        commands = normalize(data["action"][:,start:stop])[0]
        flip = dot(commands[:,1:],commands[:,:-1]) < -.5
        for j, row in enumerate(rows):
            reached = bool(aligned[j].any())
            contacted = bool(relevant_hit[j].any())
            pushed = bool(productive[j].any())
            stable = int(np.max(np.convolve(productive[j].any(axis=(1,2)), np.ones(3,dtype=int), "same"))) >= 3
            first = np.flatnonzero(relevant_hit[j].any(axis=(1,2)))
            incidental = np.flatnonzero(off_target[j].any(1))
            wrong = bool(len(incidental) and (not len(first) or incidental[0] < first[0]))
            movable_binding=goal.dependencies[:,1:4,:].any(axis=(0,2))
            drift=np.linalg.norm(data["states"][j,start:stop+1,1:4,:2]-data["states"][j,start,1:4,:2],axis=-1)
            unrelated_drift=float(drift[:,~movable_binding].max()) if (~movable_binding).any() else None
            success = row["phases"][phase]["success"]
            reason = "phase success"
            if not success:
                if case.suite=="axis_swap" and case.name=="infeasible" and phase==1: reason="restricted-axis negative control"
                elif wrong and not contacted: reason="contacted a non-target first and never contacted a target"
                elif not contacted and not reached: reason="no aligned approach or target contact"
                elif not contacted: reason="aligned approach without target contact"
                elif not pushed: reason="target contact without objective-aligned object motion"
                elif not stable: reason="objective-aligned movement was intermittent"
                else: reason="sustained aligned pushing followed by incomplete phase"
            yield {"suite":case.suite,"family":case.name,"scene":row["scene"],"id":row["id"],"phase":phase,
                   "primary_observation":reason,"phase_success":success,"episode_success":row["success"],
                   "aligned_approach":int(reached),"target_contact":int(contacted),"productive_contact":int(pushed),
                   "sustained_pushing":int(stable),"incidental_contact_first":int(wrong),
                   "command_reversal_fraction":float(flip[j].mean()),"safety_failure":row["persistent_safety_failure"],
                   "max_unrelated_object_drift_m":unrelated_drift,
                   "final_margin_violation":row["phases"][phase]["violation"],
                   "procedure_reposition_steps":int(procedure[j,...,6].any(axis=(1,2)).sum())}


def controllers(out, baseline):
    for seed in (1741,2647,3571):
        model,*_=old_load(SCALING/"checkpoints"/f"D-s{seed}-w132.pt")
        yield "scaled_D",seed,OldFrozen(model)
    yield "contact",0,None
    if not baseline:
        for path in sorted((out/"checkpoints").glob("*.pt")):
            model,cfg,*_=load(path)
            yield cfg["architecture"],cfg["seed"],Frozen(model)


def run(out, baseline):
    sim=Simulator()
    torch.set_num_threads(2)
    cases=[c.choose(np.arange(6)) for c in evaluation("test",24) if (c.suite,c.name) in FIXTURES]
    initial=time.perf_counter()
    all_rows=[]
    for name,seed,policy in controllers(out,baseline):
        for c in cases:
            rows,_,data=play(sim,c,name,policy)
            all_rows.extend({"controller":name,"seed":seed,**metric} for metric in phase_metrics(c,rows,data))
    name="pretraining_failures" if baseline else "failure_stages"
    write_csv(out/f"{name}.csv",all_rows)
    elapsed=time.perf_counter()-initial
    Artifacts(out).json(f"{name}_accounting.json",{"cpu_wall_seconds":elapsed,"phase_observations":len(all_rows)})
    print(f"{name}: {len(all_rows)} phase-level observations in {elapsed:.1f}s",flush=True)
    return all_rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=RESULT)
    parser.add_argument("--baseline",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows=run(args.out,args.baseline)
    if args.baseline:
        subset=[r for r in rows if r["controller"]=="scaled_D" and r["suite"] in ("structural","structural_edit")]
        print(Counter(r["primary_observation"] for r in subset if not r["phase_success"]))


if __name__ == "__main__":
    main()
