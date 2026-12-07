"""Post hoc matched delegation and an analytically infeasible diagnostic."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .artifacts import Artifacts
from .evaluate import run
from .media import render_trace
from .physics import MAX_FORCE,STEPS,bank,finite_root,ticket
from .report import load,write_csv
from .train import frozen_hash,make

def delegation_set(count):
    cases=[]
    for k in range(count):
        rng=np.random.default_rng(8182981+k)
        row=ticket(rng,k,"T1","base",8182981+k)
        obs=row.initial
        # This pair changes only the fixed assignment. The mandatory objective is constant.
        target=.88+.2*np.sin(k)
        coef=.88
        setup="OBSERVE position, velocity, time"
        objective=f"REQUIRE TRACK(velocity.x + {coef:.2f} * velocity.y, {target:.5f}, .13)"
        for axis,bound,label in ((0,-.62,"fixed-x-low"),(0,.68,"fixed-x-high"),(1,.30,"fixed-y")):
            fixed_vel=float(finite_root(np.asarray(bound+row.physical[4+axis]),row.physical[1],0.,0.))
            goal=[fixed_vel,(target-fixed_vel)/coef] if axis==0 else [target-coef*fixed_vel,fixed_vel]
            ax=["x","y"][axis]
            opp=["y","x"][axis]
            source="\n".join((setup,objective,f"FIX force.{ax} = {bound}",f"PREDICT force.{opp}"))
            cases.append(replace(row,source=source,terms=((1.,coef),),objective_values=(target,),goal=tuple(goal),
                observable="hidden",linear=((1.,coef),(1.,coef)),depth=3,variant=label,suite="delegation-paired",
                initial=obs,fixed_axis=axis,fixed=bound))
    return cases

def infeasible_set(count):
    ret=[]
    for j in range(count):
        seed=9239531+j
        row=ticket(np.random.default_rng(seed),j,"T1","base",seed)
        goal=9.5+j*.27
        drag=1.1+j*.04
        quad=.34
        phy=(1.2,drag,quad,0.,0.,0.,0.,0.)
        cap=float(finite_root(np.asarray(MAX_FORCE),drag,quad,0.))
        source=(f"OBSERVE velocity\nPARAMETER mass = 1.2\nPARAMETER drag = {drag:.4f}\n"
                f"PARAMETER resistance = .34\nDEFINE f(q): -(drag*q+resistance*q*abs(q))\n"
                f"DESCRIBE relation = f(velocity.x)\nREQUIRE TRACK(velocity.x, {goal:.4f}, .13)\n"
                "REQUIRE TRACK(velocity.y, 0, .13)\nPREDICT force.x, force.y")
        assert cap<goal-.13
        ret.append((replace(row,source=source,terms=((1.,0.),(0.,1.)),objective_values=(goal,0.),
                     goal=(goal,0.),tol=(.13,.13),physical=phy,fixed=-0.,fixed_axis=-1,
                     observable="full",described=quad,preference=0,suite="infeasible",variant="authority"),cap))
    return ret

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--count",type=int,default=18)
    a=p.parse_args()
    out=a.output
    models,_=load(out)
    art=Artifacts(out)
    paired=delegation_set(a.count)
    impossible=infeasible_set(8)
    all_rows=[]
    invalid=[]
    structural=[]
    hard,_=bank("test",a.count,("T3","T10"))
    hard=[p for p in hard if p.suite=="T3" or p.variant=="correct"]
    torch.set_num_threads(3)
    for r in models:
        cfg=r["config"]; arch=cfg["architecture"]; seed=cfg["seed"]
        partial=f".runtime/diagnostics/{arch}-s{seed}-n{a.count}.json"
        destination=out/partial
        if destination.is_file():
            prior=json.loads(destination.read_text())
            if prior["hash"]==r["weights_sha256_before_and_after"]:
                all_rows.extend(prior["delegation"])
                invalid.extend(prior["infeasible"])
                structural.extend(prior["structural"])
                continue
        start_pair,start_invalid,start_structural=len(all_rows),len(invalid),len(structural)
        m=make(arch,cfg["width"],cfg["layers"])
        chk=next(q for q in r["checkpoints"] if q["epoch"]==cfg["epochs"])
        state=torch.load(out/chk["file"],map_location="cpu",weights_only=True)
        m.load_state_dict(state["state_dict"],strict=True)
        if frozen_hash(m)!=r["weights_sha256_before_and_after"]:
            raise ValueError("Frozen checksum differs from training evaluation")
        for enforced in (False,True):
            results,traces,actions=run(paired,arch,m,enforce=enforced,capture=True)
            for j in range(0,len(results),3):
                low,high,other=results[j:j+3]
                wanted=high["target_y"]-low["target_y"]
                achieved=high["achieved_y"]-low["achieved_y"]
                for i,x in enumerate((low,high,other)):
                    x.update({"seed":seed,"parameters":r["parameters"],"declared_objective_fixed_across_pair":True,
                              "desired_low_to_high_delta_y":wanted,"actual_low_to_high_delta_y":achieved,
                              "paired_initial_state_force_y_change":float(actions[j+1,0,1]-actions[j,0,1])})
                    all_rows.append(x)
            if arch in ("C","D","E") and seed==1741:
                for ix,name in enumerate(("fixed-x-low","fixed-x-high","fixed-y")):
                    record=traces[ix]
                    record["row"].update({"epoch":cfg["epochs"],"parameters":r["parameters"]})
                    path=f"media/delegation/{arch}-{name}-{'enforced' if enforced else 'raw'}.trace.json"
                    art.json(path,record)
                    render_trace(out/path)
        rows,_,_=run([x[0] for x in impossible],arch,m)
        invalid.extend({**q,"seed":seed,"feasible":False,"force_limited_steady_speed_upper_bound":item[1]}
                       for q,item in zip(rows,impossible))
        if arch in "CDE":
            clean,_,base=run(hard,arch,m)
            for tag in ("none","null","shuffle","remove_definition","no_history","as_preference"):
                if tag=="none":
                    scores,actions=clean,base
                else:
                    scores,_,actions=run(hard,arch,m,intervention=tag)
                for j,v in enumerate(scores):
                    structural.append({**v,"seed":seed,"parameters":r["parameters"],
                        "baseline_matched_satisfaction":clean[j]["satisfaction"],
                        "initial_action_change_l2":float(np.linalg.norm(actions[j,0]-base[j,0])),
                        "closed_loop_action_change_l2":float(np.linalg.norm(actions[j]-base[j],axis=-1).mean())})
        if frozen_hash(m)!=r["weights_sha256_before_and_after"]: raise ValueError("Frozen model changed")
        art.json(partial,{"hash":r["weights_sha256_before_and_after"],"delegation":all_rows[start_pair:],
                          "infeasible":invalid[start_invalid:],"structural":structural[start_structural:]})
        print(f"Diagnostics {arch} {seed}",flush=True)
    write_csv(out/"fixed_assignment_counterfactuals.csv",all_rows)
    write_csv(out/"infeasible_diagnostics.csv",invalid)
    write_csv(out/"structural_conditioning_ablations.csv",structural)

if __name__=="__main__":
    main()
