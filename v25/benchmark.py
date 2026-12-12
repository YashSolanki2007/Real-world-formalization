"""Matched, frozen Go1 rollouts with independently editable task and math programs."""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from v24.actors import actor, counts
from v24.benchmark import course, paired_edits, score
from v24.dsl import compile_program
from v24.geometry import command, goal_features, relative
from v24.runtime import Runtime
from v25.blueprints import SCALE
from v25.data import REFERENCE
from v25.deploy import Controller,Variant,digest
from v25.world import Arena,DT,candidates


CONTROL_PERIOD=3


def batches(seed,count,terrain,lengths=(1,4,10,20),edit=False):
    if edit:
        yield list(paired_edits(1_770_000+seed*101))
        return
    for n in lengths:
        yield [course(730_000+seed*10_000+n*300+i,n,"composition") for i in range(count)]
    if 4 in lengths:
        yield [course(615_000+seed*100+i,4,"familiar") for i in range(count)]


def roll(sim,trials,policy,controller,*,film=False):
    data=[sim.new(t.seed,t.yaw) for t in trials]
    state=[Runtime(compile_program(t.source,t.points),t.points) for t in trials]
    n=len(data)
    prev=last=np.zeros((n,12),np.float32)
    offsets=np.zeros_like(prev)
    history=[None]*n
    accum=np.zeros((n,9))
    walls=np.zeros(n)
    scans=np.zeros(n)
    switches=np.zeros(n)
    applied=set()
    movie=[]
    time={key:0. for key in ("policy_seconds","math_seconds","predictor_seconds","score_seconds",
                             "simulator_seconds","sensing_seconds","interpreter_seconds")}
    for tick in range(8200):
        t0=perf_counter()
        sample=[sim.sense(d,a) if m.status=="running" else None for d,a,m in zip(data,prev,state)]
        time["sensing_seconds"]+=perf_counter()-t0
        living=[i for i,s in enumerate(sample) if s is not None]
        if not living:
            break
        t0=perf_counter()
        ask={}
        for i in living:
            if tick==trials[i].edit_at and state[i].status=="running":
                state[i].replace(compile_program(trials[i].edit_source,trials[i].points),trials[i].points)
                applied.add(i)
            req=state[i].update(sample[i])
            if req is not None:
                ask[i]=req
        time["interpreter_seconds"]+=perf_counter()-t0
        if not ask:
            break
        # Fixed batch width avoids recompilation as scenes finish.
        is_active=np.array([i in ask for i in range(n)])
        proprio=np.stack([s.proprio if s is not None else np.zeros(45,np.float32) for s in sample])
        pose=np.stack([s.pose if s is not None else np.zeros(3) for s in sample])
        targets=np.stack([ask[i].goal if i in ask else pose[i] for i in range(n)])
        skills=np.array([ask[i].skill if i in ask else 2 for i in range(n)])
        velocity=np.array([ask[i].speed if i in ask else 0. for i in range(n)],np.float32)
        err=relative(pose,targets).astype(np.float32)
        geo=goal_features(proprio,err,skills,velocity).astype(np.float32)
        desired=command(err,skills,velocity).astype(np.float32)
        t0=perf_counter()
        baseline=np.asarray(policy(geo))
        time["policy_seconds"]+=perf_counter()-t0
        if tick%CONTROL_PERIOD==0:
            t0=perf_counter()
            raw=np.zeros((n,19),np.float32)
            for i in ask:
                _,raw[i],history[i]=sim.observe(data[i],prev[i],history[i],sample=sample[i],
                                                interval=DT*CONTROL_PERIOD)
                accum[i,6:9]+=raw[i,[4,3,2]]
            time["sensing_seconds"]+=perf_counter()-t0
            u=candidates(baseline,skills)
            if controller.variant.method=="A":
                pick=np.zeros(n,dtype=int)
                q=np.zeros((n,7,5),np.float32)
                cost=np.zeros((n,7),np.float32)
                base=prediction=delta=sigma=q
            else:
                pick,cost,base,prediction,delta,sigma,times=controller.evaluate(proprio,raw,u,geo[:,45:],desired)
                for key,val in times.items():
                    time[key]+=val
            offsets=u[np.arange(n),pick]-baseline
            scans+=is_active
            switches+=is_active*(pick!=0)
            if film and 0 in ask:
                i=0
                chosen=int(pick[0])
                movie.append({"qpos":data[0].qpos.tolist(),"tick":tick,"skill":state[0].active.name,
                     "completed":len(state[0].completed),"target":list(map(float,ask[0].goal)),
                     "method":controller.variant.method,"profile":controller.variant.profile,
                     "scores":cost[0].tolist(),"choice":chosen,"action":u[0,chosen].tolist(),
                     "base":(base[0,chosen]*SCALE).tolist(),"prediction":(prediction[0,chosen]*SCALE).tolist(),
                     "residual":(delta[0,chosen]*SCALE).tolist(),"sigma":(sigma[0,chosen]*SCALE).tolist(),
                     "measurement":raw[0,:5].tolist(),"program":trials[0].source})
        act=np.clip(baseline+offsets,-1,1)
        t0=perf_counter()
        for i in ask:
            s=sample[i]
            sim.step(data[i],act[i])
            distance=np.linalg.norm(data[i].qpos[:2]-s.pose[:2])
            walls[i]+=max(0,data[i].ncon)
            accum[i,:6]+=(1.,distance,abs(s.proprio[0]-desired[i,0]),abs(s.proprio[5]-desired[i,2]),
                           s.power*DT,float(np.abs(act[i]).mean()))
        time["simulator_seconds"]+=perf_counter()-t0
        prev,last=last,act
    result=[]
    for i,(trial,m,stats) in enumerate(zip(trials,state,accum)):
        ok,passed,total=score(trial,m)
        ok=bool(ok and (trial.edit_at<0 or i in applied))
        ticks,distance,velocity_err,yaw,energy,action,slip,gap,tilt=map(float,stats)
        result.append({"case_seed":trial.seed,"group":trial.group,"success":ok,"passed":passed,"skills":total,
                       "program":trial.source,"edited_program":trial.edit_source,"edit_applied":i in applied,
                       "status":m.status,"seconds":ticks*DT,"distance":distance,
                       "velocity_mae":velocity_err/max(ticks,1),"yaw_rate_mae":yaw/max(ticks,1),"work_proxy": energy,
                       "motor_abs":action/max(ticks,1),"evaluations":int(scans[i]),"switches":int(switches[i]),
                       "slip_proxy":slip/max(scans[i],1),"clearance":gap/max(scans[i],1),
                       "tilt":tilt/max(scans[i],1),"contact_pairs_per_tick":walls[i]/max(ticks,1)})
    time["active_ticks"]=float(accum[:,0].sum())
    time["decisions"]=float(scans.sum())
    return result,time,movie


def parse_variant(text):
    parts=text.split(":")
    values=[*parts,*["base","mixed","36","0"][len(parts)-1:]]
    return Variant(values[0],values[1],values[2],int(values[3]),int(values[4]))


def run(args):
    policy=jax.jit(jax.vmap(actor(args.reference,args.reference_width,52,12)))
    args.out.mkdir(parents=True,exist_ok=True)
    base=counts(args.reference)["deterministic"]
    for seed in args.seeds:
        for terrain in args.terrains:
            sim=Arena(terrain)
            group=list(batches(seed,args.count,terrain,args.lengths,args.edit))
            for variant in args.variants:
                stem=f"{seed}-{terrain}-{variant.name}"+("-edit" if args.edit else "")
                dst=args.out/f"{stem}.json"
                if dst.exists() and args.resume:
                    continue
                ctl=Controller(args.models,variant,seed,include=args.reference,physics_file=args.physics_file)
                before=digest(ctl.paths)
                rows,timing,replays=[],[],{}
                for bank in group:
                    film=args.film and seed==args.seeds[0] and (len(bank[0].script) in (4,20) or args.edit)
                    stats,interval,movie=roll(sim,bank,policy,ctl,film=film)
                    rows.extend(stats)
                    timing.append(interval)
                    if movie:
                        replays[f"{bank[0].group}-{len(bank[0].script)}"]=movie
                after=digest(ctl.paths)
                if before!=after:
                    raise RuntimeError("Evaluation changed frozen neural weights.")
                all_rows={"seed":seed,"terrain":terrain,"variant":asdict(variant),"parameters":base+ctl.parameter_count,
                    "hash_before":before,"hash_after":after,"physics_sha256":ctl.physics_hash,"rows":rows,"timing":timing}
                dst.write_text(json.dumps(all_rows,separators=(",",":"))+"\n")
                if replays:
                    with gzip.open(args.out/f"{stem}.replay.json.gz","wt") as stream:
                        json.dump(replays,stream,separators=(",",":"))
                print(stem,sum(row["success"] for row in rows),"/",len(rows),
                      Counter(row["skills"] for row in rows if row["success"]),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",type=Path,required=True)
    cli.add_argument("--reference",type=Path,default=REFERENCE)
    cli.add_argument("--reference-width",type=int,default=136)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--terrains",nargs="+",default=("flat","uneven"))
    cli.add_argument("--seeds",type=int,nargs="+",default=(17,29,43))
    cli.add_argument("--variants",type=parse_variant,nargs="+",default=[Variant(m) for m in "ABCDEFG"])
    cli.add_argument("--count",type=int,default=25)
    cli.add_argument("--lengths",type=int,nargs="+",default=(1,4,10,20))
    cli.add_argument("--edit",action="store_true")
    cli.add_argument("--film",action="store_true")
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--physics-file",type=Path,help="Use an independently edited executable blueprint")
    args=cli.parse_args()
    if args.physics_file and len(args.variants)!=1:
        cli.error("--physics-file requires a single benchmark variant and a distinct output directory.")
    run(args)


if __name__=="__main__":
    main()
