"""Bounded search for a deterministic analytic PD/CPG teacher."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import cma
import numpy as np

from .gait import Interpreter,Program,parse
from .sim import NOMINAL,UNFAMILIAR,Simulation

INIT=None
TARGETS=(1.15,2.15,3.15)
# Multipliers for nominal gear conversion. Corrective controller still uses the same fixed nominal gear.
PITCH_WEIGHTS=np.array([.16,.04,.025,.18,.05,.018])
THRUST=np.array([-.23,.12,.045,-.24,.09,.04])


def nominal(obs,condition,gear,kp,kd):
    q_ref=condition[5:11]
    v_ref=condition[11:17]
    return np.clip((kp*(q_ref-np.asarray(obs.joints))+kd*(v_ref-np.asarray(obs.joint_velocity)))/gear,-1,1)


def control(obs,condition,gear,kp,kd,feedback):
    base=nominal(obs,condition,gear,kp,kd)
    speed=condition[0]
    tracking=np.clip(speed-obs.forward,-3.0,3.0)
    stabilizer=-PITCH_WEIGHTS*np.clip(obs.pitch+.13*obs.spin,-1.4,1.4)
    residual=feedback*(tracking*THRUST+stabilizer)
    # Damped ankle and hip response is activated by the explicit recovery branch.
    if condition[3]:
        residual=residual-.012*np.clip(np.array(obs.joint_velocity),-10,10)
    return np.clip(base+residual,-1,1),base


def decode(x,target,limits):
    # Physically bounded positions and one phase per joint. Angles use the measured XML ranges.
    middle=limits.mean(axis=1)
    radius=(limits[:,1]-limits[:,0])*.5
    bias=middle+radius*.59*x[:6]
    remaining=radius-np.abs(bias-middle)
    amp=remaining*(.49+.46*x[6:12])
    offsets=np.pi*x[12:18]
    freq=1.52+1.17*x[18]
    kp=115+105*x[19]
    kd=8+7.4*x[20]
    gain=.72+.65*x[21]
    p=Program(float(target),float(freq),tuple(map(float,bias)),tuple(map(float,amp)),tuple(map(float,offsets)),1.05,-.48,.68,.72,1000)
    return p,float(kp),float(kd),float(gain)


def process():
    global INIT
    INIT=Simulation()


def simulate(sim,p,params,seed,physics,steps,kind="teacher",phase=0):
    o=sim.reset(seed,physics)
    body=Interpreter(sim.dt,phase)
    velocity=[]
    energy=[]
    unstable=0
    errors=[]
    st=time.perf_counter()
    for _ in range(steps):
        c,_,_=body.condition(p,o)
        if kind=="cpg":
            action=np.clip((c[5:11]-np.asarray(p.bias))/np.maximum(np.asarray(p.amplitude),.1)*.65,-1,1)
        elif kind=="pd":
            action=nominal(o,c,sim.gear,*params[:2])
        else:
            action,_=control(o,c,sim.gear,*params)
        velocity.append(sim.move(action))
        o=sim.observe()
        unstable+=abs(o.pitch)>1.1 or o.z<-.57
        energy.append(float(np.mean(np.square(action))))
        errors.append(float(np.mean(np.square(c[5:11]-np.array(o.joints)))))
    skip=min(35,steps//4)
    v=np.asarray(velocity[skip:])
    um=float(np.mean(v))
    tracking=abs(um-p.speed)+.13*float(np.mean(np.abs(v-p.speed)))
    return {"forward":um,"tracking":tracking,"unstable":unstable/steps,"energy":float(np.mean(energy)),
            "joint_error":float(np.sqrt(np.mean(errors))),"steps":steps,"seconds":time.perf_counter()-st}


def objective(task):
    x,target,protocol,steps=task
    sim=INIT
    p,kp,kd,feedback=decode(x,target,sim.limits)
    r=[simulate(sim,p,(kp,kd,feedback),seed,phys,steps,phase=phi)
       for seed,phys,phi in protocol]
    loss=np.mean([row["tracking"]+1.1*row["unstable"]+.13*row["energy"] for row in r])
    return float(loss),r


def search(pool,target,initial,iters,seed,ledger,start_index):
    options={"bounds":[-1,1],"seed":seed,"popsize":18,"verb_disp":0,"verb_log":0,"verbose":-9,
             "CMA_stds":[.65]*6+[1.0]*6+[1.0]*6+[1.0,.8,.8,.7]}
    high=cma.CMAEvolutionStrategy(initial,.27 if start_index else .52,options)
    best=[]
    steps=132
    for i in range(iters):
        vectors=high.ask()
        protocol=[(5702,NOMINAL,0),(7710,(1.12,.85,.92,1.09),.36)] if i>=iters//2 else [(5702,NOMINAL,0)]
        output=pool.map(objective,[(x,target,protocol,steps) for x in vectors])
        errors=[item[0] for item in output]
        high.tell(vectors,errors)
        for vector,(loss,details) in zip(vectors,output):
            ledger.write(json.dumps({"stage":"search","target":target,"restart":start_index,"generation":i,
                "candidate":np.asarray(vector).tolist(),"loss":loss,"details":details})+"\n")
            best.append((loss,np.array(vector)))
        if (i+1)%20==0:
            ledger.flush()
            print(f"TEACHER target={target} restart={start_index} generation={i+1}/{iters} "
                  f"best_generation_loss={min(errors):.3f}",flush=True)
    candidates=[v for _,v in sorted(best,key=lambda x:x[0])[:12]]
    if initial is not None:
        candidates.append(np.array(initial))
    checks=[(2191,NOMINAL,0),(1839,NOMINAL,.11),(2811,(1.14,.85,.89,1.07),.18),(7520,(.89,1.20,1.08,.85),.48)]
    ranked=pool.map(objective,[(x,target,checks,200) for x in candidates])
    for vector,(loss,rows) in zip(candidates,ranked):
        ledger.write(json.dumps({"stage":"selection_validation","target":target,"restart":start_index,
                                "candidate":vector.tolist(),"loss":loss,"details":rows})+"\n")
    return min(zip(candidates,ranked),key=lambda x:x[1][0])


def read_programs(folder,sim):
    data=json.loads((folder/"teacher.json").read_text())
    return [(parse(row["program"],sim.limits),tuple(row["gains"])) for row in data["gaits"]]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--generations",type=int,default=120)
    args=parser.parse_args()
    out=args.folder
    out.mkdir(parents=True,exist_ok=True)
    sim=Simulation()
    meta=sim.metadata()
    (out/"environment.json").write_text(json.dumps(meta,indent=2)+"\n")
    begin=time.perf_counter()
    hand=np.r_[np.zeros(6),np.zeros(6),[.0,.45,.6,.95,-.45,-.62],.12,.25,-.35,.10]
    selected={}
    with (out/"teacher_search.jsonl").open("a") as ledger:
        manual=[]
        for speed in TARGETS:
            p,*gains=decode(hand,speed,sim.limits)
            manual.append({"target":speed,"trial":simulate(sim,p,gains,2191,NOMINAL,200)})
        ledger.write(json.dumps({"stage":"manual","job":__import__("os").getenv("SLURM_JOB_ID"),"records":manual})+"\n")
        with mp.get_context("fork").Pool(args.workers,initializer=process) as pool:
            best,rank=search(pool,TARGETS[1],hand,args.generations,37311,ledger,0)
            selected[TARGETS[1]]=(best,rank)
            for j,speed in enumerate((TARGETS[0],TARGETS[2]),1):
                initial_control=best
                winner=search(pool,speed,initial_control,max(48,args.generations//2),37311+j,ledger,j)
                if speed==TARGETS[2]:
                    for k in range(2):
                        angular=np.random.default_rng(3438+k).uniform(-.87,.87,6)
                        start=hand.copy()
                        start[12:18]=angular
                        alt=search(pool,speed,start,args.generations,39532+k,ledger,3+k)
                        winner=min(winner,alt,key=lambda row:row[1][0])
                selected[speed]=winner
    for target in TARGETS:
        x,(loss,valid)=selected[target]
        p,*gains=decode(x,target,sim.limits)
        parse(p.document(),sim.limits)
        speeds=[r["forward"] for r in valid]
        print(f"GAIT target={target:.2f} validated={np.mean(speeds):.3f} ({speeds})",flush=True)
    steps=0
    evaluations=0
    for line in (out/"teacher_search.jsonl").read_text().splitlines():
        row=json.loads(line)
        episodes=row.get("details",[r["trial"] for r in row.get("records",[])])
        steps+=sum(r["steps"] for r in episodes)
        evaluations+=len(episodes)
    gaits=[]
    for target in TARGETS:
        vector,(score,valid)=selected[target]
        p,*gains=decode(vector,target,sim.limits)
        controls={}
        for kind in ("teacher","cpg","pd"):
            controls[kind]=[simulate(sim,p,gains,seed,phys,200,kind) for seed,phys in
                            ((11361,NOMINAL),(11553,NOMINAL),(22181,UNFAMILIAR))]
        steps+=sum(r["steps"] for rows in controls.values() for r in rows)
        evaluations+=sum(map(len,controls.values()))
        gaits.append({"program":p.document(),"gains":gains,"selection_loss":score,"selection":valid,
                      "diagnostics":controls})
    checks=[float(np.mean([t["forward"] for t in row["diagnostics"]["teacher"][:2]])) for row in gaits]
    status=min(checks)>=.45 and max(checks)>=1.3
    info={"gaits":gaits,"teacher_validated":status,"nominal_test_speeds":checks,
          "total_simulator_interactions":steps,"total_candidate_episodes":evaluations,
          "development_wall_seconds":time.perf_counter()-begin,"workers":args.workers}
    (out/"teacher.json").write_text(json.dumps(info,indent=2)+"\n")
    (out/"formal_program_examples.json").write_text(json.dumps([x["program"] for x in gaits],indent=2)+"\n")
    if not status:
        raise RuntimeError("Teacher validation failed; supervised study is held")
    print(f"TEACHER_VALIDATED {checks} states={steps}",flush=True)


if __name__=="__main__":
    main()
