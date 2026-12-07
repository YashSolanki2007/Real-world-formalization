"""Validation-selected open-loop CPG reference with a separate simulator budget."""
import json
import multiprocessing as mp
from pathlib import Path
import time

import cma
import numpy as np

from .sim import NOMINAL,Simulation
from .teacher import TARGETS,read_programs

FIT_TIERS=(100,100,160)
POPULATION=18
SIM=None


def init_worker():
    global SIM
    SIM=Simulation()


def oscillator(candidate):
    x=np.asarray(candidate)
    return float(1.6+1.25*x[0]),x[1:7]*.65,(x[7:13]+1)*.47,x[13:19]*np.pi


def command(phase,offset,amp,delta):
    return np.clip(offset+amp*np.sin(phase+delta),-1,1)


def episode(x,target,seed,physics,steps):
    freq,bias,amp,delta=oscillator(x)
    phase=0.
    obs=SIM.reset(seed,physics)
    vel=[]
    unstable=0
    for _ in range(steps):
        vel.append(SIM.move(command(phase,bias,amp,delta)))
        obs=SIM.observe()
        unstable+=abs(obs.pitch)>.9 or obs.z<-.50
        phase=(phase+2*np.pi*freq*SIM.dt)%(2*np.pi)
    speed=float(np.mean(vel[25:]))
    loss=abs(speed-target)+.10*np.mean(np.abs(np.asarray(vel)-target))+unstable/steps
    return {"seed":seed,"steps":steps,"speed":speed,"loss":float(loss),"unstable_fraction":unstable/steps}


def candidate_task(task):
    x,target,protocol,steps=task
    rows=[episode(x,target,s,p,steps) for s,p in protocol]
    return float(np.mean([r["loss"] for r in rows])),rows


class OpenLoop:
    parameters=0

    def __init__(self,config):
        self.data=np.asarray([r["vector"] for r in config["profiles"]])
        self.speeds=np.asarray([r["speed"] for r in config["profiles"]])

    def preset(self,target):
        i=int(np.clip(np.searchsorted(self.speeds,target),1,len(self.speeds)-1))
        w=float(np.clip((target-self.speeds[i-1])/(self.speeds[i]-self.speeds[i-1]),0,1))
        f0,b0,a0,d0=oscillator(self.data[i-1])
        f1,b1,a1,d1=oscillator(self.data[i])
        phase_offset=d0+w*np.angle(np.exp(1j*(d1-d0)))
        return (1-w)*f0+w*f1,(1-w)*b0+w*b1,(1-w)*a0+w*a1,phase_offset

    def action(self,target,phase,dt):
        freq,bias,amp,offset=self.preset(target)
        return command(phase,bias,amp,offset),(phase+2*np.pi*freq*dt)%(2*np.pi)


def develop(out,sim,workers):
    path=out/"cpg_reference.json"
    if path.is_file():
        return json.loads(path.read_text())
    t=time.perf_counter()
    programs=read_programs(out,sim)
    ledger=out/"cpg_search.jsonl"
    profile=[]
    step_count=episode_count=0
    probe=[(5927,NOMINAL),(9501,(1.10,.94,.91,1.09))]
    check=[(12471,NOMINAL),(12479,NOMINAL),(12487,(.91,1.10,1.07,.88))]
    with mp.get_context("fork").Pool(workers,initializer=init_worker) as pool, ledger.open("w") as stream:
        for i,((p,_),target,n) in enumerate(zip(programs,TARGETS,FIT_TIERS)):
            guess=np.r_[(p.frequency-1.6)/1.25,np.zeros(6),np.full(6,.3),np.asarray(p.offset)/np.pi]
            engine=cma.CMAEvolutionStrategy(guess,.53,{"bounds":[-1,1],"seed":91207+i,
                    "popsize":POPULATION,"verb_disp":0,"verb_log":0,"verbose":-9})
            ranking=[]
            for generation in range(n):
                population=engine.ask()
                batch=pool.map(candidate_task,[(v,target,probe if generation>=n//2 else probe[:1],115)
                                                for v in population])
                engine.tell(population,[score for score,_ in batch])
                ranking.extend((score,v) for v,(score,_) in zip(population,batch))
                for v,(score,rows) in zip(population,batch):
                    step_count+=sum(r["steps"] for r in rows)
                    episode_count+=len(rows)
                    stream.write(json.dumps({"stage":"fit","target":target,"generation":generation,
                                             "vector":v.tolist(),"loss":score,"episodes":rows})+"\n")
            finalists=[v for _,v in sorted(ranking,key=lambda item:item[0])[:12]]
            validated=pool.map(candidate_task,[(v,target,check,200) for v in finalists])
            for v,(score,rows) in zip(finalists,validated):
                step_count+=sum(r["steps"] for r in rows)
                episode_count+=len(rows)
                stream.write(json.dumps({"stage":"validation","target":target,"vector":v.tolist(),
                                         "loss":score,"episodes":rows})+"\n")
            j=int(np.argmin([v[0] for v in validated]))
            profile.append({"speed":target,"vector":finalists[j].tolist(),"validation":validated[j][1]})
            print(f"CPG fitted target={target} validation speed="+
                str([round(v["speed"],2) for v in validated[j][1]]),flush=True)
    data={"profiles":profile,"episodes":episode_count,"interaction_steps":step_count,
          "wall_seconds":time.perf_counter()-t,"population":POPULATION,"iterations":FIT_TIERS,
          "worker_count":workers,"matched_test_seeds_used_in_fit":False}
    tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)
    return data
