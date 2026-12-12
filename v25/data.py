"""Collect counterfactual action labels from actual MuJoCo training rollouts."""

import argparse
from pathlib import Path
import time

import jax
import numpy as np

from v24.actors import actor
from v24.geometry import command, goal_features, relative, wrap
from v25.blueprints import SCALE
from v25.world import Arena, TRAIN_TERRAINS, candidates

REFERENCE=Path("results/v24_h200/direct-dagger-17/actor.pkl")
PROBE_TERRAINS=("uneven","steep","low","combined")


def objective(y,desired,actions):
    """Common scoring function, used for teaching and all action-search ablations."""
    vx,yaw,tilt,gap,slip=(y[...,i] for i in range(5))
    return (1.10*(vx-desired[...,None,0])**2 + .60*(yaw-desired[...,None,2]/1.2)**2
            + .68*tilt**2+.23*slip**2+.20*np.maximum(0.,.28-gap)**2
            + 2.4*((actions-actions[...,:1,:])**2).mean(axis=-1))


def sample_goals(rng,pose):
    n=len(pose)
    skill=rng.choice(3,n,p=[.69,.18,.13])
    angle=pose[:,2]+rng.uniform(-1.,1.,n)
    distance=rng.uniform(.40,2.10,n)*(skill==0)
    goal=pose.copy()
    goal[:,:2]+=distance[:,None]*np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    goal[:,2]=wrap(goal[:,2]+rng.uniform(-2.9,2.9,n))
    speed=rng.choice([0.,.4,.7,.95,-.35],n,p=[.50,.13,.16,.17,.04])
    return goal,skill,speed


def targets(raw):
    return raw[:5]/SCALE


def labels(arena,data,actions,previous,history):
    packed=arena.save(data)
    output=[]
    for act in actions:
        arena.restore(arena.scratch,packed)
        arena.step(arena.scratch,act)
        _,raw,h=arena.observe(arena.scratch,previous,history)
        first=targets(raw)
        arena.step(arena.scratch,act)
        h=(arena.scratch.site_xpos[arena.toes].copy(),h[1])
        arena.step(arena.scratch,act)
        _,raw,_=arena.observe(arena.scratch,previous,h)
        output.append((first,targets(raw)))
    return np.asarray(output)


def tensors(values):
    return {name:np.asarray(items,dtype=np.float32) for name,items in values.items()}


def generate(out,reference,seed,count,distributions,width=136):
    rng=np.random.default_rng(seed)
    model=jax.jit(jax.vmap(actor(reference,width,52,12)))
    output={k:[] for k in ("proprio","raw","actions","goal","desired","target","terrain")}
    t0=time.perf_counter()
    for index,name in enumerate(distributions):
        world=Arena(name)
        n=16
        data=[world.new(int(s)) for s in rng.integers(2_500_000,3_500_000,n)]
        history=[None]*n
        previous=last=np.zeros((n,12),np.float32)
        captured=0
        tick=0
        while captured<count:
            obs=[world.observe(d,p,h) for d,p,h in zip(data,previous,history)]
            samples,raw,history=map(list,zip(*obs))
            pose=np.stack([sample.pose for sample in samples])
            if tick%82==0:
                goal,skill,speed=sample_goals(rng,pose)
            prop=np.stack([row.proprio for row in samples])
            err=relative(pose,goal).astype(np.float32)
            features=goal_features(prop,err,skill,speed).astype(np.float32)
            desired=command(err,skill,speed)
            base=np.asarray(model(features))
            pool=candidates(base,skill)
            varied=rng.choice(pool.shape[1],n,p=[.68,.05,.05,.05,.05,.06,.06])
            for i,(datum,sample) in enumerate(zip(data,samples)):
                if sample.fallen:
                    data[i]=world.new(int(rng.integers(2_500_000,3_500_000)))
                    history[i]=None
                    goal[i]=pose[i]
                    continue
                if tick%4==0 and captured<count:
                    trace=labels(world,datum,pool[i],previous[i],history[i])
                    for k,v in zip(output,(prop[i],raw[i],pool[i],features[i,45:],desired[i],trace,index)):
                        output[k].append(v)
                    captured+=1
                world.step(datum,pool[i,varied[i]])
            previous,last=last,pool[np.arange(n),varied]
            tick+=1
        print(name,captured,flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**tensors(output),terrain_names=np.asarray(distributions),
                       seconds=np.asarray(time.perf_counter()-t0), branched_steps=np.asarray(len(output["raw"])*7*3))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--reference-width",type=int,default=136)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--count",type=int,default=1200,help="Contexts per terrain")
    p.add_argument("--groups",nargs="+",default=TRAIN_TERRAINS)
    args=p.parse_args()
    generate(args.out,args.reference,args.seed,args.count,args.groups,args.reference_width)


if __name__=="__main__":
    main()
