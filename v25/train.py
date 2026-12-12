"""Train the matched V25 predictors and proposal policies on one H200."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from v25.blueprints import TRAIN, build, evaluate
from v25.learning import Dynamics, Proposal, TEACHER_TEMP, absent, context_tuple, parameters, scoring


MODES=("B","C","D","E","F","G")


def read(path,regime,limit=None,seed=17):
    file=np.load(path)
    ids=np.arange(len(file["terrain"]))
    if regime=="flat":
        ids=ids[file["terrain"][ids]==0]
    if limit is not None:
        rng=np.random.default_rng(seed+626)
        ids=np.sort(rng.permutation(ids)[:limit])
    result={k:jnp.asarray(file[k][ids]) for k in ("proprio","raw","actions","goal","desired","target")}
    result["target"]=jnp.swapaxes(result["target"],-1,-2)
    return result


def optimize(args,out,data,mode,record_bank,teacher,tracker):
    start=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    key=jax.random.PRNGKey(args.seed)
    dynamics=mode in "EFG"
    module=(Dynamics if dynamics else Proposal)(args.width)
    x=context_tuple(data)
    fixed=record_bank[0]
    example=tuple(field[:2] for field in x)
    key,k=jax.random.split(key)
    weights=module.init(k,*example,fixed[:2])
    schedule=optax.cosine_decay_schedule(.0014,args.updates,alpha=.16)
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(schedule))
    optim=optimizer.init(weights)
    cursor=0
    trace=[]
    resume=out/"resume.msgpack"
    meta=out/"resume.json"
    if args.resume and resume.exists() and meta.exists():
        state=serialization.from_bytes((weights,optim,key),resume.read_bytes())
        weights,optim,key=state
        values=json.loads(meta.read_text())
        cursor,trace=values["step"],values["trace"]

    def make_records(ix,rng):
        if mode in "DG":
            profile=jax.random.randint(rng,(len(ix),),0,len(record_bank))
            return record_bank[profile,ix]
        return absent(fixed[ix]) if mode=="E" else jnp.zeros_like(fixed[ix]) if mode=="B" else fixed[ix]

    def loss(p,ix,key):
        rec=make_records(ix,key)
        features=tuple(val[ix] for val in x)
        actual=data["target"][ix]
        desire=data["desired"][ix]
        actions=data["actions"][ix]
        target_score=scoring(actual[...,1],desire,actions)
        target_choice=jax.nn.softmax(-target_score/TEACHER_TEMP,axis=1)
        if dynamics:
            means,sigma,_=module.apply(p,*features,rec)
            squared=(means-actual)**2
            prediction=jnp.mean(squared)
            gaussian=jnp.mean(.5*squared/sigma**2+jnp.log(sigma))
            prediction_scores=scoring(means[...,1],desire,actions)
            relative_score=prediction_scores-prediction_scores[:,:1]
            targets_relative=target_score-target_score[:,:1]
            ranking=jnp.mean(optax.huber_loss(relative_score,targets_relative,delta=.4))
            return prediction+.08*gaussian+.25*ranking,(prediction,gaussian)
        if mode=="D":
            mean,uncertainty,_=Dynamics(args.width).apply(teacher,*features,rec)
            rec=rec.at[...,:5,0].set(mean[...,1])
            rec=rec.at[...,:5,2].set(uncertainty[...,1])
        logits=module.apply(p,*features,rec)
        ce=jnp.mean(optax.softmax_cross_entropy(logits,target_choice))
        return ce,(ce,jnp.mean(jnp.argmax(logits,axis=1)==jnp.argmin(target_score,axis=1)))

    @jax.jit
    def update(weights,optim,key):
        key,draw,profile=jax.random.split(key,3)
        ids=jax.random.randint(draw,(args.batch,),0,len(data["raw"]))
        (value,aux),grads=jax.value_and_grad(loss,has_aux=True)(weights,ids,profile)
        deltas,optim=optimizer.update(grads,optim,weights)
        return optax.apply_updates(weights,deltas),optim,key,value,aux

    save_steps={args.updates//10,args.updates//2,args.updates}
    for step in range(cursor+1,args.updates+1):
        weights,optim,key,value,aux=update(weights,optim,key)
        if step in save_steps or step%200==0:
            row={"updates":step,"loss":float(value),"primary":float(aux[0]),"auxiliary":float(aux[1])}
            trace.append(row)
            print(mode,args.seed,args.regime,row,flush=True)
            if tracker:
                tracker.log({f"{mode}/{name}":v for name,v in row.items()})
            resume.write_bytes(serialization.to_bytes(jax.device_get((weights,optim,key))))
            meta.write_text(json.dumps({"step":step,"trace":trace}))
        if step in save_steps:
            (out/f"update-{step}.msgpack").write_bytes(serialization.to_bytes(jax.device_get(weights)))
    (out/"weights.msgpack").write_bytes(serialization.to_bytes(jax.device_get(weights)))
    (out/"run.json").write_text(json.dumps({"mode":mode,"width":args.width,"seed":args.seed,"regime":args.regime,
        "updates":args.updates,"data":len(data["raw"]),"branch_interactions":len(data["raw"])*7*3,
        "parameters":parameters(weights),"seconds":perf_counter()-start,"devices":[str(d) for d in jax.devices()],
        "training_profiles":list(TRAIN) if mode in "DG" else ["unknown" if mode=="E" else "base"],
        "trace":trace},indent=2)+"\n")
    return weights


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=17)
    cli.add_argument("--regime",choices=("flat","mixed"),default="mixed")
    cli.add_argument("--width",type=int,default=36)
    cli.add_argument("--updates",type=int,default=1200)
    cli.add_argument("--batch",type=int,default=192)
    cli.add_argument("--limit",type=int,help="Number of independent physical contexts used for fitting")
    cli.add_argument("--modes",nargs="+",choices=MODES,default=("E","F","G","B","C","D"))
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--require-gpu",action="store_true")
    cli.add_argument("--wandb",action="store_true")
    args=cli.parse_args()
    if args.require_gpu and jax.default_backend()!="gpu":
        raise RuntimeError(f"Expected GPU, found {jax.devices()}.")
    data=read(args.data,args.regime,args.limit,args.seed)
    programs=build()
    profile_bank=jnp.stack([jax.jit(partial(evaluate,programs[name],lib=jnp))(data["raw"],data["actions"])
                           for name in TRAIN])
    tracker=None
    args.out.mkdir(parents=True,exist_ok=True)
    if args.wandb:
        import wandb
        tracker=wandb.init(project="v25-editable-physics", mode="offline", dir=str(args.out),
                           config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    try:
        teacher=None
        for mode in args.modes:
            result=optimize(args,args.out/mode,data,mode,profile_bank,teacher,tracker)
            if mode=="G":
                teacher=result
    finally:
        if tracker:
            tracker.finish()


if __name__=="__main__":
    main()
