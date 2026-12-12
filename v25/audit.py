"""Independent counterfactual prediction, calibration and edit-quality audit."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from v25.blueprints import EDITS,SCALE
from v25.deploy import Controller,Variant,digest
from v25.learning import scoring


def metrics(mean,sigma,reference,actual,actions,desired):
    error=np.abs(mean-actual)
    restore=np.asarray(SCALE).reshape(1,1,5,1)
    scores=scoring(mean[...,1],desired,actions,lib=np)
    actual_scores=scoring(actual[...,1],desired,actions,lib=np)
    pick=scores.argmin(1)
    chosen=actual_scores[np.arange(len(pick)),pick]
    return {"n":len(mean),"mae":(error*restore).mean(axis=(0,1)).tolist(),
            "normalized_mae":error.mean(axis=(0,1,2)).tolist(),
            "coverage_90":(error<=1.645*sigma).mean(axis=(0,1)).tolist() if sigma is not None else None,
            "normalized_sigma":float(np.mean(sigma)) if sigma is not None else None,
            "correction":np.abs(mean-reference).mean(axis=(0,1,2)).tolist(),
            "candidate_regret":float(np.mean(chosen-actual_scores.min(1))),
            "selected_gain_vs_nominal":float(np.mean(actual_scores[:,0]-chosen)),
            "selected_non_nominal":float(np.mean(pick!=0))}


def run(args):
    data=np.load(args.data)
    prop,raw,actions,goal,desired=tuple(data[k] for k in ("proprio","raw","actions","goal","desired"))
    actual=np.swapaxes(data["target"],-1,-2)
    groups={str(name):data["terrain"]==i for i,name in enumerate(data["terrain_names"])}
    groups["all"]=np.ones(len(prop),dtype=bool)
    variants=[Variant("P"),Variant("E"),Variant("F"),Variant("G"),
              *(Variant("G",profile) for profile in EDITS),Variant("F","structural"),
              Variant("E",regime="flat"),Variant("G",regime="flat"),
              *(Variant("G",update=step) for step in (100,500))]
    if args.physics_file:
        variants.extend([Variant("P","calibrated"),Variant("G","calibrated")])
    persistence=np.broadcast_to((raw[:,None,:5]/SCALE)[...,None],actual.shape)
    result=[]
    for seed in args.seeds:
        result.append({"seed":seed,"method":"Persistence","profile":"none","regime":"mixed","update":0,
                       "groups":{name:metrics(persistence[sel],None,persistence[sel],actual[sel],actions[sel],desired[sel])
                                 for name,sel in groups.items()}})
        original_prediction=None
        for variant in variants:
            ctl=Controller(args.models,variant,seed,physics_file=args.physics_file if variant.profile=="calibrated" else None)
            before=digest(ctl.paths)
            rec=np.asarray(ctl.math(raw,actions))
            ref=np.broadcast_to(rec[...,:5,0,None],actual.shape)
            if variant.method=="P":
                mean,sigma=ref,None
            else:
                if variant.method=="E":
                    rec=np.zeros_like(rec)
                    rec[...,:5,3]=1.
                    ref=np.zeros_like(ref)
                means,sigmas,_=ctl.nets[variant.method](prop,raw,actions,goal,rec)
                mean,sigma=np.asarray(means),np.asarray(sigmas)
            if variant.method=="G" and variant.profile=="base" and variant.regime=="mixed" and not variant.update:
                original_prediction=mean
            row={"seed":seed, "method":variant.method,"profile":variant.profile,"regime":variant.regime,"update":variant.update,
                 "hashes":before,"groups":{name:metrics(mean[s],sigma[s] if sigma is not None else None,ref[s],actual[s],actions[s],desired[s])
                                          for name,s in groups.items()}}
            if original_prediction is not None and variant.method=="G" and variant.profile!="base":
                row["change_from_unedited"]=float(np.abs(mean-original_prediction).mean())
            if before!=digest(ctl.paths):
                raise RuntimeError("Prediction audit modified weights.")
            print(seed,variant.name,row["groups"]["all"]["normalized_mae"],flush=True)
            result.append(row)
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",type=Path,required=True)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--seeds",type=int,nargs="+",default=(17,29,43))
    cli.add_argument("--physics-file",type=Path)
    run(cli.parse_args())
