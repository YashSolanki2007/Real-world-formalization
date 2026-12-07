"""Single-seed extended-budget and stronger compact spatial baseline diagnostic."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..train import write_json
from .data import DATA_SEED,VALID_SEED,dataset
from .runner import compressed,evaluate,initial,load_checkpoint,load_json,manifest,tables,to_gpu,train
from .evaluate import latency,metrics
from .report import export


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--steps",type=int,default=8000)
    parser.add_argument("--workers",type=int,default=6)
    a=parser.parse_args()
    root=a.folder.resolve()
    folder=root/"extended_budget"
    folder.mkdir(exist_ok=True)
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Run on one H200")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    previous=load_json(root/"dataset_manifest.json")
    size=previous["datasets"]["full"]["episodes"]
    base,hashes,_=dataset(size,DATA_SEED,a.workers)
    if hashes!=set(load_json(root/"train_layouts.json.gz")):
        raise ValueError("Rebuilt dataset differs from the primary nested family")
    val,_,_=dataset(400,VALID_SEED,a.workers)
    keys=("grid","state","history","condition","program","expert","episode")
    base,val=to_gpu(base,keys),to_gpu(val,keys)
    suite=load_json(root/"evaluation_cases.json.gz")["suites"]
    enc=tables()
    selected=load_json(root/"selection.json")["conditioning"]
    records=[]
    exported=[]
    for tier,model,steps in ((500,"O",2000),(500,"G",2000),(5000,"A",a.steps),(5000,"S",2000),(5000,"S",a.steps),
                             (100,"D",a.steps),(500,"H",a.steps)):
        cfg=dict(phase="extended",model=model,size=tier,method=selected if model=="D" else "structured",
                 seed=1741,steps=steps,demos=size,batch=256)
        # Include the budget in the directory so resume keys are always unique.
        dest=folder/str(steps)
        dest.mkdir(exist_ok=True)
        local=[]
        learned=train(dest,cfg,base,None,val,enc,SimpleNamespace(),suite["validation"],local)
        manifest(dest,local + [r for r in records if r["configuration"]["steps"]==steps])
        records.append(learned)
        modelnet=load_checkpoint(dest,learned["final"],cfg)
        test=[]
        for name,p in (("iid",(0.,False,False)),("composition",(0.,False,False)),
                       ("composition",(.3,True,False))):
            rows,cost=evaluate(modelnet,suite[name],enc,p)
            summar=metrics(name,p,rows,cost)
            test.append(summar)
            exported.append({"run":learned["name"],**cfg,"suite":name,"noise":p[0],"held_out_physics":p[1],
                              "parameters":learned["parameters"],"training_seconds":learned["training_seconds"],
                              "training_flops":learned["training_flop_estimate"],
                              **{("mean_episode_steps" if k=="steps" else k):v for k,v in summar["metrics"].items()}})
        compressed(dest/f"eval-{learned['name']}.json.gz",{"configuration":cfg,"rows":test,
                     "latency":latency(modelnet,suite["iid"],enc,"standard")})
        del modelnet
    export(root/"extended_budget_controls.csv",exported)
    write_json(root/"extended_complete.json",{"job":os.getenv("SLURM_JOB_ID"),"seed":1741,
                "notes":"Single-seed diagnostic. S marks all public objects/bins compatible with remaining count goals without interpreting active operation or selecting an object.",
                "checkpoints":[{"name":r["name"],"steps":r["configuration"]["steps"],"config":r["configuration"],
                                  "checkpoint":r["final"]} for r in records]})


if __name__=="__main__":
    main()
