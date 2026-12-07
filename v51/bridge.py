"""Evaluate V5 and V5.1 frozen weights on the compatible V5 held-out subset."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v5.dsl import pack,tokens
from v5.models import FormalPolicy
from v5.semantics import TASKS as OLD,encoded,make
from v51.data import pack_rows
from v51.language import sample_record
from v51.models import build
from v51.train import BatchSource,evaluate

MAPPING={0:3,1:6,2:2,3:4,4:4,8:10,9:11,10:7,12:5}

def bridge_cases():
    out=[]
    original=[]
    scores=[]
    tasks=[]
    for j in range(6):
        seed=881651+31013*j
        count=1430//6+(j<1430%6)
        rng=np.random.default_rng(seed)
        for i in range(count):
            task=(i+seed)%len(OLD)
            p,v=make(rng,task,heldout=True)
            if task not in MAPPING: continue
            text=p.source
            if task==9:
                left,right=text.splitlines()
                text="QUERY abs(("+left[6:]+") - ("+right[7:]+")) < 0.000001"
            q=sample_record(text)
            targets=q[3][list(q[1].roots)]
            if len(targets)!=len(v) or not np.allclose(targets,v,atol=1e-5):
                raise ValueError(f"Cross-study query semantics diverge: {text}")
            out.append((*q,MAPPING[task]))
            original.append(tokens(p))
            tasks.append(task)
            scores.append(v)
    ids,numbers=pack(original)
    ys,ms=(),()
    if scores:
        ys,ms=map(np.stack,zip(*(encoded(y,t) for y,t in zip(scores,tasks))))
    return pack_rows(out), (ids,numbers,np.asarray(tasks,np.int16),ys,ms)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--prior",type=Path,default=Path("results/semantic_blueprint_v5"))
    p.add_argument("--labels",default="")
    args=p.parse_args()
    torch.set_num_threads(3)
    d,v5=bridge_cases()
    ds=BatchSource(d,"cpu")
    models=[]
    from v5.train import sem_group
    for arch in ("D","E"):
        for seed in (1741,2647,3571):
            checkpoint=args.prior/"checkpoints"/arch/f"s{seed}"/"semantic-final.pt"
            item=torch.load(checkpoint,map_location="cpu",weights_only=True)
            m=FormalPolicy(item["config"]["width"],item["config"]["layers"])
            m.load_state_dict(item["state_dict"],strict=True)
            models.append({"study":"V5","id":f"{arch}-{seed}","seed":seed,"architecture":arch,"numerics":"original",
                           "scores":sem_group(m,v5,"cpu")})
    paths=[("V5.1",args.out,file) for file in sorted((args.out/"runs").glob("*.json"))]
    varied=args.out/"syntax-diversity"
    paths.extend(("V5.1 varied syntax",varied,file) for file in sorted((varied/"runs").glob("*.json")))
    for study,root,file in paths:
        r=json.loads(file.read_text())
        c=r["config"]
        if args.labels and c["model"] not in args.labels: continue
        m=build(c["architecture"],c["width"],c["layers"],c["numerics"])
        item=torch.load(root/r["checkpoint"]["file"],map_location="cpu",weights_only=True)
        m.load_state_dict(item["state"],strict=True)
        summary,_,_,rows=evaluate(m,ds,c["architecture"],with_rows=True)
        models.append({"study":study,"id":c["id"],"architecture":c["model"],"size":c["size"],"numerics":c["numerics"],
                       "seed":c["seed"],"scores":[{"task":"all",**summary}],
                       "rows":rows})
    out={"benchmark":"Compatible exact-query subset of original V5 structural test seed 881651",
         "rows":len(ds),"v5_task_ids":list(MAPPING),"models":models}
    (args.out/"v5_common_bridge.json").write_text(json.dumps(out,indent=2)+"\n")
    print(f"Cross-study bridge verified {len(ds)} examples across {len(models)} checkpoints.")

if __name__=="__main__": main()
