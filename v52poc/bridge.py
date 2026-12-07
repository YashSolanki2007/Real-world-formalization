"""Score the archived V5 numeric checkpoints on identical original test tickets."""
import argparse
import json
from pathlib import Path

import torch

from v5.evaluate import run
from v5.train import make,frozen_hash
from .cases import suites
from .data import V5,RESULT

def main():
    p=argparse.ArgumentParser(); p.add_argument("--cases",type=int,default=24)
    p.add_argument("--out",type=Path,default=RESULT)
    args=p.parse_args()
    torch.set_num_threads(3)
    result=[]
    for arch in ("B","F"):
        for seed in (1741,2647,3571):
            item=json.loads((V5/"runs"/f"{arch}-s{seed}.json").read_text())
            encoded=item["config"]
            candidates=[z for z in item["checkpoints"] if z["epoch"]==item["best_epoch"]]
            canonical=next((c for c in candidates if "best-" in c["file"]),candidates[0])
            check=torch.load(V5/canonical["file"],map_location="cpu",weights_only=True)
            model=make(arch,encoded["width"],encoded["layers"])
            model.load_state_dict(check["state_dict"],strict=True)
            before=frozen_hash(model)
            for name,score in suites(args.cases).items():
                if name.startswith(("novel","axis_swap")): continue
                for enforce in (False,True):
                    rows,_,_=run(score,arch,model,enforce=enforce)
                    result.extend({**r,"suite":name,"model":f"V5-{arch}-s{seed}","seed":seed,
                                   "enforced":enforce,"parameters":item["parameters"]} for r in rows)
            assert frozen_hash(model)==before
    (args.out/"v5_checkpoint_bridge.json").write_text(json.dumps({"rows":result},indent=2)+"\n")
    print(f"Archived V5 cross-check {len(result)} measured episodes.",flush=True)
if __name__=="__main__": main()
