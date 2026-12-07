"""Measure compiled and cached policy timing independently of the simulator."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .dsl import pack,parse,tokens
from .physics import HISTORY,bank,numeric
from .report import load,write_csv
from .train import frozen_hash,make

def timing(fn,n):
    for _ in range(15):
        fn()
    start=time.perf_counter()
    for _ in range(n):
        fn()
    return 1e6*(time.perf_counter()-start)/n

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    out=p.parse_args().output
    models,_=load(out)
    torch.set_num_threads(1)
    examples,_=bank("test",1,("T3",))
    t=examples[0]
    rows=[]
    for record in models:
        cfg=record["config"]
        arch=cfg["architecture"]
        model=make(arch,cfg["width"],cfg["layers"])
        last=next(e for e in record["checkpoints"] if e["epoch"]==cfg["epochs"])
        content=torch.load(out/last["file"],map_location="cpu",weights_only=True)
        model.load_state_dict(content["state_dict"],strict=True)
        model.eval()
        needs_formal=arch in "CDE"
        hist=torch.as_tensor(np.tile(np.r_[t.initial,0.,0.],HISTORY)[None],dtype=torch.float32)
        compile=(lambda:pack([tokens(parse(t.source))])) if needs_formal else (lambda:numeric([t],arch=="F"))
        with torch.inference_mode():
            build=timing(compile,100)
            data=compile()
            if needs_formal:
                args=[torch.from_numpy(a) for a in data]
                cache=timing(lambda:model.formal(*args),50)
                encoded=model.formal(*args)
                latency=timing(lambda:model.by_encoding(hist,encoded).clamp(-1,1),350)
            else:
                cache=0.
                arg=torch.from_numpy(data)
                latency=timing(lambda:model(hist,arg).clamp(-1,1),350)
        if frozen_hash(model)!=record["weights_sha256_before_and_after"]:
            raise ValueError("Measured weights differ from frozen checkpoint")
        rows.append({"architecture":arch,"seed":cfg["seed"],"parameters":record["parameters"],
                     "cpu_threads":1,"context":"heldout T3 program, fixed observed history",
                     "compile_or_numeric_feature_us":build,"encode_program_us":cache,
                     "batch1_cached_action_us":latency})
    write_csv(out/"inference_efficiency.csv",rows)
    print(f"Inference timing complete for {len(rows)} fits.")

if __name__=="__main__":
    main()
