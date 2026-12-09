"""Replay V9 controllers on the original benchmark and a new frozen seed."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v52.physics import Simulator
from v6.cases import SEEDS as SCENE_SEEDS,evaluation,scene_hash
from v6.data import training_groups
from v6.rollout import play
from v8.evaluate import SEEDS,annotate_views,stage_metrics
from v8.model import RESULT as V8,load as load_v8
from .control import Controller,RESULT
from .learn import load_residual


BLIND_SEED=8472139


def protocols():
    SCENE_SEEDS["v9_blind"]=BLIND_SEED
    fixtures={split:evaluation(split,24) for split in ("test","v9_blind")}
    def hashes(groups): return {scene_hash(c,i) for c in groups for i in range(len(c.ids))}
    assert not hashes(fixtures["test"]) & hashes(fixtures["v9_blind"])
    assert not hashes(fixtures["v9_blind"]) & hashes(training_groups("train",505)+training_groups("validation",48))
    for split,cases in fixtures.items():
        assert sum(len(c.ids) for c in cases)==744
        yield split,cases


def controllers(out,partial):
    yield "geometry",0,Controller()
    yield "feedback_teacher",0,Controller(teacher=True)
    for seed in SEEDS:
        model,*_=load_v8(V8/"checkpoints"/f"M-s{seed}-w132.pt")
        yield "frozen_push",seed,Controller(executor=model)
        if partial: continue
        for design in ("control","recovery"):
            model=load_residual(out/"checkpoints"/f"{design}-{seed}.pt")
            yield design,seed,Controller(residual=model)


def evaluate(out,partial=False):
    torch.set_num_threads(2)
    sim=Simulator();art=Artifacts(out)
    for split,cases in protocols():
        for design,seed,policy in controllers(out,partial):
            dest=f"evaluation/{split}-{design}-{seed}.json"
            if (out/dest).exists(): continue
            start=time.perf_counter()
            all_rows=[];clips={}
            for c in cases:
                important=c.suite=="structural_edit" or (c.suite=="structural" and c.name in ("midpoint","weighted"))
                capture=split=="test" and seed in (0,1741) and important
                rows,views,data=play(sim,c,design,policy,capture=(0,) if capture else ())
                trace,metrics=stage_metrics(policy,data)
                assert all(r["planned_steps"]==0 for r in rows)
                assert all(r["enforced_fixed_error"] is None or r["enforced_fixed_error"]<1e-7 for r in rows)
                if capture: clips[f"{c.suite}/{c.name}"]=annotate_views(views,trace)[0]
                all_rows.extend({**r,**metric,"split":split,"design":design,"seed":seed} for r,metric in zip(rows,metrics))
            art.json(dest,{"rows":all_rows,"clips":clips,"seconds":time.perf_counter()-start})
            outcome={s:round(np.mean([r["success"] for r in all_rows if r["suite"]==s]),3) for s in ("familiar","structural","structural_edit")}
            print(split,design,seed,outcome,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,default=RESULT);parser.add_argument("--partial",action="store_true")
    args=parser.parse_args();evaluate(args.out,args.partial)
