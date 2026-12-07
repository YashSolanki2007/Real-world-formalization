"""Seed-1741 inference interventions on a fixed 30-episode V6 subset."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from v52.physics import Simulator
from v5.artifacts import Artifacts
from v5.archive import checksum
from v6.cases import evaluation
from v6.interface import Temporal, compile
from v6.report import mean, paired, read, write_csv
from v6.rollout import observation_history, play
from .model import Frozen, RESULT, load


GROUPS = {("familiar","place_a"), ("structural","midpoint"), ("structural","weighted"),
          ("structural_edit","midpoint"), ("axis_swap","feasible")}
MODES = ("normal","environment_mask","environment_corrupt","wrong_geometry")


def matched_action_error(policy,fixture,data,mode):
    errors=[]
    for tick in range(0,data["raw"].shape[1],13):
        phase,source,regions=fixture.phase(tick)
        start=fixture.phases[phase][0]
        monitor=Temporal.empty(len(fixture.ids)) if tick==start else Temporal(*(data["latch"][:,tick-1,i].astype(bool) for i in range(3)))
        witness=data["contact"][:,tick-1,3].astype(bool) if tick>start else None
        obs,prior=observation_history(data["observation"],data["action"],tick)
        policy.start_phase(start)
        expected,_=policy(obs,prior,fixture.geometry,regions,compile(source),tick,monitor,witness,"normal")
        changed,_=policy(obs,prior,fixture.geometry,regions,compile(source),tick,monitor,witness,mode)
        assert np.allclose(expected,data["raw"][:,tick],atol=2e-6)
        errors.append(float(np.abs(expected-changed).mean()))
    return float(np.mean(errors))


def run(out,resume=False):
    started=time.perf_counter()
    weights={design:out/"checkpoints"/f"{design}-s1741-w132.pt" for design in "IJ"}
    keys={design:checksum(path) for design,path in weights.items()}
    receipt=out/"causal_accounting.json"
    if resume and receipt.is_file() and read(receipt).get("checkpoint_sha256")==keys and all(
            (out/name).is_file() for name in ("causal_episodes.csv","causal_effects.csv")):
        print("Causal interventions verified frozen checkpoints, resumed",flush=True)
        return
    sim=Simulator()
    episodes=[]
    effects=[]
    fixtures=[c.choose(np.arange(6)) for c in evaluation("test",24) if (c.suite,c.name) in GROUPS]
    for design in "IJ":
        model,*_=load(weights[design])
        policy=Frozen(model)
        by=defaultdict(list)
        normal={}
        changes=defaultdict(dict)
        for mode in (*MODES,"procedure_mask") if design=="J" else MODES:
            for c in fixtures:
                rows,_,data=play(sim,c,f"V7-{design}",policy,mode)
                family=f"{c.suite}/{c.name}"
                if mode=="normal": normal[family]=data
                else: changes[mode][family]=matched_action_error(policy,c,normal[family],mode)
                by[mode].extend({"controller":design,"mode":mode,"seed":1741,**r} for r in rows)
            episodes.extend(by[mode])
        for mode,rows in by.items():
            if mode=="normal": continue
            for family in ("all",*sorted({f"{r['suite']}/{r['family']}" for r in rows})):
                exp=[r for r in rows if family in ("all",f"{r['suite']}/{r['family']}")]
                correctly=[r for r in by["normal"] if family in ("all",f"{r['suite']}/{r['family']}")]
                effects.append({"controller":design,"intervention":mode,"subset":family,"episodes":len(exp),
                                "correct_success":mean(correctly,"success"),"intervention_success":mean(exp,"success"),
                                "same_state_action_mae":float(np.mean(list(changes[mode].values()))) if family=="all" else changes[mode][family],
                                **paired(correctly,exp)})
    write_csv(out/"causal_episodes.csv",episodes)
    write_csv(out/"causal_effects.csv",effects)
    elapsed=time.perf_counter()-started
    Artifacts(out).json("causal_accounting.json",{"cpu_wall_seconds":elapsed,"episodes":len(episodes),"checkpoint_sha256":keys})
    print(f"Causal interventions: {len(episodes)} closed-loop episodes in {elapsed:.1f}s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,default=RESULT)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.out,a.resume)
