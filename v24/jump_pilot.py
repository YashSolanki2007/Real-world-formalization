"""Screen an actuator-only crouch/extend primitive before training a jump policy."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from v24.native import DT, Simulator


def trial(sim, seed, crouch_ticks, extension_ticks, dose, lean):
    data = sim.new(seed, yaw=0.)
    zero = np.zeros(12)
    for _ in range(45):
        sim.step(data, zero)
    stand_height = float(data.qpos[2])
    start = data.qpos[:2].copy()
    crouch = np.tile([0., .52*dose, -dose], 4)
    extend = np.tile([0., -.72*dose+lean, dose], 4)
    highest = stand_height
    streak = airborne = settled = 0
    fell = False
    for tick in range(crouch_ticks+extension_ticks+90):
        action = crouch if tick<crouch_ticks else extend if tick<crouch_ticks+extension_ticks else zero
        sim.step(data,action)
        seen = sim.sense(data,action)
        highest = max(highest,seen.height)
        away = seen.height > stand_height+.025 and not seen.feet.any()
        streak = streak+1 if away else 0
        airborne = max(airborne,streak)
        settled = settled+1 if seen.stable and seen.feet.sum() >= 3 else 0
        fell |= seen.fallen
    return {"seed":seed,"crouch_ticks":crouch_ticks,"extension_ticks":extension_ticks,"dose":dose,"lean":lean,
            "takeoff":airborne>=3,"airborne_seconds":airborne*DT,"apex_above_stand":highest-stand_height,
            "landing_distance":float(np.linalg.norm(data.qpos[:2]-start)),"stable_landing":settled>=20 and not fell,
            "success":airborne>=3 and settled>=20 and not fell,"fall":fell}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    sim=Simulator()
    config = list(product((7,13,19),(3,6,9),(.72,1.0),(-.2,0.,.2)))
    rows=[trial(sim,270_001,*item) for item in config]
    best=max(rows,key=lambda r:(r["success"],r["apex_above_stand"]))
    args_selected=(best["crouch_ticks"],best["extension_ticks"],best["dose"],best["lean"])
    holdout=[trial(sim,271_000+i,*args_selected) for i in range(16)]
    result={"sweep":rows,"chosen":best,"holdout":holdout,
            "description":"Open-loop actuator-only feasibility sweep. No test-time state writes or learned jump policy."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print("sweep",sum(r["success"] for r in rows),len(rows),"heldout",sum(r["success"] for r in holdout),len(holdout))


if __name__=="__main__":
    main()
