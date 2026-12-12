"""Lock a measured coefficient and deterministic calibration before testing."""

import argparse
import json
from pathlib import Path

import numpy as np

from v25.blueprints import DEFAULT, QUANTITIES,SCALE,evaluate, source
from v25.physics import Program


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    f=np.load(args.data)
    raw,actions,outcome=f["raw"],f["actions"],f["target"][:,:,1,:]
    sensor=(f["terrain_names"][f["terrain"].astype(int)]=="low_train") & (raw[:,4]<.14) & (raw[:,11]>=.5)
    demand_to_load=float(np.quantile(raw[sensor,13]/raw[sensor,12],.9))
    def error(text):
        pred=evaluate(Program(text),raw,actions)[...,:5,0]
        return np.abs(pred-outcome).mean((0,1))
    original=source(DEFAULT)
    text=original
    options=[
        (0,".720000 * ax",[f"{k:.3f} * ax" for k in (0.,.15,.35,.55,.72,.90,1.1)]),
        (1,".720000 * aw",[f"{k:.3f} * aw" for k in (0.,.15,.35,.55,.72,.90,1.1)]),
        (2,".22 * support_margin",[f"{k:.3f} * support_margin" for k in (0.,.025,.06,.11,.16,.22)]),
        (3,".48 * az",[f"{k:.3f} * az" for k in (0.,.15,.33,.48,.62,.80)]),
        (4,".60 * skid",[f"{k:.3f} * skid" for k in (.24,.42,.60,.74,.90,1.02)]),
    ]
    coefficients={}
    for i,old,grid in options:
        candidate=min(grid,key=lambda term:error(text.replace(old,term))[i])
        text=text.replace(old,candidate)
        coefficients[QUANTITIES[i]]=candidate
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"calibrated.phys").write_text(text)
    receipt={"contexts":len(raw),"pool":"seed 707 validation only","selected_coefficients":coefficients,
             "original_normalized_mae":error(original).tolist(),"calibrated_normalized_mae":error(text).tolist(),
             "traction_numeric_edit":{"selected_observations":int(sensor.sum()),"quantile":.90,
                                      "demand_divided_by_load":demand_to_load,
                                      "nearest_0.05":round(demand_to_load/.05)*.05,"deployed_numeric_edit":.55}}
    (args.out/"calibration.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main()
