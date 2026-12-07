"""Apply the fixed efficiency gate and, if qualified, build a nested 25% pool."""
import argparse
import json
from pathlib import Path

import numpy as np

from v5.artifacts import Artifacts
from .data import RESULT


def main():
    p=argparse.ArgumentParser();p.add_argument("out",type=Path,nargs="?",default=RESULT)
    root=p.parse_args().out
    rules=json.loads((root/"configs"/"protocol.json").read_text())
    paths=list((root/"evaluation").glob("full-D-*.json"))
    assert len(paths)==3
    scores={}
    for suite in ("familiar","structural"):
        values=[]
        for f in paths:
            rows=json.loads(f.read_text())["rows"]
            values.append(np.mean([r["success"] for r in rows if r["suite"]==suite and r["mode"]=="normal"]))
        scores[suite]=float(np.mean(values))
    result={"gate":rules["efficiency_trigger"],"observed":scores,
            "run":scores["familiar"]>=.85 and scores["structural"]>=.70}
    if result["run"]:
        result["reason"]="Fixed competence gate met. Run a matched small capacity and nested quarter-data comparison."
        dest=root/"efficiency"/"nested_pool"
        dest.mkdir(parents=True,exist_ok=True)
        art=Artifacts(dest)
        full=root/"main_data"/"datasets"
        with np.load(full/"train.npz") as z:
            groups=z["group"]
            rng=np.random.default_rng(146609)
            index=np.concatenate([rng.permutation(np.flatnonzero(groups==g))[:max(1,int((groups==g).sum()*.25))]
                                  for g in sorted(set(groups))])
            index.sort()
            pool={k:z[k][index] if k!="programs" else z[k] for k in z}
            art.arrays("train.npz",**pool)
        art.data("validation.npz",(full/"validation.npz").read_bytes())
        art.json("subset.json",{"indices":index.tolist(),"fraction":"stratified nested quarter","input_dataset":str(full)})
    else:
        result["reason"]=(f"Preregistered efficiency gate requires 85% familiar and 70% held-out expression success. "
                          f"The main D fit averaged {scores['familiar']:.1%} and {scores['structural']:.1%}.")
    Artifacts(root).json("efficiency-selection.json",result)
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
