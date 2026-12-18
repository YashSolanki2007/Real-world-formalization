"""Sensitivity of the calibration gate to two more forms of library corruption."""
import json
import numpy as np
from .design import SEEDS,cases,feature,probes
from .evaluate import ROOT,Library
from .runtime import ok

def main():
    events=json.loads((ROOT/"choice-3B-summary.json").read_text())["libraries"]
    rows=[]
    for seed in SEEDS:
        lib=Library()
        for event in events[str(seed)]["J"]:
            lib.atoms[event["unit"],event["term"]]=event["coefficient"]
        for c in cases(seed,"damage"):
            s,y=probes(c)
            prog=lib.retrieve(c,"J",{})
            if not prog: continue
            t,k=prog[0]
            first=k*feature(t,s)
            prediction=sum(g*feature(a,s) for a,g in prog)
            changes={"positive only":np.maximum(first,0)}
            if t[0] in "VXDC" and t[1:].replace(".","").isdigit():
                changes["exponent"]=k*feature(t[0]+("2" if float(t[1:])<=1 else "1"),s)
            for name,mutant in changes.items():
                err=prediction-first+mutant-y
                rows.append(dict(key=c.key,term=t,mutation=name,detected=not ok(err),
                                 changed=bool(np.any(abs(mutant-first)>1.e-6))))
    for name in ("exponent","positive only"):
        group=[r for r in rows if r["mutation"]==name]
        print(name,len(group),sum(x["changed"] for x in group),sum(x["detected"] for x in group))
    (ROOT/"guards.json").write_text(json.dumps(rows,indent=1))
if __name__=="__main__": main()
