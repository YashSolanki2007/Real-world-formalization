"""Evaluate all systems against matched counterfactual proposals. No model access at scoring time."""
import argparse, hashlib, json, gzip
from functools import lru_cache
from collections import Counter
from statistics import mean
from pathlib import Path
from .design import cases, SEEDS, unit, feature
from .runtime import step,Library,search,check,parse,roll,ok,data,INDEX
import numpy as np

ROOT=Path("results/v29_h200")

@lru_cache(None)
def answers(key):
    obj=json.loads((ROOT/(key+".json")).read_text())
    choice="choice-" in key
    kind="memory" if key=="memory" else "teacher" if "teacher" in key else "base"
    src=ROOT/"inputs"/(("choice-" if choice else "")+kind+".json")
    assert hashlib.sha256(src.read_bytes()).hexdigest()==obj["input_sha256"]
    if "hash_before" in obj: assert obj["hash_before"]==obj["hash_after"]
    rows=json.loads(src.read_text())
    assert len(rows)==len(obj["answers"])
    result={}
    for row in rows:
        raw=obj["answers"][row["key"]]["raw"]
        if choice: raw=row["options"].get(raw.strip(),"")
        result[row["key"]]=parse(raw)
    return result

def policy(mode,size="3B"):
    prefix="choice-" if mode.startswith("choice") else ""
    ref=("large-"+prefix+"base") if "large" in mode else prefix+"7B"
    teacher=("large-teacher" if mode=="large" else prefix+"teacher") if size=="3B" and mode!="choice-large" else ref
    return dict(local=answers(prefix+size),reference=answers(ref),teacher=answers(teacher),memory=answers("memory"))

def aggregate(rows):
    return dict(n=len(rows),success=sum(x["success"] for x in rows),local=sum(x["local"] for x in rows),
                teacher=sum(x["teacher"] for x in rows),clips=sum(x["clips"]>0 for x in rows),
                library_hits=sum(x["source"]=="library" for x in rows),
                sources=dict(Counter(x["source"] for x in rows)),
                by_seed=[sum(x["success"] for x in rows if x["seed"]==s) for s in SEEDS])

def strict(c,lib):
    # Use only visible apparatus cues, binding the latest accepted programs. No fresh probes.
    coeff={}
    for name in c.names:
        if (name,) not in lib.programs: return roll(c)
        for t,g in lib.programs[(name,)]: coeff[t]=g
    return roll(c,tuple(coeff.items()))

def failures(seed,library,models):
    """Inject one fault per applicable case. No ground truth in the monitor."""
    stats=[]
    for c in cases(seed,"damage"):
        p=library.retrieve(c,"J",models["memory"])
        if not p: continue
        shift=c.i//10
        t,g=p[0]
        wrong=[((t,-g),)+p[1:],((t,g*.45),)+p[1:],p[1:]][shift]
        x,y=data(c)
        diff=y-sum(k*x[:,INDEX[term]] for term,k in wrong)
        detected=not ok(diff)
        # Roll back to the last validated stored expression and re-fit coefficients.
        clean=library.retrieve(c,"J",models["memory"]) if detected else wrong
        stats.append(dict(key=c.key,fault=["sign","coefficient","omission"][shift],detected=detected,
                          corrupted=roll(c,wrong)["success"],restored=roll(c,clean)["success"]))
    return stats

def execute(mode,size,methods):
    models=policy(mode,size)
    records=[]; libraries={}; faults=[]
    for seed in SEEDS:
        libs={m:Library() for m in methods}
        no_probe=Library()
        for phase in ("stream","offline","retention","novel"):
            for c in cases(seed,phase):
                for m in methods:
                    row=step(c,m,libs[m],models)
                    records.append(row)
                    if m=="J" and phase=="stream" and row["program"] and row["success"] and not row["clips"]:
                        no_probe.programs[c.names]=row["program"]
                if phase!="stream":
                    # Retrieve only, with calibration but without further LM proposals.
                    row=step(c,"R",libs["J"],models)
                    records.append(row)
                    records.append(dict(row,method="Z",program=None,source="strict",**strict(c,no_probe)))
        faults.extend(failures(seed,libs["J"],models))
        libraries[seed]={m:lib.events for m,lib in libs.items() if lib.events}
    name=mode+"-"+size
    with gzip.open(ROOT/(name+"-traces.jsonl.gz"),"wt") as f:
        for row in records: f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    summary={}
    for m in methods+"RZ":
        subset=[x for x in records if x["method"]==m]
        by={}
        for phase in ["stream","offline","retention","novel"]:
            sub=[x for x in subset if x["phase"]==phase]
            if sub: by[phase]=aggregate(sub)
            if phase=="stream" and sub:
                for i in range(5): by[f"block{i+1}"]=aggregate([x for x in sub if x["i"]//100==i])
        summary[m]=by
        print(name,m,[(x["success"],x["teacher"]) for p,x in by.items() if not p.startswith("block")])
    out=dict(mode=mode,local=size,summary=summary,libraries=libraries,faults=faults,
             parsed={k:[sum(map(bool,v.values())),len(v)] for k,v in models.items()})
    (ROOT/(name+"-summary.json")).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["open","choice","large","choice-large"])
    p.add_argument("--size",default="3B")
    args=p.parse_args()
    execute(args.mode,args.size,"ABCDEFGHIJKLM" if args.size=="3B" else "BEJK")
