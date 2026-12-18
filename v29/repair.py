"""Post-hoc follow-up with new test states, after observing the initial composition failures."""
from dataclasses import replace
import json
from .design import cases,SEEDS,ATOMS
from .evaluate import ROOT,answers
from .subsets import best,lib
from .control import roll
from .runtime import check

def confirmation(seed):
    for c in cases(seed+250,"offline"):
        yield replace(c,key=f"confirmation-{seed}-{c.i}",phase="confirmation",i=c.i+10000,seed=seed)

def main():
    models={"no change":None,"3B pick":answers("choice-3B"),"7B pick":answers("choice-7B"),
            "27B pick":answers("large-choice-base"),"27B write":answers("large-base"),
            "basis search":None,"all terms":None}
    results={}
    for m,model in models.items():
        rows=[]; histories=[]
        for seed in SEEDS:
            atoms=list(lib("choice",seed)) if m!="all terms" else list(ATOMS)
            updates=[]
            for c in cases(seed,"audit"):
                if m in ("all terms","no change") or best(c,tuple(atoms)): continue
                proposed=ATOMS if m=="basis search" else model[c.key]
                new=tuple(dict.fromkeys([*atoms,*proposed]))
                p=best(c,new)
                extra=[t for t,g in p if t not in atoms]
                passed=bool(p and extra and roll(c,p)["success"] and not roll(c,p)["clips"])
                updates.append(dict(key=c.key,extra=extra,accepted=passed,proposal=proposed if model is not None else None))
                if passed: atoms.extend(extra)
            histories.append(dict(seed=seed,updates=updates,final=atoms))
            for c in confirmation(seed):
                p=best(c,tuple(atoms))
                rows.append(dict(key=c.key,effect="+".join(c.names),fit=p,**roll(c,p)))
        results[m]=dict(history=histories,rows=rows)
        print(m,sum(x["success"] for x in rows),sum(len(h["updates"]) for h in histories),
              [[u["extra"] for u in h["updates"] if u["accepted"]] for h in histories],flush=True)
    (ROOT/"repair.json").write_text(json.dumps(results,indent=1))
if __name__=="__main__": main()
