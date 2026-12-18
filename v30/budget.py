"""Exploratory teacher-call ceilings on the same cohort reshuffled. Same cached proposals and probe budget."""
import json,gzip
from collections import Counter
import numpy as np
from .world import SEEDS,NAMES,ROOT,Trial
from .experiment import run,satisfactory,propose,freeze

def replay(seed,cap,small=True):
    # All episodes preserved, rerandomize traversal order within each stationary regime
    # independently per device. Chronology of the unannounced shift is preserved.
    rng=np.random.default_rng(302811+seed)
    book={}
    count=Counter()
    rows=[]
    ordered=[]
    for base in (0,3):
        per_device=[rng.permutation(3)+base for n in NAMES]
        for j in range(3):
            ordered.extend(Trial(seed,(NAMES[i],),int(per_device[i][j])) for i in rng.permutation(len(NAMES)))
    for c in ordered:
        n=c.names[0]
        old=book.get(n,())
        before=trial=run(c,old)
        calls=0; local=0; saved=None
        for r in (1,2):
            if satisfactory(trial): break
            for src in (("refit","basic","small","search","large") if small else ("refit","basic","search","large")):
                if src=="large":
                    if count[n]>=cap: break
                    count[n]+=1; calls+=1
                if src=="small": local+=1
                p,_=propose(c,r,src,tuple(t for t,k in old) if src=="refit" else ())
                if p:
                    trial=run(c,p)
                    if satisfactory(trial):
                        book[n]=p
                        saved=src
                    break
        rows.append(dict(key=c.key,first=before["success"],final=trial["success"],
                         teacher=calls,local=local,saved=saved))
    return rows,list(freeze(seed,"K",book,"mixture"))

def main():
    results=[]
    for small in (False,True):
        for cap in (0,1,2,4,12):
            pairs=[replay(s,cap,small) for s in SEEDS]
            rows=sum((p[0] for p in pairs),[])
            mix=sum((p[1] for p in pairs),[])
            summary=dict(small=small,cap=cap,teacher=sum(x["teacher"] for x in rows),
                        local=sum(x["local"] for x in rows),first=sum(x["first"] for x in rows),
                        final=sum(x["final"] for x in rows),mixture=sum(x["success"] for x in mix))
            print(summary)
            results.append(dict(summary=summary,episodes=rows))
    (ROOT/"budget.json").write_text(json.dumps(results,separators=(",",":")))
if __name__=="__main__": main()
