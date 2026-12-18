"""Each decision sees measurements and an anonymous archive. Labels are used for scoring only."""
from collections import defaultdict
import gzip,hashlib,json,sys

from .world import ROOT,SEEDS,schedule,prefix
from .program import BASIC,GRID,Evidence,recursive,parse
from .control import aggregate,test

MODES=("motor","rls","numeric","small","large","always","hybrid","reset","static","unbounded")
def answers(size,tag=''):
    r=json.loads((ROOT/f"qwen{size}{tag}.json").read_text())
    assert r["sha256"]==hashlib.sha256((ROOT/f"messages{tag}.json").read_bytes()).hexdigest()
    return r["answers"]

def choose(mode,evidence,book,ask,locked):
    events=[]
    def attempt(source,terms=(),fixed=()):
        result=evidence.best(terms,fixed)
        events.append(dict(source=source,result=result))
        return result["program"] if result and result["passed"] else ()
    if mode=="motor":return (),events
    if mode=="rls":
        return recursive(evidence.data),events
    stored=tuple(dict.fromkeys(t for p in book for t,k in p))
    if locked:
        return attempt("reuse",stored,book),events
    available=stored+BASIC
    if mode=="always":
        proposed=parse(ask("27"))
        return attempt("27",available+proposed,book),events
    if book:
        p=attempt("reuse",stored,book)
        if p:return p,events
    p=attempt("basic",BASIC)
    if p:return p,events
    if mode in ("numeric","hybrid","reset","static","unbounded"):
        grid=GRID if mode!="static" else tuple(t for t in GRID if ";" not in t)
        p=attempt("search",stored+grid)
        if p:return p,events
    if mode in ("small","hybrid","reset"):
        proposed=parse(ask("4"))
        available+=proposed
        p=attempt("4",available)
        if p:return p,events
    if mode in ("large","hybrid","reset","unbounded"):
        proposed=parse(ask("27"))
        p=attempt("27",available+proposed)
        if p:return p,events
    return (),events

def evaluate(seed,modes,replies):
    books={m:[] for m in modes}
    out=defaultdict(list)
    for c in schedule(seed):
        packet=prefix(c)
        evidence=Evidence(packet[0])
        locked=c.phase=="locked"
        attrs=dict(key=c.key,seed=seed,phase=c.phase,idx=c.index,
                   mechanism="+".join(n for n,k in c.plant),pair=len(c.plant)>1)
        for m in modes:
            book=books[m]
            calls=[]
            def ask(model):
                assert not locked
                calls.append(model)
                return replies[model][c.key]["raw"]
            prev=len(book)
            extra={}
            if locked or c.phase=="pairs":
                prior=aggregate(book)
                extra["blind"]=test(c,packet,prior,True)
            if locked and m not in ("motor","rls"):
                z=evidence.best(fixed=book)
                retrieve=z["program"] if z and z["passed"] else ()
                extra["retrieve"]=test(c,packet,retrieve)
                extra["retrieve_program"]=retrieve
            p,events=choose(m,evidence,book,ask,locked)
            result=test(c,packet,p)
            save=bool(p and not locked and m not in ("motor","rls","reset") and result["ok"]
                      and not result["clips"] and result["force"]<=.45 and p not in book)
            if save:book.append(p)
            out[m].append(dict(**attrs,**extra,calls=calls,events=events,before=prev,
                               saved=save,program=p,result=result))
        if (c.index+1)%20==0:print(seed,c.index+1,flush=True)
    return {m:dict(rows=out[m],archive=books[m]) for m in modes}

def main(modes,tag=""):
    replies={} if set(modes)<=set(("motor","rls","numeric","static")) else {k:answers(k,tag) for k in ("4","27")}
    records=[evaluate(s,modes,replies) for s in SEEDS]
    for m in modes:
        d={s:r[m] for s,r in zip(SEEDS,records)}
        with gzip.open(ROOT/f"{m}{tag}.json.gz","wt") as f:json.dump(d,f,separators=(",",":"),allow_nan=False)
        rows=[r for x in d.values() for r in x['rows']]
        print(m,sum(r["result"]["ok"] for r in rows if r["phase"]!="locked"),
              sum("27" in r["calls"] for r in rows),sum(r["saved"] for r in rows))
if __name__=="__main__":
    args=sys.argv[1:]
    tag="-explicit" if "--explicit" in args else ""
    main(tuple(m for m in args if m!="--explicit") or MODES,tag)
