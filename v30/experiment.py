"""Online blueprint updates. Cached policy outputs are looked up only on the relevant branch."""
from functools import lru_cache
from itertools import combinations
import gzip, hashlib, json, sys
from pathlib import Path
from .world import ROOT,SEEDS,KNOWN,NAMES,schedule,rollout,evidence
from .program import BASIC,ERRORS,controller,parse,fit,residual,rmse
from .search import discover

FIXED=tuple(s for i in range(1,5) for s in combinations(BASIC,i))
METHODS={
    "A":(), "B":("refit","basic"), "C":("refit","fixed"),
    "D":("refit","basic","large"), "E":("large",),
    "F":("refit","basic","small","large"),
    "G":("refit","basic","search"), "H":("refit","basic","small"),
    "J":("refit","basic","search","large"), "K":("refit","basic","small","search","large"),
    "N":("basic","small","large"), "O":()
}
# N deliberately discards all edits between episodes. O is a simulator-only oracle.
@lru_cache(None)
def read(name):
    r=json.loads((ROOT/(name+".json")).read_text())
    src=ROOT/"inputs"/(name+".json")
    assert r["input_sha256"]==hashlib.sha256(src.read_bytes()).hexdigest()
    assert len(r["answers"])==len(json.loads(src.read_text()))
    return r["answers"]

@lru_cache(30000)
def run(c,program,oracle=False):
    try:
        return rollout(c,controller(program),oracle)
    except ERRORS:
        return dict(success=False,mae=None,endpoint=None,residual=None,clips=0,invalid=True)

def satisfactory(r):
    return r["success"] and not r["clips"] and r["residual"]<=.45

def declared(raw):
    terms=[]
    for line in raw.lower().splitlines()[:3]:
        cols=tuple(line.replace(" ","").split("+"))
        if set(cols).issubset(BASIC) and len(set(cols))==len(cols):
            terms.append(cols)
    return tuple(terms)

@lru_cache(12000)
def propose(c,r,source,prior=()):
    fitset,validation,confirm=evidence(c,r)
    usage={}
    if source=="refit": pool=(prior,) if prior else ()
    elif source=="basic": pool=FIXED
    elif source=="search":
        pool,count=discover(fitset)
        usage={"evaluated":count}
    else:
        reply=read(source+str(r))[c.key]
        raw=reply["raw"]
        pool=declared(raw) if source=="fixed" else tuple((t,) for t in parse(raw))
        usage={k:reply[k] for k in ("input_tokens","generated_tokens")}
    # Choose on training and validation only. The confirmation set can veto the choice.
    offers=[]
    for terms in pool:
        try:
            program=fit(terms,fitset)
            train=rmse(residual(program,fitset))
            valid=rmse(residual(program,validation))
            penalty=.001*len(terms)
            offers.append((max(train,valid)+penalty,program,train,valid))
        except ERRORS: continue
    info=dict(source=source,parsed=len(pool),**usage)
    if not offers: return (),info
    _,program,train,valid=min(offers)
    try: test=rmse(residual(program,confirm))
    except ERRORS: return (),info
    info.update(train=train,validation=valid,confirmation=test,candidate=program)
    return (program if max(train,valid,test)<=.18 else ()),info

def apply(c,method,book):
    key=c.names[0]
    prior=book.get(key,())
    initial=run(c,prior,method=="O")
    previous=initial
    history=[]; committed=False; last=prior
    for r in (1,2):
        if not METHODS[method] or (satisfactory(previous) and not (r==1 and method=="E")): break
        attempts=[]
        candidates=()
        for source in METHODS[method]:
            terms=tuple(t for t,k in prior) if source=="refit" else ()
            candidates,info=propose(c,r,source,terms)
            attempts.append(info)
            if candidates: break
        if candidates:
            previous=run(c,candidates)
            last=candidates
        history.append(dict(round=r,attempts=attempts,retried=bool(candidates),outcome=previous))
        if candidates and satisfactory(previous):
            if method!="N":
                book[key]=candidates
                committed=True
            break
    return dict(key=c.key,seed=c.seed,effect=key,known=key in KNOWN,block=c.index,method=method,
                first=initial,first_program=prior,history=history,final=previous,final_program=last,
                committed=committed,size=len(book))

def freeze(seed,method,book,phase):
    for c in schedule(seed,phase):
        # Known component identities supply bindings, but no gains or new observations.
        program=tuple(q for name in c.names for q in book.get(name,()))
        yield dict(key=c.key,seed=seed,effect="+".join(c.names),phase=phase,method=method,
                   coverage=sum(bool(book.get(n)) for n in c.names),program=program,
                   **run(c,program,method=="O"))

def evaluate(method):
    stream=[]; offline=[]; archive={}
    for seed in SEEDS:
        book={}
        for c in schedule(seed,"stream"):
            stream.append(apply(c,method,book))
        archive[seed]=book.copy()
        for phase in ("retained","mixture","old","drift"):
            offline.extend(freeze(seed,method,book,phase))
        assert archive[seed]==book
    return stream,offline,archive

def save(method):
    stream,offline,archive=evaluate(method)
    with gzip.open(ROOT/f"replay-{method}.json.gz","wt") as f:
        json.dump(dict(stream=stream,offline=offline,archive=archive),f,allow_nan=False,separators=(",",":"))
    print(method,sum(x["first"]["success"] for x in stream),sum(x["final"]["success"] for x in stream),
          [sum(a["success"] for a in offline if a["phase"]==p) for p in ("retained","mixture","old","drift")],flush=True)

def cold():
    ans=read("cold")
    output=[]
    for seed in SEEDS:
        for c in schedule(seed,"stream"):
            if c.index: continue
            raw=ans[str(NAMES.index(c.names[0]))]["raw"]
            p=tuple((expr,1.) for expr in parse(raw)[:1])
            output.append(dict(key=c.key,raw=raw,program=p,**run(c,p)))
    (ROOT/"cold-score.json").write_text(json.dumps(output,indent=1))
    print("cold",sum(x["success"] for x in output),len(output),flush=True)
if __name__=="__main__":
    for method in sys.argv[1:] or [*METHODS,"cold"]:
        if method=="cold": cold()
        else: save(method)
