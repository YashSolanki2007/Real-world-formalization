"""Matched results, resource accounting and compact audit trail."""
import csv,gzip,json,sys
from collections import Counter
from .world import ROOT,PHASES,SEEDS
from .experiment import MODES,answers
from .program import parse

def load(m):
    with gzip.open(ROOT/f"{m}.json.gz") as f:return json.load(f)

def rows(m):
    return [r for d in load(m).values() for r in d["rows"]]

def export(name,records):
    with (ROOT/f"{name}.csv").open("w",newline="") as f:
        table=csv.DictWriter(f,fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)

def summary(rs):
    used=Counter(t for r in rs for t in r["calls"])
    return dict(n=len(rs),passed=sum(r["result"]["ok"] for r in rs),
        clipped=sum(r["result"]["clips"]>0 for r in rs),
        invalid=sum(r["result"]["invalid"] for r in rs),
        small=used["4"],teacher=used["27"],saved=sum(r["saved"] for r in rs),
        stored_4=sum(r["saved"] and r["events"][-1]["source"]=="4" for r in rs),
        stored_27=sum(r["saved"] and r["events"][-1]["source"]=="27" for r in rs),
        reused=sum(bool(r["program"] and r["events"] and r["events"][-1]["source"]=="reuse") for r in rs),
        state=sum(any(";" in t for t,g in r["program"]) for r in rs))

def matches(a,b,metric="result"):
    assert [r["key"] for r in a]==[r["key"] for r in b]
    c=Counter((r[metric]["ok"],s[metric]["ok"]) for r,s in zip(a,b))
    return dict(n=len(a),both=c[True,True],won=c[True,False],lost=c[False,True],neither=c[False,False])

def main(tag=""):
    table=[];groups=[];paired=[];snapshots={};allrows={}
    for m in MODES:
        series=rows(m+tag)
        allrows[m]=series
        snapshots[m]={s:r["archive"] for s,r in load(m+tag).items()}
        assert len(series)==len(set(r["key"] for r in series))==300
        live=[r for r in series if r["phase"]!="locked"]
        held=[r for r in series if r["phase"]=="locked"]
        info=summary(live)
        for key,val in (("pair",True),("single",False)):
            rs=[r for r in held if r["pair"]==val]
            assert len(rs)==30
            for metric in ("blind","retrieve","result"):
                info[key+"_"+metric]=sum(r[metric]["ok"] for r in rs) if metric in rs[0] else ""
        table.append(dict(mode=m,**info))
        for kind,values in (("phase",PHASES),("seed",SEEDS),("mechanism",sorted({r["mechanism"] for r in live}))):
            for value in values:
                rs=[r for r in (series if kind=="phase" else live) if r[kind]==value]
                groups.append(dict(mode=m,field=kind,value=value,**summary(rs)))
    for m,b in (("hybrid","numeric"),("hybrid","reset"),("hybrid","always"),("numeric","static"),("numeric","rls"),("unbounded","numeric")):
        for p in ("all",*PHASES):
            select=lambda r:r["phase"]!="locked" if p=="all" else r["phase"]==p
            paired.append(dict(mode=m,baseline=b,phase=p,**matches(*[[r for r in allrows[name] if select(r)] for name in (m,b)])))
    usages=[]
    for size in ("4","27"):
        responses=answers(size,tag)
        for name in ("generated",*MODES):
            keys=list(responses) if name=="generated" else [r["key"] for r in allrows[name] if size in r["calls"]]
            ds=[responses[k] for k in keys]
            usages.append(dict(model=size,mode=name,n=len(ds),parsed=sum(bool(parse(d["raw"])) for d in ds),
              recurrent=sum(any(";" in t for t in parse(d["raw"])) for d in ds),
              input_tokens=sum(d["prompt"] for d in ds),output_tokens=sum(d["tokens"] for d in ds)))
    for name,data in (("summary",table),("groups",groups),("paired",paired),("usage",usages)):export(name+tag,data)
    (ROOT/f"archives{tag}.json").write_text(json.dumps(snapshots,indent=1))
if __name__=="__main__":main("-explicit" if "--explicit" in sys.argv else "")
