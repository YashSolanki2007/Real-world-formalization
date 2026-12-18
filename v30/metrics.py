"""Auditable paired counts and costs. Keep first attempt separate from physical retries."""
import csv
import gzip
import json
from collections import Counter
from statistics import mean
from .world import ROOT, NAMES, SEEDS, KNOWN
from .experiment import METHODS

def load(name):
    p=ROOT/name
    with (gzip.open(p,"rt") if name.endswith(".gz") else p.open()) as f: return json.load(f)

def export(name,rows):
    with (ROOT/name).open("w",newline="") as f:
        csvout=csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)

def stream(rows):
    attempts=[a for r in rows for h in r["history"] for a in h["attempts"]]
    stages=Counter(a["source"] for a in attempts)
    count=lambda key:sum(bool(key(row)) for row in rows)
    first=count(lambda r:r["first"]["success"])
    return dict(n=len(rows),first=first,
        after1=count(lambda r:(r["history"][0]["outcome"] if r["history"] else r["first"])["success"]),
        final=count(lambda r:r["final"]["success"]),
        recovered=count(lambda r:not r["first"]["success"] and r["final"]["success"]),
        lost=count(lambda r:r["first"]["success"] and not r["final"]["success"]),
        clips=count(lambda r:r["final"]["clips"]),
        diagnostic_rounds=sum(len(r["history"]) for r in rows),
        physical_retries=sum(h["retried"] for r in rows for h in r["history"]),
        small=stages["small"]+stages["fixed"],teacher=stages["large"],searches=stages["search"],
        teacher_tokens=sum(a.get("generated_tokens",0)+a.get("input_tokens",0) for a in attempts if a["source"]=="large"),
        total_tokens=sum(a.get("generated_tokens",0)+a.get("input_tokens",0) for a in attempts),
        accepted=count(lambda r:r["committed"]),
        teacher_admissions=count(lambda r:r["committed"] and r["history"][-1]["attempts"][-1]["source"]=="large"),
        mae=round(mean(r["final"]["mae"] for r in rows if r["final"]["mae"] is not None),5))

def main():
    summaries=[]; groups=[]; pairs=[]; bases={}; snapshots={}
    for m in METHODS:
        record=load(f"replay-{m}.json.gz")
        rows=record["stream"]
        assert len(rows)==len(set(x["key"] for x in rows))==216
        assert len(record["offline"])==1008
        snapshots[m]=record["archive"]
        s=stream(rows)
        assert s["first"]+s["recovered"]-s["lost"]==s["final"]
        counts={}
        for p in ("retained","mixture","old","drift"):
            sub=[r for r in record["offline"] if r["phase"]==p]
            counts[p]=sum(t["success"] for t in sub)
            counts[p+"_clips"]=sum(t["clips"]>0 for t in sub)
            assert not any(t.get("invalid") for t in sub)
        summaries.append(dict(method=m,**s,**counts))
        labels=[("block",i) for i in range(6)]+[("seed",i) for i in SEEDS]+[("effect",n) for n in NAMES]+[("known",i) for i in (True,False)]
        for field,key in labels:
            groups.append(dict(method=m,field=field,value=key,**stream([x for x in rows if x[field]==key])))
        bases[m]=dict(first={r["key"]:r["first"]["success"] for r in rows},final={r["key"]:r["final"]["success"] for r in rows},
                      **{phase:{t["key"]:t["success"] for t in record["offline"] if t["phase"]==phase}
                         for phase in ("retained","mixture","old","drift")})
    for a,b in (("F","N"),("F","H"),("F","D"),("F","E"),("F","B"),("F","G"),("K","G"),("K","J"),("K","F"),("J","G")):
        for stage,left in bases[a].items():
            right=bases[b][stage]
            assert left.keys()==right.keys()
            pairs.append(dict(method=a,baseline=b,stage=stage,n=len(left),both=sum(left[i] and right[i] for i in left),
                              method_only=sum(left[i] and not right[i] for i in left),
                              baseline_only=sum(not left[i] and right[i] for i in left),
                              neither=sum(not left[i] and not right[i] for i in left)))
    export("summary.csv",summaries);export("groups.csv",groups);export("paired.csv",pairs)
    (ROOT/"blueprints.json").write_text(json.dumps(snapshots,indent=2))
    shifts=load("refit.json.gz")
    result=[]
    for m in ("F","G","K"):
        for phase in ("drift","retained","old"):
            for n in (0,4,12):
                subset=[x for x in shifts if x["method"]==m and x["n"]==n and x["phase"]==phase]
                result.append(dict(method=m,phase=phase,ticks=n,success=sum(x["success"] for x in subset),
                                   clips=sum(x["clips"]>0 for x in subset),total=len(subset)))
    export("calibration.csv",result)

def live():
    rows=[]
    for m in ("none","refit","numeric","teacher","hybrid"):
        group=load(f"online-{m}.json.gz")
        assert len(group)==216 and all(len(x["trace"])==160 for x in group)
        events=[e for x in group for e in x["events"] if "raw" in e]
        rows.append(dict(method=m,n=len(group),initial_window=sum(x["first_ok"] for x in group),
                         passed=sum(x["success"] for x in group),clipped=sum(x["clips"]>0 for x in group),
                         teacher=len(events),accepted_drafts=sum(e["source"]=="teacher" for e in events),
                         input_tokens=sum(e["input_tokens"] for e in events),output_tokens=sum(e["generated_tokens"] for e in events),
                         total_batch_seconds=round(sum(e["batch_s"]/e["batch_n"] for e in events),2),
                         mean_last_error=round(mean(x["last_mae"] for x in group),4)))
    export("online.csv",rows)
if __name__=="__main__":
    main()
    if (ROOT/"online-config.json").exists(): live()
