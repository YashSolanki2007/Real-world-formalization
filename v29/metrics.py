"""Recreate count tables and paired outcomes from the per-episode logs."""
from .evaluate import ROOT
from .design import SEEDS,MIX
import csv, gzip, json
from collections import Counter
from statistics import mean
from functools import lru_cache

def load(name):
    return json.loads((ROOT/name).read_text())

def rows(stem):
    with gzip.open(ROOT/(stem+"-traces.jsonl.gz"),"rt") as f:
        for line in f: yield json.loads(line)

def export(name,data):
    with (ROOT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def main():
    contrasts=[]; counts=[]; failures=[]
    for path in sorted(ROOT.glob("*-summary.json")):
        stem=path.name.replace("-summary.json","")
        summary=load(path.name)["summary"]
        scores={}
        for r in rows(stem):
            assert r["peak"]<=32+1e-6
            if r["phase"]!="stream" and r["method"]!="C": assert not r["teacher"]
            scores.setdefault((r["method"],r["phase"]),{})[r["key"]]=r
        for (m,phase),d in scores.items():
            a=list(d.values())
            stats=summary[m][phase]
            assert sum(x["success"] for x in a)==stats["success"] and len(a)==stats["n"]
            counts.append(dict(run=stem,phase=phase,method=m,**{k:stats[k] for k in ["n","success","teacher","local","library_hits","clips"]},
                               rate=round(stats["success"]/len(a),6),seeds="/".join(map(str,stats["by_seed"]))))
            if m=="J" and phase=="offline":
                for effect in MIX:
                    sub=[r for r in a if r["effect"]==effect]
                    failures.append(dict(run=stem,effect=effect,n=len(sub),passed=sum(x["success"] for x in sub),
                                         rejected=sum(x["source"]=="motor" for x in sub)))
            if m=="J": continue
            j=scores["J",phase]
            assert d.keys()==j.keys()
            wins=sum(j[k]["success"] and not d[k]["success"] for k in d)
            losses=sum(not j[k]["success"] and d[k]["success"] for k in d)
            contrasts.append(dict(run=stem,phase=phase,comparator=m,n=len(d),J_only=wins,other_only=losses,
                                    gap_pp=round(100*(wins-losses)/len(d),3)))
    export("counts.csv",counts)
    export("paired.csv",contrasts)
    export("composition.csv",failures)
    print(len(counts),"matched groups")
if __name__=="__main__": main()
