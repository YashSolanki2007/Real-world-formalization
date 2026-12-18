"""Retrospective evaluation of snapshots on identical locked tests, no writes."""
from .world import SEEDS,schedule,prefix,ROOT
from .metrics import load,export
from .control import test,aggregate
from .program import Evidence
import json

def main():
    archive=load("hybrid")
    snapshots=[]
    for seed in SEEDS:
        rows=archive[str(seed)]["rows"]
        locked=[(c,prefix(c)) for c in schedule(seed) if c.phase=="locked"]
        for checkpoint in (0,10,30,50,70,80):
            ps=[tuple(tuple(t) for t in r["program"]) for r in rows[:checkpoint] if r["saved"]]
            known=tuple(dict.fromkeys(t for p in ps for t,k in p))
            for c,packet in locked:
                ev=Evidence(packet[0])
                frozen=aggregate(ps)
                rec=dict(seed=seed,key=c.key,pair=len(c.plant)>1,checkpoint=checkpoint,versions=len(ps),
                  features=len(known),blind=test(c,packet,frozen,True)["ok"])
                for name,terms in (("retrieve",()),("refit",known)):
                    proposal=ev.best(terms,ps)
                    chosen=proposal["program"] if proposal and proposal["passed"] else ()
                    rec[name]=test(c,packet,chosen)["ok"]
                if checkpoint==80:
                    assert rec["refit"]==rows[c.index]["result"]["ok"]
                    for k in ("blind","retrieve"):assert rec[k]==rows[c.index][k]["ok"]
                snapshots.append(rec)
    export("retention-trials",snapshots)
    summary=[]
    for n in (0,10,30,50,70,80):
        for pair in (False,True):
            rs=[r for r in snapshots if r["pair"]==pair and r["checkpoint"]==n]
            summary.append(dict(after=n,group="pairs" if pair else "singles",n=len(rs),
                        **{k:sum(r[k] for r in rs) for k in ("blind","retrieve","refit")},
                        **{k:sum(r[k] for r in rs)//10 for k in ("versions","features")}))
    export("retention",summary)
if __name__=="__main__":main()
