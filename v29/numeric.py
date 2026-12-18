"""Equal-information deterministic selector. Choose the lowest error printed in the Qwen prompt."""
import re,json
from .evaluate import ROOT,aggregate,step,Library,SEEDS,cases,strict
from .subsets import best
from .control import roll

def argmin(row):
    scores=re.findall(r'^([A-F]): .*?error=([0-9.]+)$',row["messages"][1]["content"],re.M)
    assert len(scores)==6
    return (row["options"][min(scores,key=lambda x:float(x[1]))[0]],)

def main():
    prompts=json.loads((ROOT/"inputs/choice-base.json").read_text())
    models=dict(local={r["key"]:argmin(r) for r in prompts},memory={})
    runs=[]; records=[]
    for seed in SEEDS:
        library=Library()
        for phase in ("stream","offline","retention","novel"):
            for c in cases(seed,phase):
                for m in ("B","K"):
                    records.append(step(c,m,library,models))
                if phase=="offline":
                    atoms=tuple(t for u,t in library.atoms if u=="N")
                    p=best(c,atoms)
                    runs.append(dict(key=c.key,fit=p,**roll(c,p)))
    summary={m:{p:aggregate([r for r in records if r["method"]==m and r["phase"]==p])
                for p in ("stream","offline","retention","novel")} for m in ("B","K")}
    print([(m,k,a["success"],a["clips"],a["local"]) for m,s in summary.items() for k,a in s.items()])
    print("subsets",sum(r["success"] for r in runs))
    (ROOT/"numeric.json").write_text(json.dumps(dict(summary=summary,subsets=runs,episodes=records),separators=(",",":")))
if __name__=="__main__": main()
