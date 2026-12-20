"""Summarize matched outcomes and usage. All counts refer to simulated deployments."""
import csv,json
import numpy as np
from collections import Counter
from .study import load,ROOT,MODES,SEEDS,HORIZONS
from .diagnose import replies

def table(name,items):
    with (ROOT/f"{name}.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)

def groups(rows,*keys):
    stats={}
    for r in rows:
        k=tuple(r[key] for key in keys)
        stats.setdefault(k,[]).append(r)
    return [(dict(zip(keys,k)),rs) for k,rs in stats.items()]
def mean(xs):
    return round(float(np.mean(list(xs))),6)
def scores(rs):
    return dict(n=len(rs),passed=sum(r["ok"] for r in rs),
        clips=sum(r["clips"]>0 for r in rs),invalid=sum(r["invalid"] for r in rs),
        mae=mean(r["mae"] for r in rs if not r["invalid"]))
def forecast(rs):
    return {f"err_{25*h}ms":mean(r["forecast"][i] for r in rs) for i,h in enumerate(HORIZONS)}

def main():
    records=[load("stream-"+str(s)) for s in SEEDS]
    (ROOT/"archives.json").write_text(json.dumps({str(s):d["books"] for s,d in zip(SEEDS,records)},indent=1))
    rows=[];phases=[]
    for m in MODES:
        series=[r for d in records for r in d["rows"][m]]
        for split,rs in [("stream",[r for r in series if r["phase"]!="locked"]),
                         ("singles",[r for r in series if r["phase"]=="locked" and len(r["names"])==1]),
                         ("pairs",[r for r in series if r["phase"]=="locked" and len(r["names"])==2])]+[
                             (g["phase"],a) for g,a in groups(series,"phase") if g["phase"]!="locked" and g["phase"]!="pairs"]+[
                             ("earlier_pairs",[r for r in series if r["phase"]=="pairs"])]:
            calls=Counter(k for r in rs for k in r["calls"])
            item=dict(mode=m,split=split,**scores([r["control"] for r in rs]),
                     pure=sum(r["pure"]["ok"] for r in rs),
                     blind=sum(r["blind"]["ok"] for r in rs) if "blind" in rs[0] else "",
                     accepted=sum(bool(r["program"]) for r in rs),saved=sum(r["save"] for r in rs),
                     probes=sum(r["probe"]!="PASSIVE" for r in rs),small=calls["4"],teacher=calls["27"],
                     new_lm_feature=sum(r["used_lm_term"] for r in rs),effort=mean(r["cost"]["extra_effort"] for r in rs),
                     work=mean(r["cost"]["work"] for r in rs),id_mae=mean(r["cost"]["id_mae"] for r in rs),**forecast(rs))
            (rows if split in ("stream","singles","pairs") else phases).append(item)
    table("stream",rows)
    table("phases",phases)
    fresh=[r for s in SEEDS for r in load("fresh-"+str(s))]
    preds=[]
    for method in fresh[0]["predictions"]:
        preds.append(dict(method=method,**forecast([dict(forecast=r["predictions"][method]) for r in fresh])))
    table("forecasts",preds)
    control=[];pairs=[]
    for r in fresh:
        for t in r["trials"]:control.append(dict(key=r["key"],**t))
    table("latency",[dict(**g,**scores(rs)) for g,rs in groups(control,"channel","ms","method")])
    for g,rs in groups(control,"channel","ms"):
        if g["channel"]=="update":continue
        base={x["key"]:x for x in rs if x["method"]=="observer"}
        for name,sub in groups(rs,"method"):
            pairs.append(dict(**g,**name,won=sum(x["ok"] and not base[x["key"]]["ok"] for x in sub),
                       lost=sum(not x["ok"] and base[x["key"]]["ok"] for x in sub)))
    table("paired",pairs)
    table("ablation",[dict(**g,**scores([r["control"] for r in rs]),**forecast(rs))
                     for g,rs in groups(load("ablation"),"mode","thermal")])
    table("snapshots",[dict(**g,**scores([r["control"] for r in rs]),pure=sum(r["pure"]["ok"] for r in rs),
                       avg_terms=mean(r["terms"] for r in rs),**forecast(rs))
                       for g,rs in groups(load("snapshots"),"cutoff","pair")])
    table("mujoco",[dict(**g,n=len(rs),passed=sum(r["ok"] for r in rs),
             selected=sum(bool(r["p"]) for r in rs),end_error=mean(r["error"] for r in rs),
             clipped=sum(r["clips"]>0 for r in rs)) for g,rs in groups(load("mujoco"),"mode","ms")])
    tags=[""]
    if (ROOT/"novel.json.gz").exists():
        tags.append("-novel")
        novel=load("novel")
        table("novel",[dict(mode=g["mode"],name=g.get("name","all"),**scores([r["control"] for r in rs]),**forecast(rs),
              added=sum(r["used_extra"] for r in rs),small=sum("4" in r["calls"] for r in rs),
              teacher=sum("27" in r["calls"] for r in rs))
              for g,rs in groups(novel,"mode")+groups(novel,"mode","name")])
    usage=[]
    for tag in tags:
        for size in ("4","27"):
            d=json.loads((ROOT/f"qwen{size}{tag}.json").read_text())
            out=replies(size,tag)
            probes=Counter(w for w,p in out.values())
            usage.append(dict(dataset=tag or "original",model=d["model"],n=len(out),features=sum(bool(p) for w,p in out.values()),
                probes=json.dumps(probes),input_tokens=sum(x["prompt"] for x in d["answers"].values()),
                output_tokens=sum(x["tokens"] for x in d["answers"].values()),batch_seconds=d["seconds"]))
    table("usage",usage)
if __name__=="__main__":main()
