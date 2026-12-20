"""Verify stored evidence, source isolation, model proposal and timing comparisons."""
import json,csv
from collections import Counter
import numpy as np
from v31.world import prefix,SEEDS,schedule
from v31.feedback import fresh
from .diagnose import prompts,replies,ROOT
from .novel import prompts as novel
from .study import load,MODES,challenge,prediction
from .control import safe
from .probes import intervene

def main():
    for tag,fn in (("",prompts),("-novel",novel)):
        inputs=json.loads((ROOT/f"messages{tag}.json").read_text())
        assert inputs==fn()
        for s in ("4","27"):assert set(inputs)==set(replies(s,tag))
        print(len(inputs),"diagnostics verified for both models",tag,flush=True)
    for seed in SEEDS:
        d=load("stream-"+str(seed))
        seq=list(schedule(seed))
        for m in MODES:
            book=[]
            assert len(d["rows"][m])==100
            for c,r in zip(seq,d["rows"][m]):
                assert r["key"]==c.key and r["versions"]==len(book)
                if c.phase=="locked":
                    assert not r["calls"] and not r["save"] and r["probe"]=="PASSIVE"
                    assert all(t in {name for p in book for name,k in p} for t,k in r["program"])
                if r["save"]:
                    assert r["control"]["ok"] and not r["control"]["clips"] and r["control"]["residual"]<.38
                    assert r["program"] and r["program"] not in book
                    book.append(r["program"])
                if m=="hybrid":
                    ref=prefix(c)
                    pack,_=intervene(c,ref,r["probe"])
                    p=tuple(tuple(x) for x in r["program"])
                    assert safe(c,pack,p,force=3)==r["control"]
                    assert prediction(ref,challenge(c,ref),p)==r["forecast"]
            assert book==d["books"][m]
        print(seed,"all archive histories and hybrid replay verified",flush=True)
    with open("results/v31_h200/sensitivity.csv") as f:
        a=[r for r in csv.DictReader(f) if float(r["accel_sigma"])==.025]
    fresh_rows=[r for seed in SEEDS for r in load("fresh-"+str(seed))]
    assert len(fresh_rows)==168
    for row in a:
        rs=[t for r in fresh_rows for t in r["trials"] if t["channel"]=="force" and t["method"]=="observer" and t["ms"]==int(row["extra_delay_ms"])]
        assert len(rs)==168 and sum(t["ok"] for t in rs)==int(row["passed"])
        assert round(np.mean([t["mae"] for t in rs]),4)==float(row["mae"])
    print("All four V31 delay baselines match, including rounded MAEs")
    for r in fresh_rows:
        assert max(r["predictions"]["oracle"])<1.e-8
        assert len(r["trials"])==62
        assert not any(t["invalid"] for t in r["trials"])
    print("Verified 10416 delay comparisons and 168 oracle forecasts")
    assert len(load("mujoco"))==540
    assert len(load("novel"))==630
    from .reuse import unseen,test_pack,mixed
    from .model import GRID,Fit
    from .study import select
    rows=load("reuse")
    assert len(rows)==990
    banks={}
    for s in SEEDS:
        bank=[]
        for r in rows:
            if r["seed"]!=s or r["mode"]!="learn":continue
            assert bank==r["bank"]
            if r["added"]:
                assert r["control"]["ok"] and not r["control"]["clips"]
                assert r["control"]["residual"]<=.38
                bank.extend(r["added"])
        banks[s]=bank
    pooled=list(dict.fromkeys(t for bank in banks.values() for t in bank))
    for s in SEEDS:
        group=[r for r in rows if r["seed"]==s and r["mode"]!="learn"]
        for c in unseen(s):
            pack=test_pack(c)
            fitter=Fit(pack[0],72)
            batch=[r for r in group if r["key"]==c.key]
            assert len(batch)==5
            for r in batch:
                assert r["calls"]==[] and not r["added"]
                if r["mode"]=="shared":assert r["bank"]==pooled
                if r["mode"]=="reuse":assert r["bank"]==banks[s]
                p=select(fitter.rank(GRID+tuple(r["bank"])))
                assert [list(t) for t in p]==r["p"]
                assert safe(c,pack,p,force=7,physics=mixed)==r["control"]
    print("All 900 frozen transfer decisions and trajectories rechecked")
if __name__=="__main__":main()
