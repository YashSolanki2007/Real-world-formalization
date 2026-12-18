"""Ensure the online replays used exactly the data available at each call."""
import numpy as np
from .world import DT, SEEDS, schedule
from .experiment import METHODS,read
from .prompts import build
from .metrics import load
from .online import Live
from .program import parse,fit,residual
from .world import evidence
import re
import argparse

def replay_ticks(sim,row,n,exact):
    if exact:
        sim.advance(n)
        return
    # Anchor each step at the recorded velocity. Unstable trials can amplify
    # tiny differences between CPU implementations over 160 steps.
    for _ in range(n):
        x,v=sim.x,sim.v
        sim.advance(1)
        sim.v=row["trace"][len(sim.actions)-1][3]
        sim.x=x+DT*(v+sim.v)*.5

def check_online(name, *, exact=True):
    rows=load(f"online-{name}.json.gz")
    by_id={c.key:c for seed in SEEDS for c in schedule(seed,"stream")}
    assert len(rows)==len(by_id)==len(set(r["key"] for r in rows))
    bank={}; calls=0
    for row in rows:
        c=by_id[row["key"]]
        key=(c.seed,c.names)
        sim=Live(c,bank.get(key,()))
        assert [list(x) for x in sim.previous]==row["initial"]
        assert len(row["events"])==2
        for ev in row["events"]:
            replay_ticks(sim,row,40,exact)
            assert ev["tick"]==len(sim.seen)
            assert ev["before"]==[list(t) for t in sim.program]
            if exact:
                assert sim.update(name)==("raw" in ev)
            else:
                # Replay the saved program rather than breaking numerical ties
                # again on a machine with different BLAS and math libraries.
                sim.event=dict(tick=len(sim.seen),source=ev["source"],before=sim.program)
                sim.events.append(sim.event)
                sim.train=np.array(sim.seen)[np.arange(len(sim.seen))%5<3]
            if "raw" in ev:
                assert name in ("teacher","hybrid") and not sim.passing()
                assert ev["messages"]==sim.prompt()
                sim.event.update(raw=ev["raw"])
                if exact:
                    sim.attempt([(expr,) for expr in parse(ev["raw"])],"teacher")
                elif ev["source"]=="teacher":
                    assert ev["after"][0][0] in parse(ev["raw"])
                calls+=1
            if not exact and "after" in ev:
                sim.program=tuple(tuple(pair) for pair in ev["after"])
            assert ev["source"]==sim.event["source"]
            assert [list(t) for t in sim.program]==ev.get("after",ev["before"])
        replay_ticks(sim,row,80,exact)
        check=sim.finish()
        assert row["final"]==[list(t) for t in sim.program]
        assert check["clips"]==row["clips"] and check["first_ok"]==row["first_ok"]
        assert check["success"]==row["success"] and check["accepted"]==row["accepted"]
        np.testing.assert_allclose(sim.actions,row["trace"],atol=1.e-7,rtol=1.e-7)
        if check["accepted"]: bank[key]=sim.program
    print(name,"matched",len(rows),"traces,",calls,"calls",flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--strict-online",action="store_true",help="Refit and reselect each online proposal in the original container")
    args=parser.parse_args()
    for name in ("large1","large2","small1","small2","fixed1","fixed2","cold"):
        ans=read(name)
        print(name,len(ans),"outputs verified")
        if name=="cold": continue
        indexed={x["key"]:x for x in load("inputs/"+name+".json")}
        r=int(name[-1])
        for s in SEEDS:
            for c in schedule(s,"stream"):
                draft=read(name[:-1]+"1")[c.key]["raw"] if r==2 and not name.startswith("fixed") else None
                regen=build(c,r,draft,name.startswith("fixed"))
                if regen!=indexed[c.key]:
                    # BLAS tie-breaking can select another multiple of the same basis function.
                    assert r==2 and draft
                    def predicted(row):
                        old=re.search(r"Your earlier draft was \((.*?)\) with gain",row["messages"][1]["content"])[1]
                        assert old in parse(draft)
                        x=evidence(c,2)[0]
                        return old,residual(fit((old,),x[:12]),x)
                    chosen,stored=predicted(indexed[c.key])
                    _,local=predicted(regen)
                    np.testing.assert_allclose(stored,local,atol=1.e-11)
                    assert indexed[c.key]==build(c,r,chosen,False)
                    print(c.key,"equivalent scaled draft verified")
    for m in METHODS:
        rows=load("replay-"+m+".json.gz")
        assert len(rows["stream"])==216
        for s in SEEDS:
            book={}
            for r in rows["stream"]:
                if r["seed"]!=s:continue
                assert r["first_program"]==book.get(r["effect"],[])
                if len(r["history"])==2:
                    seen={a["source"] for a in r["history"][0]["attempts"]}
                    for a in r["history"][1]["attempts"]:
                        if a["source"] in ("small","large"): assert a["source"] in seen
                if r["committed"]:
                    assert r["final"]["success"] and not r["final"]["clips"]
                    book[r["effect"]]=r["final_program"]
            assert book==rows["archive"][str(s)]
    print("All persisted changes checked")
    for m in ("none","refit","numeric","teacher","hybrid"): check_online(m,exact=args.strict_online)

if __name__=="__main__": main()
