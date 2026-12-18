"""Regenerate prompts, replay all trajectories and check persistence and query gates."""
import json
import numpy as np
from .world import SEEDS,schedule,prefix,observe,explicit,ROOT
from .experiment import answers,MODES
from .program import Evidence
from .control import test,aggregate
from .metrics import load

def main():
    for tag,builder in (("",observe),("-explicit",explicit)):
        packets={c.key:prefix(c) for s in SEEDS for c in schedule(s)}
        expected={c.key:builder(packets[c.key][0]) for s in SEEDS for c in schedule(s) if c.phase!="locked"}
        assert len(expected)==240
        assert expected==json.loads((ROOT/f"messages{tag}.json").read_text())
        for size in ("4","27"):
            assert set(answers(size,tag))==set(expected)
        print("Verified 480 responses and 240 training-only prompts",tag)
        for mode in MODES:
            records=load(mode+tag)
            writes=0
            for seed in SEEDS:
                history=[]
                group=records[str(seed)]
                assert len(group["rows"])==100
                for c,r in zip(schedule(seed),group["rows"]):
                    assert r["key"]==c.key and r["before"]==len(history)
                    calls=[e["source"] for e in r["events"] if e["source"] in ("4","27")]
                    assert calls==r["calls"]
                    if c.phase=="locked":
                        assert not calls and not r["saved"]
                        if mode!="rls":
                            terms={t for p in history for t,k in p}
                            assert all(t in terms for t,k in r["program"])
                    if mode=="hybrid" and calls:
                        assert calls in (["4"],["4","27"])
                        assert any(e["source"]=="search" for e in r["events"])
                    packet=packets[c.key]
                    if "blind" in r:assert test(c,packet,aggregate(history),True)==r["blind"]
                    result=test(c,packet,r["program"])
                    assert result==r["result"]
                    if mode not in ("rls","motor"):
                        passed=[e for e in r["events"] if e["result"] and e["result"]["passed"]]
                        if passed:
                            assert len(passed)==1 and passed[0]==r["events"][-1]
                            assert passed[0]["result"]["program"]==r["program"]
                            ev=Evidence(packet[0])
                            diff=ev.y-sum(ev.col(t)*g for t,g in r["program"])
                            assert max(np.mean(d**2)**.5 for d in (diff[:56],diff[56:76],diff[76:]))<=.34
                        else:assert not r["program"]
                    if r["saved"]:
                        assert result["ok"] and not result["clips"] and result["force"]<=.45
                        assert r["program"] not in history and mode!="reset"
                        history.append(r["program"])
                        writes+=1
                assert history==group["archive"]
            print(mode+tag,"matched 300 trajectories and",writes,"writes",flush=True)
if __name__=="__main__":main()
