"""Post-hoc opportunity check. Replay alternative decisions with the same prior archive."""
from .metrics import load,export
from .experiment import answers
from .world import SEEDS,schedule,prefix,ROOT
from .program import Evidence,parse,BASIC
from .control import test
import json

def main():
    d=load("hybrid")
    four,large=(answers(k,"-explicit") for k in ("4","27"))
    outcomes=[]
    for s in SEEDS:
        book=[]
        for c,r in zip(schedule(s),d[str(s)]["rows"]):
            if c.phase=="locked":break
            assert len(book)==r["before"]
            packet=prefix(c)
            ev=Evidence(packet[0])
            prior=tuple(dict.fromkeys(t for p in book for t,k in p))+BASIC
            row=dict(key=c.key,miss=not r["result"]["ok"],called="27" in r["calls"],
                     first_window_failed=r["result"]["windows"][0]>=.2)
            small=parse(four[c.key]["raw"])
            teacher=parse(large[c.key]["raw"])
            for arm,terms in (("prior",()),("4",small),("27",teacher),("both",small+teacher)):
                offer=ev.best(prior+terms,book)
                program=offer["program"] if offer and offer["passed"] else ()
                row[arm]=dict(program=program,uses_new=any(t not in prior for t,k in program),
                              **test(c,packet,program))
            outcomes.append(row)
            if r["saved"]:book.append(tuple(tuple(t) for t in r["program"]))
    (ROOT/"routing.json").write_text(json.dumps(outcomes,separators=(",",":")))
    summary=[]
    for label,subset in (("all",outcomes),("missed_by_gate",[x for x in outcomes if x["miss"] and not x["called"]])):
        for arm in ("prior","4","27","both"):
            summary.append(dict(cases=label,arm=arm,n=len(subset),
                  wins=sum(x["miss"] and x[arm]["ok"] for x in subset),
                  wins_new_term=sum(x["miss"] and x[arm]["ok"] and x[arm]["uses_new"] for x in subset),
                  losses=sum(not x["miss"] and not x[arm]["ok"] for x in subset),
                  clipped=sum(x[arm]["clips"]>0 for x in subset)))
    export("routing",summary)
if __name__=="__main__":main()
