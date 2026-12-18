"""Optional sequential, network-free (loopback only) pilot using two preinstalled local Ollama models."""
import json,time,urllib.request,sys
from .design import cases
from .options import build
from .evaluate import ROOT
from .runtime import Library,step
from .subsets import best
from .control import roll

class OnDemand:
    def __init__(self,tag,logs,local=None):
        self.tag=tag
        self.logs=logs
        self.local=local

    def __getitem__(self,key):
        assert key==self.case.key
        p=build(self.case,self.local.raw if self.local is not None else None)
        body=dict(model=self.tag,messages=p["messages"],think=False,stream=False,
                  keep_alive="3m",options=dict(temperature=0,num_predict=4,num_ctx=2048,seed=29))
        if "--enum" in sys.argv:
            body["format"]={"type":"string","enum":list(p["options"])}
            body["options"]["num_predict"]=8
        client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req=urllib.request.Request("http://127.0.0.1:11434/api/chat",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        start=time.monotonic()
        with client.open(req,timeout=90) as response: reply=json.load(response)
        self.raw=reply["message"]["content"].strip()
        if "--enum" in sys.argv:
            try: self.raw=json.loads(self.raw)
            except ValueError: self.raw=""
            if not isinstance(self.raw,str): self.raw=""
        term=p["options"].get(self.raw)
        self.logs.append(dict(key=key,model=self.tag,raw=self.raw,term=term,seconds=time.monotonic()-start,
                              load_s=reply.get("load_duration",0)*1e-9,options=p["options"]))
        return (term,) if term else ()

def main():
    calls=[]; records=[]; lib=Library()
    local=OnDemand("qwen3:4b",calls)
    teacher=OnDemand("qwen3:8b",calls,local)
    models=dict(local=local,teacher=teacher,memory={})
    # Same apparatus generator and motor seeds, independent episode order in the last 50 episodes.
    for c in list(cases(29,"stream"))[-50:]:
        teacher.case=local.case=c
        r=step(c,"J",lib,models)
        records.append(r)
        print(c.key,r["source"],r["success"],len(calls),flush=True)
    # No LM access past this boundary.
    frozen=[t for u,t in lib.atoms if u=="N"]
    off=[]
    for c in cases(29,"audit"):
        p=best(c,frozen)
        off.append(dict(key=c.key,program=p,**roll(c,p)))
    (ROOT/("live-enum.json" if "--enum" in sys.argv else "live.json")).write_text(json.dumps(dict(calls=calls,episodes=records,offline=off,
                                                 admissions=lib.events),indent=1))
if __name__=="__main__": main()
