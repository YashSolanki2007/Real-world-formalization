"""On-demand extension using only consecutive transitions during a moving trial.
Simulation pauses for inference. No reset probes or state rewind within a trial.
"""
import json
import math
import time
import gzip
import numpy as np
from .world import SEEDS,DEVICES,DT,MASS,ROOT,schedule,start,forces,transition,motor
from .experiment import BASIC,FIXED
from .program import fit,rmse,residual,controller,ERRORS,parse
from .prompts import HEADER,tab
from .search import discover

class Live:
    def __init__(self,c,program):
        self.c=c
        self.previous=self.program=program
        self.x,self.v,self.goal,self.phase=start(c)
        self.ref=self.v
        self.hist=[self.v]*4
        self.plant=forces(c)
        self.net=motor(c.seed)
        self.rng=c.rng(81)
        self.seen=[]
        self.errors=[]
        self.load_error=[]
        self.clips=0
        self.actions=[]
        self.events=[]

    def advance(self,ticks):
        model=controller(self.program)
        for _ in range(ticks):
            i=len(self.seen)
            target=self.goal*(-1 if (i//40)%2 else 1)
            z=.79*math.sin(.102*i+self.phase)+(1. if "pressure" in self.c.names else 0.)
            w=self.hist[i]
            try: load=model(self.x,self.v,z,w)
            except ERRORS:
                load=0.
                self.clips+=1
            raw=self.net(self.x,self.v,target)+load
            u=min(32.,max(-32.,raw))
            self.clips+=int(raw!=u)
            x,v=transition(self.x,self.v,z,w,u,self.plant)
            y=u-3.2*self.x-.55*self.v-MASS*(v-self.v)/DT+self.rng.normal(0,.03)
            self.seen.append((self.x,self.v,z,w,y))
            self.ref+=DT*min(6.,max(-6.,2.8*(target-self.ref)))
            self.load_error.append(abs(y-load))
            self.errors.append(abs(v-self.ref))
            self.actions.append((u,load,self.ref,v))
            self.hist.append(self.v)
            self.x,self.v=x,v

    def passing(self):
        return np.mean(self.load_error[-40:])<=.45 and np.mean(self.errors[-20:])<.2

    def update(self,mode):
        self.event=dict(tick=len(self.seen),source="unchanged",before=self.program)
        self.events.append(self.event)
        if mode=="none" or self.passing(): return False
        samples=np.array(self.seen)
        # Chronological groups, interleaved so every split sees velocity changes.
        k=np.arange(len(samples))%5
        self.train=samples[k<3]
        self.valid=samples[k==3]
        self.confirm=samples[k==4]
        if self.program and self.attempt((tuple(t for t,g in self.program),),"refit"): return False
        if self.attempt(FIXED,"initial"): return False
        if mode in ("numeric","hybrid"):
            if self.attempt(discover(self.train)[0],"search"): return False
        return mode in ("teacher","hybrid")

    def attempt(self,pool,name):
        offers=[]
        for terms in pool:
            try:
                p=fit(terms,self.train)
                err=max(rmse(residual(p,self.train)),rmse(residual(p,self.valid)))
                offers.append((err+.001*len(p),p))
            except ERRORS: continue
        if not offers: return False
        score,p=min(offers)
        try:
            if score>.18 or rmse(residual(p,self.confirm))>.18: return False
            # Do not accept an equation which is already inconsistent in the present state.
            old=rmse(residual(self.program,self.train)) if self.program else rmse(self.train[:,4])
            if score>old*.9: return False
        except ERRORS: return False
        self.program=p
        self.event.update(source=name,after=p)
        return True

    def prompt(self):
        obs=self.train[np.linspace(0,len(self.train)-1,16,dtype=int)]
        info=DEVICES[self.c.names[0]]+"\nCurrent load model (expression, fitted gain): "+str(self.program)
        if len(self.events)>1: info+="\nEarlier draft: "+self.events[0].get("raw","none")
        return [dict(role="system",content=HEADER),
                dict(role="user",content=info+"\nObserved motion only:\n"+tab(obs)+"\nExpressions only.")]

    def finish(self):
        ok=max(np.mean(self.errors[100:120]),np.mean(self.errors[140:160]))<.2
        accepted=bool(ok and self.clips==0 and np.mean(self.load_error[-80:])<=.45)
        return dict(key=self.c.key,effect=self.c.names[0],seed=self.c.seed,block=self.c.index,
                    first_ok=bool(np.mean(self.errors[20:40])<.2),success=bool(ok),
                    accepted=accepted,initial=self.previous,final=self.program,events=self.events,
                    clips=self.clips,mae=float(np.mean(self.errors)),last_mae=float(np.mean(self.errors[-80:])),
                    trace=self.actions)

def sequential(mode,query=None):
    bank={}
    streams=[list(schedule(s,"stream")) for s in SEEDS]
    output=[]
    for block in range(6):
        # Each seed/device pair owns an independent memory, so simultaneous requests
        # within a block cannot use a later answer.
        trials=[]
        for stream in streams:
            for c in stream[block*12:block*12+12]:
                trials.append(Live(c,bank.get((c.seed,c.names),())))
        for _ in range(2):
            pending=[]
            for trial in trials:
                trial.advance(40)
                if trial.update(mode): pending.append(trial)
            if pending:
                messages=[t.prompt() for t in pending]
                before=time.perf_counter()
                replies=query(messages)
                latency=time.perf_counter()-before
                assert len(replies)==len(pending)
                for t,msg,reply in zip(pending,messages,replies):
                    t.event.update(reply,messages=msg,batch_s=latency,batch_n=len(pending))
                    t.attempt([(expr,) for expr in parse(reply["raw"])],"teacher")
        for t in trials:
            t.advance(80)
            row=t.finish()
            if row["accepted"]: bank[t.c.seed,t.c.names]=t.program
            output.append(row)
        print(mode,block,len(output),sum(x["success"] for x in output),
              sum("raw" in ev for row in output for ev in row["events"]),flush=True)
        with gzip.open(ROOT/f"online-{mode}.json.gz","wt") as f:
            json.dump(output,f,allow_nan=False,separators=(",",":"))
    return output

if __name__=="__main__":
    for mode in ("none","refit","numeric"): sequential(mode)
