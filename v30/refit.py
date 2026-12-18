"""Post-hoc isolation of calibration drift. Same archived expressions, no new laws or LMs."""
from .experiment import ROOT,SEEDS,gzip,json,schedule,fit,controller,rollout,ERRORS,rmse,residual
from .world import DT,MASS
import numpy as np

def adapt(c,prior,n):
    samples=[]
    active=controller(prior)
    history=[]
    fitted=[]
    rng=c.rng(777)
    def action(x,v,z,w):
        nonlocal active
        if history and len(samples)<n:
            old=history[-1]
            u=old[4]
            y=u-3.2*old[0]-.55*old[1]-MASS*(v-old[1])/DT+rng.normal(0,.03)
            samples.append((*old[:4],y))
            if len(samples)==n and prior:
                # Only a global multiplicative change is estimated. Do not invent new terms.
                a=np.array([active(*row[:4]) for row in samples])
                b=np.array([row[-1] for row in samples])
                if a@a>.04:
                    k=float(np.clip((a@b)/(a@a),.25,4.))
                    candidate=tuple((e,g*k) for e,g in prior)
                    if max(abs(g) for _,g in candidate)<32:
                        active=controller(candidate)
                        fitted.append(k)
        force=active(x,v,z,w)
        from .world import motor,start
        target=start(c)[2]*(1 if len(history)<40 else -1)
        u=min(32.,max(-32.,motor(c.seed)(x,v,target)+force))
        history.append((x,v,z,w,u))
        return force
    try:
        result=rollout(c,action)
    except ERRORS:
        return dict(success=False,clips=0,invalid=True)
    return dict(result,scale=fitted)

def main():
    out=[]
    for method in ("F","G","K"):
        replay=json.load(gzip.open(ROOT/f"replay-{method}.json.gz"))
        baseline={r["key"]:r for r in replay["offline"]}
        for phase in ("retained","drift","old"):
            for seed in SEEDS:
                for c in schedule(seed,phase):
                    frozen=baseline[c.key]
                    for n in (0,4,12):
                        res=adapt(c,frozen["program"],n)
                        if n==0:
                            assert res["success"]==frozen["success"]
                            if "invalid" not in res: assert abs(res["mae"]-frozen["mae"])<1.e-9
                        out.append(dict(method=method,phase=phase,key=c.key,n=n,**res))
            print(method,phase,[sum(x["success"] for x in out if x["method"]==method and x["phase"]==phase and x["n"]==n) for n in (0,4,12)],flush=True)
    with gzip.open(ROOT/"refit.json.gz","wt") as f: json.dump(out,f,separators=(",",":"),allow_nan=False)
if __name__=="__main__": main()
