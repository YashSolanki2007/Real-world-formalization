"""Sensitivity of the local observer to delayed and noisy acceleration estimates."""
from .feedback import follow,fresh,SEEDS,prefix,export
from .world import ROOT
import json

def main():
    cases=[(c,prefix(c)) for seed in SEEDS for c in fresh(seed)]
    result=[]
    for delay in (0,1,3,7):
        for noise in (.025,.5,2.):
            scores=[follow(c,p,(),True,False,noise,delay) for c,p in cases]
            result.append(dict(extra_delay_ms=delay*25,accel_sigma=noise,n=len(scores),
                        passed=sum(s["ok"] for s in scores),clipped=sum(s["clips"]>0 for s in scores),
                        mae=round(sum(s["mae"] for s in scores)/len(scores),4)))
    export("sensitivity",result)
if __name__=="__main__":main()
