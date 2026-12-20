"""Diagnostics from the first 48 transitions only. No apparatus descriptions."""
from pathlib import Path
import numpy as np
import json, hashlib
from v31.world import prefix,schedule,SEEDS
from v31.program import parse

ROOT=Path("results/v32")
SYSTEM="""You are a scientist identifying the unexplained opposing load on a motorized cart at 40 Hz. The table gives the residual y after known nominal dynamics are subtracted. x position, v velocity, a acceleration, u motor force. No apparatus labels. A solver fits gains. You get one experiment. Output exactly four lines.
1. A single test word: PUSH (positive force pulse), PULL (negative pulse), REVERSE (opposing pulses), REST (zero drive then restart), SHAKE (fast alternation) or PASSIVE.
2. One short physical explanation.
3 and 4. Two candidate features, one per line. Each must be executable. Output just the expression using x,v, numeric literals up to 20, + - * / ** tanh sin cos abs sign min max. No y, free coefficients, labels or prose. The standalone expression a is allowed for payload mass. u may occur only within tanh or sign in the output, or freely in a state update. For memory use h=UPDATE;EXPRESSION with h starting at zero. Output uses previous h, then UPDATE runs every tick using h,x,v,u. One syntax example is h=0.7*h+0.3*x;h*v. Propose your own equation. Do not copy the example."""
PROBES=("PASSIVE","PUSH","PULL","REVERSE","REST","SHAKE")
def diagnostics(data):
    x,v,a,u,y=data[:48].T
    hist=np.zeros_like(u)
    for i in range(1,len(u)):hist[i]=.94*hist[i-1]+.06*u[i-1]**2
    h=np.r_[0.,v[:-1]]
    cols=dict(position=x,speed=v,acceleration=a,drag=v*abs(v),direction=np.sign(v),
              position_times_direction=x*np.sign(v),previous_speed=h,delta_speed=v-h,
              squared_effort_history_times_direction=hist*np.sign(u))
    rmse=lambda e:float(np.mean(e*e)**.5)
    lines=["Residual RMS %.3f N. Single-feature tests, fitted on 32 ticks and checked on next 16."%rmse(y),
           "feature / centered correlation / validation RMS N"]
    for name,w in cols.items():
        k=(w[:32]@y[:32])/max(1.e-9,w[:32]@w[:32])
        corr=np.mean((w-w.mean())*(y-y.mean()))/max(1.e-9,w.std()*y.std())
        lines.append(f"{name} {corr:+.3f} {rmse(y[32:]-k*w[32:]):.3f}")
    lines+=["Every fourth tick, x v a u y"]+[" ".join("%.3f"%z for z in row) for row in data[:48:4]]
    return [dict(role="system",content=SYSTEM),dict(role="user",content="\n".join(lines))]
def decode(raw):
    lines=raw.strip().splitlines()
    if not lines:return None,()
    word=lines[0].strip(" .:*").upper()
    # Only standalone a can appear in an accelerative term, so forward simulation
    # never requires an observed future acceleration.
    terms=tuple(t for t in parse("\n".join(lines[2:])) if t=="a" or "a" not in t.replace("tanh","").replace("abs","").replace("max",""))
    return word if word in PROBES else None,terms[:2]
def prompts():
    return {c.key:diagnostics(prefix(c)[0][:48]) for s in SEEDS for c in schedule(s) if c.phase!="locked"}
def replies(size,tag=""):
    d=json.loads((ROOT/f"qwen{size}{tag}.json").read_text())
    assert d["sha256"]==hashlib.sha256((ROOT/f"messages{tag}.json").read_bytes()).hexdigest()
    return {k:decode(o["raw"]) for k,o in d["answers"].items()}
if __name__=="__main__":
    (ROOT/"messages.json").write_text(json.dumps(prompts(),separators=(",",":")))
