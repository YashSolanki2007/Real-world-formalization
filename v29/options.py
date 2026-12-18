"""Exploratory grounded choice study, separate from open generation."""
import json,sys
import numpy as np
from pathlib import Path
from .design import cases, SEEDS, ATOMS, feature, probes, KINDS, unit
from .requests import phrase,diagnostic

def options(c):
    s,y=probes(c)
    # Score every nonzero, non-duplicate primitive by fit on the first ten calibration measurements.
    fits=[]; seen=set()
    for t in ATOMS:
        v=feature(t,s[:,:10])
        key=v.round(7).tobytes()
        if key in seen or np.linalg.norm(v)<1.e-6: continue
        seen.add(key)
        g=np.clip(v@y[:10]/(v@v),0.,25.)
        fits.append((float(np.mean((g*v-y[:10])**2)**.5),t))
    fits.sort()
    rng=np.random.default_rng(101*c.seed+c.i)
    # Give candidates in fresh random order, with residuals for the validation-free fit only.
    picks=fits[:6]
    rng.shuffle(picks)
    return {chr(65+i):v for i,v in enumerate(picks)}

def build(c,prior=None):
    opts=options(c)
    prompt="Apparatus: "+", ".join(KINDS[k] for k in c.names)+". Predicted RMS errors in "+unit(c)+" on 10 probes:\n"
    for letter,(error,t) in opts.items():
        prompt+=f"{letter}: {phrase(t)}; error={error:.4f}\n"
    if prior is not None:
        d=opts.get(prior.strip())
        prompt+=diagnostic(c,d[1] if d else "")
    return dict(key=c.key,messages=[dict(role="system",content="Choose the best single physical load law. Prefer the smallest numerical prediction error. Reply ONLY with its capital letter."),dict(role="user",content=prompt)],options={k:t for k,(e,t) in opts.items()})

def main():
    mode=sys.argv[1]
    base=Path("results")
    if mode=="teacher": prior=json.loads((base/"choice-3B.json").read_text())["answers"]
    rows=[]
    for seed in SEEDS:
        for phase in (("stream",) if mode=="teacher" else ("stream","offline","retention","novel","damage","audit")):
            for c in cases(seed,phase):
                rows.append(build(c,prior[c.key]["raw"] if mode=="teacher" else None))
    Path("inputs/choice-"+mode+".json").write_text(json.dumps(rows))
if __name__=="__main__": main()
