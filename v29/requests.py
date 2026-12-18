"""Build counterfactual calls from observable probe records. No episode solution in keys or prompt."""
import json, re, sys
from pathlib import Path
import numpy as np
from .design import ATOMS, PORTS, SEEDS, KINDS, unit, feature, probes, cases

HEADER="""Infer a missing physical load from a table of independent measured probes. Return an executable expression. Each term has an unknown POSITIVE scale automatically fitted by the runtime. The inputs are SI quantities divided by their SI unit.
DSL: a letter followed by exponent p means sign(z)*abs(z)^p. p=0 means sign. Exponents: 0,0.5,1,1.2,1.5,1.7,2,2.4,2.5,3,4.
V velocity, X displacement, A slope angle, Q joint angle, D relative extension, C nonnegative closing speed, B signed breakaway indicator. SINA=sin(A), SINQ=sin(Q), NV0=cos(A)*sign(V).
Example: if load is proportional to signed extension squared output D2. If two independent effects add, join terms with +. Use at most 3 terms. Ignore absent (zero) inputs. Return ONLY the DSL, no coefficient, code fence or explanation."""
def parse(raw):
    line=raw.strip().upper().replace(" ","").splitlines()
    if len(line)!=1: return ()
    terms=line[0].split("+")
    return tuple(terms) if 0<len(terms)<=3 and len(set(terms))==len(terms) and all(t in ATOMS for t in terms) else ()

def context(c):
    s,y=probes(c)
    cols=[i for i,x in enumerate(s) if np.any(x)]
    data=" ".join([PORTS[i] for i in cols])+f" load({unit(c)})\n"
    for i in range(10):
        data+=" ".join(f"{float(a):.3f}" for a in [*(s[j,i] for j in cols),y[i]])+"\n"
    return "Apparatus: "+", ".join(KINDS[k] for k in c.names)+".\n"+data

def request(c,extra="",key=None):
    return dict(key=key or c.key,messages=[dict(role="system",content=HEADER),
                                           dict(role="user",content=context(c)+extra+"Return DSL only.")])

def diagnostic(c,raw):
    terms=parse(raw)
    if not terms: return "Local draft failed syntax checks. Infer the expression independently.\n"
    s,y=probes(c)
    a=np.stack([feature(t,s) for t in terms],axis=1)
    g=np.maximum(0,np.linalg.lstsq(a[:12],y[:12],rcond=None)[0])
    return "Local draft "+raw.strip()+" had held-out calibration RMSE %.3f. Check it independently.\n"%np.mean((a[12:18]@g-y[12:18])**2)**.5

def phrase(t):
    if t in ("SINA","SINQ","NV0"):
        return {"SINA":"the sine of slope","SINQ":"the sine of joint angle","NV0":"the sign of velocity times cosine of slope"}[t]
    noun=dict(V="velocity",X="displacement",Q="joint angle",A="slope angle",D="relative extension",C="closing speed",B="breakaway indicator")[t[0]]
    return "the sign of "+noun if t[1:]=="0" else f"the signed power {t[1:]} of {noun}"

def main():
    dest=Path("inputs")
    mode=sys.argv[1]
    if mode=="initial":
        rows=[request(c) for seed in SEEDS for phase in ("stream","offline","retention","novel","audit","damage") for c in cases(seed,phase)]
        (dest/"base.json").write_text(json.dumps(rows))
    elif mode=="teacher":
        ans=json.loads(Path("results/3B.json").read_text())["answers"]
        rows=[request(c,diagnostic(c,ans[c.key]["raw"])) for seed in SEEDS for c in cases(seed,"stream")]
        (dest/"teacher.json").write_text(json.dumps(rows))
    elif mode=="memory":
        # Lossless English renderings, shuffled with respect to subsequent tasks, one read per atom.
        rows=[dict(key=t,messages=[dict(role="system",content=HEADER),dict(role="user",content="Convert this stored note back to one DSL term: Load is proportional to "+phrase(t)+". Return only the term.")]) for t in ATOMS]
        (dest/"memory.json").write_text(json.dumps(rows))
if __name__=="__main__": main()
