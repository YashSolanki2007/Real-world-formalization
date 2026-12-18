"""All LM-visible information comes from instrument metadata and measured calibration points."""
import json
from .world import ROOT,SEEDS,schedule,DEVICES,evidence
from .program import parse,fit,rmse,residual,ERRORS

HEADER="""Find the unknown load opposing a cart's motor. The controller adds your predicted load in newtons. Infer the shape from measurements. The runtime fits ONE free scalar gain per candidate, including its sign. You must supply any offsets, frequencies, thresholds and nonlinear structure. Give up to three alternative expressions, one per line, best first. Each line is a separate whole model. No prose, labels, code fences, units, or equals sign.
Allowed variables (SI values divided by their units): x position, v speed, z auxiliary reading, w speed 0.10 s earlier. Use lowercase names, decimal constants, + - * / ** and abs, sign, tanh, sin, cos, exp, sqrt, log, min, max. Use explicit multiplication. Powers have fixed positive exponent <=4. No other syntax. Check behavior on positive and negative samples. Uninformative columns are distractors."""
CLOSED="""Model a cart's unexplained opposing load. Give up to 3 alternative models. Each line MUST be a sum of a subset of x, v, sign(v), v*abs(v). Use unit coefficients, a + separator, no repeats. The runtime fits every selected coefficient separately from the measurements. x is position, v speed, z auxiliary reading and w delayed speed. Ignore the latter two. Output only those expressions, one per line. No labels or explanation."""

def tab(data,errors=None):
    head="x v z w measured_load"+(" measurement_minus_draft" if errors is not None else "")
    lines=[head]
    for i,row in enumerate(data):
        lines.append(" ".join(f"{x:.3f}" for x in row)+(f" {errors[i]:.3f}" if errors is not None else ""))
    return "\n".join(lines)

def build(c,r,old=None,small=False):
    data=evidence(c,r)[0]
    prefix=DEVICES[c.names[0]]+"\n"
    errors=None
    if r==2 and old is not None:
        drafts=[]
        for expr in parse(old):
            try:
                p=fit((expr,),data[:12])
                e=residual(p,data)
                drafts.append((rmse(e[:12]),expr,p[0][1],e))
            except ERRORS: continue
        if drafts:
            _,expr,k,errors=min(drafts,key=lambda x:x[0])
            prefix+=f"Your earlier draft was ({expr}) with gain {k:.4f}. Inspect the residuals and improve the law if needed. The last 12 samples are new.\n"
        else: prefix+="The earlier response could not be fitted. New measurements are included.\n"
    return dict(key=c.key,messages=[dict(role="system",content=CLOSED if small else HEADER),
                                   dict(role="user",content=prefix+tab(data,errors)+"\nExpressions only.")])

def generate(study):
    r=2 if study.endswith("2") else 1
    past=None
    if r==2 and not study.startswith("fixed"):
        past=json.loads((ROOT/(study[:-1]+"1.json")).read_text())["answers"]
    rows=[build(c,r,past[c.key]["raw"] if past else None,study.startswith("fixed"))
          for s in SEEDS for c in schedule(s,"stream")]
    if study=="cold":
        rows=[]
        sys=HEADER.replace("The runtime fits ONE free scalar gain per candidate, including its sign.","No calibration is available. Include the estimated scale in newtons.").replace("up to three alternative expressions","just one expression").replace("from measurements","from the apparatus description alone")
        for n,description in enumerate(DEVICES.values()):
            rows.append(dict(key=str(n),messages=[dict(role="system",content=sys),dict(role="user",content=description+" Return one expression.")]))
    target=ROOT/"inputs"/(study+".json")
    target.write_text(json.dumps(rows,separators=(",",":")))
    return rows,target
