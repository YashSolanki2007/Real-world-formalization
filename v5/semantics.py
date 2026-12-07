"""Interpreter supervision with structure-disjoint semantic benchmarks."""
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .dsl import pack, parse, tokens

TASKS=("arithmetic","logic","binding","nested","composition","dependency",
       "delegation","priority","counterfactual","equivalence","inequality","target","conditional")
NTASK=len(TASKS)
BOOLEAN={1,5,6,7,9,10}
PILOT_SEMANTIC_SEED=70907

def make(rng,task,heldout=False,compact=False):
    a,b,c,q,r=(int(z) for z in rng.integers(-4,5,5))
    f,g,k,x,y=(f"p{j}" for j in rng.choice(100_000,5,replace=False))
    if compact: f,g,k,x,y="f","g","k","x","y"
    b=b or 1
    if heldout:
        base=f"DEFINE {f}(z): clamp(abs(z + {a}) - {b}, -8, 12)"
        nest=f"DEFINE {g}(z): {f}(z * {c or 1}) + {f}(z - {r})"
    else:
        form=int(rng.integers(0,9))
        body=(f"{a} * z + {b}",f"abs(z - {a}) + {b}",f"square(z + {a}) - {b}",
              f"max(z, {a}) + {b}",f"sqrt(square(z)) + {b}",f"sin(z) * {b} + {a}",
              f"cos(z - {a}) * {b}",f"(z + {a}) / {b}",f"clamp(z, -4, 4) + {a}")[form]
        base=f"DEFINE {f}(z): {body}"
        nest=f"DEFINE {g}(z): {f}(z) + {c} * z"
    if task==0: source=f"{base}\nQUERY {f}({q})"
    elif task==1: source=f"{base}\nQUERY ({f}({q}) > {b}) and (not ({r} > {c}))" if heldout else f"{base}\nQUERY ({f}({q}) > {b}) or ({r} > {c})"
    elif task==2: source=f"LET {x} = {a}\nLET {y} = {b}\nDEFINE {f}({x}): {x} * {y}\nQUERY {f}({q})"
    elif task==3: source=f"{base}\n{nest}\nLET {k} = {g}({r})\nQUERY {k} + {q}"
    elif task==4: source=f"{base}\n{nest}\nQUERY {g}({q})"
    elif task==5:
        source=f"LET {x} = {a}\nLET {y} = {b}\n{base}\nQUERY {f}({x if q>0 else y})\nEXPECT {x}"
    elif task==6:
        ax,other=("x","y") if q>0 else ("y","x")
        source=f"OBSERVE velocity\nFIX force.{ax} = {a}\nPREDICT force.{other}\nQUERY force.x"
    elif task==7:
        first,second=("REQUIRE","PREFER") if q>0 else ("PREFER","REQUIRE")
        source=f"OBSERVE velocity\n{first} TRACK(velocity.x, {a})\n{second} TRACK(velocity.y, {b})\nQUERY velocity.x"
    elif task==8:
        definition=nest+"\n" if heldout else ""
        fn=g if heldout else f
        source=f"{base}\n{definition}QUERY {fn}({q})\nQUERY_EDIT {fn}({r})"
    elif task==9:
        term=f"({q}+{a}) * ({r}+{b})"
        alternate=f"{r}*({q}+{a}) + {b}*({q}+{a})" if heldout else f"({r}+{b}) * ({q}+{a})"
        if c>0: alternate+=f" + {c}"
        source=f"QUERY {term}\nEXPECT {alternate}"
    elif task==10: source=f"{base}\nQUERY abs({f}({q}) - {r}) <= {abs(a)}"
    elif task==11:
        source=f"OBSERVE velocity\n{base}\nREQUIRE TRACK({f}(velocity.x), {q}, .1)\nQUERY {f}({r}) - {q}"
    else: source=f"{base}\nQUERY {f}({q}) if {q}>{b} else " + (f"{f}({r})" if heldout else f"{a}")
    p=parse(source)
    inputs={"velocity":[r,0],"force":[0,0]}
    query=p.values("QUERY",inputs)[0][1][0]
    if task==5:
        q_ast=next(s.trees[0] for s in p.statements if s.kind=="QUERY")
        import ast
        y_ast=next(s.trees[0] for s in p.statements if s.kind=="EXPECT")
        name=y_ast.id
        seen={n.id for n in ast.walk(q_ast) if isinstance(n,ast.Name)}
        vals=[float(name in seen)]
    elif task==6: vals=[float(any(s.name=="force.x" for s in p.statements if s.kind=="FIX"))]
    elif task==7: vals=[float(any("x"==s.trees[0].attr for s in p.statements if s.kind=="REQUIRE"))]
    elif task==8: vals=[float(query),float(p.values("QUERY_EDIT",inputs)[0][1][0])]
    elif task==9: vals=[float(abs(query-p.values("EXPECT",inputs)[0][1][0])<1e-6)]
    else: vals=[float(query)]
    return p,vals

def encoded(values,task):
    out=np.zeros(2,np.float32)
    mask=np.zeros(2,np.float32)
    mask[:len(values)]=1
    out[:len(values)]=2*np.asarray(values)-1 if task in BOOLEAN else np.arcsinh(np.asarray(values)*.25)
    return out,mask

def _chunk(args):
    seed,count,heldout=args
    rng=np.random.default_rng(seed)
    sequences=[]
    task_list=[]
    values=[]
    masks=[]
    for i in range(count):
        task=(i+seed)%NTASK
        program,target=make(rng,task,heldout)
        sequences.append(tokens(program))
        y,m=encoded(target,task)
        values.append(y); masks.append(m); task_list.append(task)
    ids,number=pack(sequences)
    return ids,number,np.asarray(task_list,np.int16),np.asarray(values),np.asarray(masks)

def generate(count,seed,workers=1,heldout=False):
    start=time.perf_counter()
    if workers>1:
        parts=[(seed+31013*i,count//workers+(i<count%workers),heldout) for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            output=list(pool.map(_chunk,parts))
        max_len=max(x[0].shape[1] for x in output)
        arrays=tuple(np.concatenate([np.pad(x[i],((0,0),(0,max_len-x[i].shape[1])))
                       if i<2 else x[i] for x in output]) for i in range(5))
    else:
        arrays=_chunk((seed,count,heldout))
    return arrays,time.perf_counter()-start

def teacher_question(task):
    return ("Evaluate QUERY.","Evaluate QUERY as true=1/false=0.","Evaluate QUERY with lexical binding.",
     "Evaluate QUERY.","Evaluate QUERY.","Does QUERY directly depend on the variable in EXPECT? Use 1 or 0.",
     "Is force.x FIXed? Use 1 or 0.","Is the x objective REQUIREd? Use 1 or 0.",
     "Evaluate both QUERY and QUERY_EDIT in that order.","Do QUERY and EXPECT return the same value? Use 1 or 0.",
     "Evaluate QUERY as true=1/false=0.","Evaluate QUERY.","Evaluate QUERY with the conditional expression.")[task]

def choice_options(rng,task,target):
    truth=np.array(target)
    if task in BOOLEAN:
        options=[(0.,),(1.,)]
        return options,int(truth[0])
    options=[tuple(truth)]
    for d in (-2.,-1.,1.):
        other=truth.copy()
        other[0]+=d
        if len(other)>1: other[1]-=d/2
        options.append(tuple(other))
    order=rng.permutation(4)
    return [options[i] for i in order],int(np.where(order==0)[0][0])

def from_teacher(path,limit):
    import json
    sequences,tasks,ys,ms=[],[],[],[]
    with open(path) as handle:
        for line in handle:
            row=json.loads(line)
            if not row["verified"]: continue
            p=parse(row["program"])
            target=row["options"][row["teacher_choice"]]
            y,m=encoded(target,row["task"])
            sequences.append(tokens(p)); tasks.append(row["task"]); ys.append(y); ms.append(m)
            if len(tasks)==limit: break
    if not tasks: return None
    ids,num=pack(sequences)
    return ids,num,np.asarray(tasks,np.int16),np.asarray(ys),np.asarray(ms)
