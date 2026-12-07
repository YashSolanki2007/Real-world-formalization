"""Deterministic, balanced semantic programs, typed traces and frozen edits."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import time

import numpy as np

from .language import CODE,MAX_NODES,MAX_TOKENS,sample_record,syntax_signature

TASKS=("number","arithmetic","binding","function","composition","conditional","logic",
       "requirement","dependency","delegation","counterfactual","equivalence","complex")
LEVELS=(1,2,3,4,5,6,6,7,7,7,8,8,9)
SPLITS=("iid","numerical","operations","trees","composition","depth","length","bindings","condition",
        "counterfactual","equivalence")
SEEDS={"train":3928491,"gate":8123449,"test":5917823,"edits":11638297}
# Kept separate from ledgers and model inputs. Pad op/child indices with zero.
FIELDS=("ids","numbers","ops","child","literal","depth","scope","kind","values","rank","branch",
        "roots","answers","answer_kind","structure","task","level","hash","shape")
DTYPES=(np.uint8,np.float32,np.uint8,np.uint8,np.float32,np.uint8,np.uint8,np.uint8,np.float32,
        np.int16,np.int8,np.uint8,np.float32,np.uint8,np.uint8,np.uint8,np.uint8,"S16","S16")
GRAPH_FIELDS={"ops","child","literal","depth","scope","kind","values","rank","branch"}

def number(x):
    return f"({float(x):.5f})"

def diverse_example(rng,source,task):
    terminals=[number(x) for x in rng.uniform(-3.9,3.9,16)]
    slot=f"h{int(rng.integers(10000,9000000))}"
    helper=f"k{int(rng.integers(10000,9000000))}"
    scalar_forms=(
        lambda a,b:f"({a}+{b})",lambda a,b:f"({a}-{b})",
        lambda a,b:f"(0.5*{a}*{b})",lambda a,b:f"({a}/(abs({b})+1))",
        lambda a,b:f"max({a},{b})",lambda a,b:f"min({a},{b})",
        lambda a,b:f"(sin({a})+{b})",lambda a,b:f"({a} if {b}>0 else -({a}))",
    )

    def tree(depth):
        if depth==0 or rng.random()<.16:
            return terminals[int(rng.integers(len(terminals)))]
        op=scalar_forms[int(rng.integers(len(scalar_forms)))]
        return op(tree(depth-1),tree(int(rng.integers(depth))))

    expression=tree(int(rng.integers(1,5)))
    wires=int(rng.integers(4))
    declarations=[f"LET {slot} = {expression}"]
    if wires==2:
        declarations.append(f"DEFINE {helper}(u): u - 0.5*{slot}")
    if wires==3:
        second=helper+"b"
        declarations.extend((f"DEFINE {helper}(u): 0.5*u+{slot}",
                             f"DEFINE {second}(p,q): {helper}(p)-q"))
    out=[]
    for line in source.splitlines():
        label,_,value=line.partition(" ")
        if label not in ("QUERY","QUERY_EDIT","EXPECT"):
            out.append(line)
            continue
        out.extend(declarations)
        declarations=[]
        value=f"({value})"
        if task in (0,6,7,11):
            jitter=scalar_forms[int(rng.integers(6))](slot,terminals[-1])
            expr=(f"({value} and {jitter}>{terminals[-2]})" if wires%2
                  else f"({value} if {jitter}>0 else not {value})")
        elif wires==2:
            expr=f"{helper}({value})"
        elif wires==3:
            expr=f"{helper}b({value},{terminals[-1]})"
        else:
            expr=scalar_forms[int(rng.integers(len(scalar_forms)))](value,slot)
        out.append(f"{label} {expr}")
    return "\n".join(out)

def example(rng,task,split):
    names=iter("v"+str(int(k)) for k in rng.integers(10000,9500000,40))
    a,b,c,d,e,q,r=[number(z) for z in rng.uniform(-3.9,3.9,7)]
    if split=="numerical":
        a,b,c,d,e,q,r=[number(z) for z in rng.choice([-1.,1.],7)*rng.uniform(4.3,7.4,7)]
    f,g,h,x,y,z=(next(names) for _ in range(6))
    arithmetic=[
        f"{a}+{b}",f"{a}-{b}",f"{a}*{b}",f"{a}/(abs({b})+1)",
        f"abs({a}-{b})+{c}",f"min({a},{b})-{c}",f"max({a},{b})+{c}",
        f"clamp({a},-2,2)+{b}",f"sin({a})+{b}",f"cos({a})*{b}",f"sqrt(abs({a})+1)",
        f"square({a})-{b}"]
    body=[f"0.5*t+{a}",f"t-{a}",f"(t+{a})/2",f"abs(t)-{a}",f"max(t,{a})",
          f"sin(t)+{a}",f"t*{b}",f"clamp(t,-3,3)-{a}"][int(rng.integers(0,8))]
    basic=arithmetic[int(rng.integers(0,len(arithmetic)))]
    family=int(rng.integers(0,4))
    defs=[f"DEFINE {f}(t): {body}"]
    if family==1:
        defs=[f"DEFINE {f}(t,s): 0.5*t+s"]
        call=lambda arg:f"{f}({arg},{e})"
    elif family==2:
        defs=[f"DEFINE {f}(t,s,k): (t+s)-k"]
        call=lambda arg:f"{f}({arg},{e},{d})"
    else:
        call=lambda arg:f"{f}({arg})"
    outer=[f"DEFINE {g}(u): {call('u')}+0.5*u"]
    if split=="operations":
        basic=f"(({a}+{b})*({c}-{d})) / (abs({e})+1)"
    if split=="trees":
        basic=f"(min({a},{b})-max({c},{d}))*(abs({e})+1)"
    if split=="depth":
        basic=f"({a}+({b}-({c}+(0.5*({d}-(abs({e})+sin({q})))))))"
    if split=="bindings":
        basic=f"{a}+{b}"
    if split=="condition":
        basic=f"(({a} if {b}<{c} else {d}) if {e}>{q} else (abs({r}) if {b}>{d} else {a}))"
    if split=="composition":
        outer.extend((f"DEFINE {h}(u): {g}({call('u')})",))
    active=f"{h}({q})" if split=="composition" else f"{g}({q})"

    decl=[]
    if task==0:
        answer=f"{basic} < {r}" if split not in ("iid","numerical","length") else f"{a} > {b}"
    elif task==1:
        answer=basic
    elif task==2:
        decl=[f"LET {x} = {a}",f"LET {y} = {x} + {b}"]
        answer=f"{y}-{c}"
    elif task==3:
        decl=defs
        answer=call(q)
    elif task==4:
        decl=defs+outer
        answer=active
    elif task==5:
        decl=defs
        answer=f"{call(q)} if {a}>{b} else {c}"
        if split=="condition":
            answer=f"{call(q)} if ({a}>{b} and ({c}<{d} or {e}>{q})) else ({r} if {a}>{d} else {e})"
    elif task==6:
        answer=f"(({basic}) > {q}) {'and' if family%2 else 'or'} (not ({c}<={d}))"
        if split=="condition": answer=f"(({a}<{b}) if ({q}<{c} and {d}>{e}) else ({r}<{d}))"
    elif task==7:
        decl=["OBSERVE velocity",f"LET {x} = {a}",f"LET {y} = {b}",
              f"REQUIRE TRACK(velocity.x, {r}, .1)","PREDICT force.x, force.y"]
        answer=f"abs({x}-{y}) <= abs({r})"
    elif task==8:
        decl=[f"LET {x} = {a}",f"LET {y} = {b}",f"LET {z} = {c}",
              f"DEFINE {f}(t): t + {x} - {z}"]
        answer=f"{f}({y})-{z}"
    elif task==9:
        ax,other=("x","y") if family%2 else ("y","x")
        decl=["OBSERVE velocity",f"FIX force.{ax} = {a}",f"PREDICT force.{other}",
              f"PREFER MINIMIZE(abs(force.{ax}), .2)"]
        answer=f"force.{ax}+{b}"
    elif task==10:
        decl=defs+[f"LET {x} = {q}",f"LET {y} = {r}"]
        answer=call(x)
        if split=="counterfactual":
            decl+=outer
            answer=f"{g}({x})"
            return "\n".join(decl+[f"QUERY {answer}",f"QUERY_EDIT {g}({y})"])
        return "\n".join(decl+[f"QUERY {answer}",f"QUERY_EDIT {call(y)}"])
    elif task==11:
        decl=[f"LET {x} = {q}"]
        answer=f"2*{x}+{x}"
        other=f"3*{x}" if family%2 else f"3*{x}+{d}"
        if split=="equivalence": answer=f"(({a})+2)*{x} - ({a})*{x}"; other=f"2*{x}" if family%2 else f"{x}"
        return "\n".join(decl+[f"QUERY abs(({answer}) - ({other})) < 0.000001"])
    else:
        decl=defs+outer+[f"LET {x} = {active}",f"LET {y} = {r}+0.5*{x}"]
        answer=f"{y} if {x}>{d} else {call(c)}"
    # Controlled benchmark interventions modify a known structure in each task family.
    if split in ("operations","trees","depth") and task not in (0,1,6):
        temp=next(names)
        decl.append(f"LET {temp} = {basic}")
        answer=f"({answer})+(abs({temp}) if {r}>0 else {temp})" if task!=7 else f"({answer}) and ({temp} > {r})"
    if split=="bindings":
        binding=[next(names) for _ in range(5)]
        for name,arg in zip(binding,[a,c,d,e,r]):
            old=binding[binding.index(name)-1] if name!=binding[0] else b
            decl.append(f"LET {name} = 0.5*{old}+{arg}")
        answer=(f"({answer}) and ({binding[-1]} < {e})" if task in (0,6,7) else f"({answer})+{binding[-1]}")
    if split=="length":
        decl.extend(f"LET {next(names)} = {number(z)}" for z in rng.uniform(-3,3,10))
    if split=="condition" and task not in (0,1,5,6,7,10,11):
        answer=f"({answer}) if ({a}>{b} and ({c}<{d} or {e}>{q})) else ({r} if {a}>{d} else {e})"
    if split=="composition" and task not in (4,12):
        j,k,m=(next(names) for _ in range(3))
        decl.extend([f"DEFINE {j}(t): 0.5*t+{a}",f"DEFINE {k}(t): {j}(t)-{b}",f"DEFINE {m}(t): {k}({j}(t))+{c}"])
        answer=f"({answer}) and ({m}({q})>{r})" if task in (0,6,7) else f"({answer}) + {m}({q})"
    if split=="counterfactual" and task not in (0,6,7,11):
        return "\n".join(decl+[f"QUERY {answer}",f"QUERY_EDIT ({answer})+{e}"])
    if split=="equivalence" and task not in (0,6,7,10,11):
        return "\n".join(decl+[f"QUERY {answer}",f"EXPECT 2*({answer})-({answer})"])
    return "\n".join(decl+[f"QUERY {answer}"])

def pack_rows(records):
    tok_count=max(len(r[2]) for r in records)
    node_count=max(len(r[1].nodes) for r in records)
    n=len(records)
    shapes=((n,tok_count),(n,tok_count),(n,node_count),(n,node_count,3),
            (n,node_count),(n,node_count),(n,node_count),(n,node_count),
            (n,node_count),(n,node_count),(n,node_count),(n,2),(n,2),(n,2),(n,12),(n,),(n,),(n,),(n,))
    buffer={k:np.zeros(shape,dtype=d) for k,shape,d in zip(FIELDS,shapes,DTYPES)}
    buffer["rank"].fill(-1)
    buffer["branch"].fill(-1)
    for i,entry in enumerate(records):
        p,g,lex,value,rank,branch,order,task=entry
        nt=len(lex)
        nn=len(g.nodes)
        buffer["ids"][i,:nt],buffer["numbers"][i,:nt]=lex[:,0],lex[:,1]
        buffer["values"][i,:nn]=value
        buffer["rank"][i,:nn]=rank
        buffer["branch"][i,:nn]=branch
        for j,a in enumerate(g.nodes):
            buffer["ops"][i,j]=CODE[a.op]
            buffer["child"][i,j,:min(len(a.args),3)]=a.args[:3]
            # CALLs support at most three function arguments in the generated families.
            buffer["literal"][i,j]=a.literal
            buffer["depth"][i,j]=a.depth
            buffer["scope"][i,j]=a.scope
            buffer["kind"][i,j]=a.boolean
        buffer["roots"][i,:len(g.roots)]=g.roots
        buffer["answers"][i,:len(g.roots)]=value[list(g.roots)]
        buffer["answer_kind"][i,:len(g.roots)]=[g.nodes[j].boolean for j in g.roots]
        buffer["structure"][i]=g.features
        buffer["task"][i]=task
        buffer["level"][i]=LEVELS[task]
        label=hashlib.blake2b(lex.tobytes(),digest_size=16).digest()
        buffer["hash"][i]=label
        buffer["shape"][i]=bytes.fromhex(syntax_signature(g))
    return buffer

def _chunk(assignment):
    count,seed,split,retain=assignment
    rng=np.random.default_rng(seed)
    records=[]
    sources=[]
    rejected=Counter()
    measured=0.
    remaining=0
    while len(records)<count:
        task=(len(records)+seed)%len(TASKS)
        source=example(rng,task,"iid" if split=="diverse" else split)
        if split=="diverse" and rng.random()<.55:
            source=diverse_example(rng,source,task)
        start=time.perf_counter()
        try:
            row=sample_record(source)
        except (ValueError,ZeroDivisionError,OverflowError,KeyError) as error:
            signature=type(error).__name__+":"+str(error)[:60]
            rejected[signature]+=1
            remaining+=1
            if remaining>10000: raise RuntimeError(f"Generator stuck on {split} / {TASKS[task]}: {source}, {error}")
            continue
        measured+=time.perf_counter()-start
        remaining=0
        records.append((*row,task))
        if retain: sources.append(source)
    return pack_rows(records),sources,dict(rejected),measured

def _combine(output):
    widths={k:max(v[0][k].shape[1] for v in output) for k in ("ids","numbers",*GRAPH_FIELDS)}
    context={}
    for k in FIELDS:
        arrays=[r[0][k] for r in output]
        if k in widths:
            arrays=[np.pad(x,((0,0),(0,widths[k]-x.shape[1]),*([(0,0)] if x.ndim==3 else [])),
                      constant_values=(-1 if k in ("branch","rank") else 0)) for x in arrays]
        context[k]=np.concatenate(arrays)
    return context

def generate(count,seed,split="iid",workers=1,retain=False):
    clock=time.perf_counter()
    unit=3500
    jobs=[(min(unit,count-lo),seed+103219*i,split,retain) for i,lo in enumerate(range(0,count,unit))]
    if workers>1 and len(jobs)>1:
        # This pool starts before CUDA initialization in the trainer.
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork")) as pool:
            output=list(pool.map(_chunk,jobs))
    else:
        output=list(map(_chunk,jobs))
    records=_combine(output)
    rej=Counter()
    for x in output: rej.update(x[2])
    if split in ("iid","diverse") and not retain:
        _,idx=np.unique(records["hash"],return_index=True)
        if len(idx)!=len(records["hash"]):
            keep=np.sort(idx)
            records={k:v[keep] for k,v in records.items()}
            rej["identical canonical token/number record"]+=count-len(idx)
    detail={"seed":seed,"split":split,"candidate_valid_count":count,"accepted":len(records["ids"]),
            "rejected":dict(rej),"wall_seconds":time.perf_counter()-clock,
            "worker_interpreter_seconds":sum(x[3] for x in output),"generation_chunk":unit}
    return records,[s for x in output for s in x[1]],detail

def edit_examples(count,seed=SEEDS["edits"]):
    rng=np.random.default_rng(seed)
    before=[]
    after=[]
    types=[]
    for i in range(count):
        theme=i%6
        r=float(rng.uniform(.55,2.5))
        t=float(rng.uniform(.55,2.5))
        key=f"f{int(rng.integers(3000,400000))}"
        x=number(r)
        y=number(t)
        a=f"DEFINE {key}(t): 2*t+1\nQUERY {key}({x})"
        b=a.replace("2*t","3*t")
        if theme==1:
            a=f"QUERY {x}+{y}"
            b=f"DEFINE {key}(v,k): k*(v+{y})\nQUERY {key}({x},{y})"
        elif theme==2:
            a=f"LET inner = {x}\nQUERY {y}/inner"
            b=f"LET inner = {x}\nDEFINE stronger(v,k): k*v\nQUERY ({y}-stronger(inner,0.25))/inner"
        elif theme==3:
            a=f"OBSERVE velocity\nFIX force.x = {x}\nPREDICT force.y\nQUERY force.x * {y}"
            b=f"OBSERVE velocity\nFIX force.y = {x}\nPREDICT force.x\nQUERY force.y * {y}"
        elif theme==4:
            a=f"LET left = {x}\nLET right = {y}\nDEFINE {key}(z): 2*z+z\nQUERY {key}(left)+right"
            b=f"LET right = {y}\nLET left = {x}\nDEFINE equivalent(z): 3*z\nQUERY equivalent(left)+right"
        elif theme==5:
            a=f"DEFINE {key}(t): 2*t+1\nQUERY {key}({x})\nEXPECT {y}*2"
            b=a.replace("2*t","3*t")
        task=(3,3,8,9,11,10)[theme]
        before.append((*sample_record(a),task))
        after.append((*sample_record(b),task))
        types.append(("numerical","new_definition","dependency_change","delegation","equivalence","locality")[theme])
    return pack_rows(before),pack_rows(after),before,after,types

def signature_comparison(data,tests):
    full=set(data["hash"])
    shape=set(data["shape"])
    result={}
    for key,records in tests.items():
        result[key]={"rows":len(records["ids"]),"exact_overlap":sum(h in full for h in records["hash"]),
                     "ast_shape_overlap":sum(h in shape for h in records["shape"]),
                     "novel_ast_tokens":int(len(set(records["shape"])-shape))}
    return result
