"""Diagnostic-only comparison with pinned Qwen2.5-7B-Instruct."""
import argparse
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from v5 import qwen_batch
from v5.artifacts import Artifacts
from .data import SEEDS,SPLITS,TASKS,generate
from .language import compile_program,trace,sample_record

MODEL,REV=qwen_batch.MODEL,qwen_batch.REV

FORMAL="""V5.1 is an ordered, typed scalar program language. DEFINE f(x): expr
creates a pure function with lexical binding; calls evaluate the arguments in
order, enter the function with bound parameters, and return its expression
value. LET/parameter bindings are immutable. FIX assigns an action variable
force.x or force.y; PREDICT delegates that coordinate. REQUIRE TRACK records
a mandatory declaration, and PREFER a soft declaration. OBSERVE declares
position, velocity and time. QUERY, QUERY_EDIT and EXPECT are result expressions.
Arithmetic + - * and / use real numbers; unary negation, comparisons,
and/or/not, and the Python ternary if/else have standard deterministic meaning.
Supported functions are abs, sign, square, sqrt, min, max, clamp, sin, and cos.
Angles use radians. Both arguments to a function call are evaluated left to
right. Logical and/or short-circuit. A conditional selects exactly one branch.
For trace numbering start at one. The trace visits each required literal,
reference and mathematical operation in depth-first order. The first needed
binding records its assigned value, semantically identical reused bindings
are read from the existing scope, and each lexical function call has CALL,
BIND, and RETURN events. The query's last event is ANSWER."""
EXAMPLES="""Worked examples.
DEFINE f(x): 2*x+1
DEFINE g(x): f(x)+x
QUERY g(3)
f's bound x is 3, multiplication gives 6, addition gives 7. g adds 3 and returns 10.
LET x = 4
QUERY x - 2 if x > 1 else 0
The predicate x > 1 is true, so evaluate x - 2 and answer 2. The else branch is inactive.
"""

def opts(rng,value,boolean):
    if boolean: return [(0.,),(1.,)],int(value==1)
    options=[value,value+.6,value-1.,value+1.5]
    order=rng.permutation(4)
    return [(options[k],) for k in order],int(np.flatnonzero(order==0)[0])

def prepare(source,out,per_split):
    from tokenizers import Tokenizer
    out.mkdir(parents=True,exist_ok=True)
    tokenizer=Tokenizer.from_file(str(source))
    letter=np.asarray([tokenizer.encode(x,add_special_tokens=False).ids[0] for x in "ABCD"],np.int32)
    records=[]
    seqs=[]
    for i,split in enumerate(SPLITS):
        _,texts,_=generate(per_split,SEEDS["test"]+i*31217,split,retain=True)
        for j,code in enumerate(texts):
            rng=np.random.default_rng(556211+i*1207+j)
            _,g,_,values,ranks,branches,order=sample_record(code)
            eligible=[x for x in order if g.nodes[x].op in ("BIND","RETURN","ADD","MUL","SUB","IF","DIV")]
            match=eligible[len(eligible)//2] if eligible else order[max(0,len(order)-2)]
            node=g.nodes[match]
            if node.op in ("BIND","RETURN") and len([1 for k in order if g.nodes[k].op==node.op and
                                                     g.nodes[k].name==node.name])==1:
                what=f"What value is produced by the {node.op} event for {node.name}?"
            else:
                pos=[k for k in order if g.nodes[k].op==node.op]
                what=f"What value is produced by the {pos.index(match)+1}. {node.op} event, in execution order?"
            shots=[("answer","What exact value is produced by the first QUERY?",g.roots[0]),
                   ("trace",what,match)]
            for sample,q,z in shots:
                candidates,correct=opts(rng,float(values[z]),g.nodes[z].boolean)
                options="\n".join(f"{c}: {v[0]:.7g}" for c,v in zip("ABCD",candidates))
                id_base=f"{split}-{j}-{sample}"
                for fewshot in (False,True):
                    system=FORMAL+"\n"+(EXAMPLES if fewshot else "")
                    prompt=(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{code}\n"
                            f"{q}\n{options}\nReturn one capital option letter only.<|im_end|>\n<|im_start|>assistant\n")
                    seq=tokenizer.encode(prompt,add_special_tokens=False).ids
                    records.append({"id":id_base,"fewshot":fewshot,"sample":sample,"split":split,"i":j,
                       "task":TASKS[(j+SEEDS["test"]+i*31217)%len(TASKS)],"depth":max(n.depth for n in g.nodes),
                       "operation":g.nodes[z].op,"correct_index":correct,"options":candidates,"prompt_tokens":len(seq)})
                    seqs.append(seq)
    lens=np.array([len(v) for v in seqs],np.int32)
    ids=np.zeros((len(lens),max(lens)),np.int32)
    for i,t in enumerate(seqs): ids[i,:len(t)]=t
    np.savez_compressed(out/"questions.npz",tokens=ids,length=lens,num_options=np.array(
        [len(x["options"]) for x in records],np.int32),letters=letter)
    doc={"model":MODEL,"revision":REV,"teacher_tokenizer_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
         "specification":FORMAL,"worked_examples":EXAMPLES,"mcq_prompts":len(records),"per_split":per_split}
    (out/"questions.json").write_text(json.dumps(records))
    (out/"teacher_setup.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(f"{len(records)} Qwen diagnostic prompts, {max(lens)} tokens max.")

def verify(out):
    rows=json.loads((out/"questions.json").read_text())
    teacher=json.loads((out/"qwen_hyak_choices.json").read_text())
    setup=json.loads((out/"teacher_setup.json").read_text())
    if len(rows)!=len(teacher["choices"]):
        raise ValueError("Incomplete teacher match")
    for x,o in zip(rows,teacher["choices"]):
        x.update({"prediction":o,"correct":int(o==x["correct_index"])})
    (out/"qwen_teacher_raw.json").write_text(json.dumps({"setup":setup,
         "execution":{k:v for k,v in teacher.items() if k!="choices"},"records":rows},indent=2)+"\n")
    print(f"Verified {len(rows)} teacher answers from {teacher['model']} revision {teacher['revision']}.")

def annotate(input_file,batch,count):
    import torch

    wire=Artifacts(stream=sys.stdout.buffer)
    started=time.perf_counter()
    original=qwen_batch.weights
    timings={}

    def timed_weights(config,index,letters):
        init_start=time.perf_counter()
        result=original(config,index,letters)
        torch.cuda.synchronize()
        timings["setup_seconds"]=init_start-started
        timings["weight_download_and_hydration_seconds"]=time.perf_counter()-init_start
        return result

    qwen_batch.weights=timed_weights
    try:
        qwen_batch.annotate(input_file,batch,count)
    finally:
        qwen_batch.weights=original
    total=time.perf_counter()-started
    timings["inference_and_decode_wall_seconds"]=total-sum(timings.values())
    wire.json("teacher_timing.json",{"job":os.getenv("SLURM_JOB_ID"),"prompt_count":count,
                                    "wall_seconds":total,**timings})

def compare_timing(out):
    old=json.loads((out/"qwen_hyak_choices.json").read_text())
    new=json.loads((out/"timed/qwen_hyak_choices.json").read_text())
    timing=json.loads((out/"timed/teacher_timing.json").read_text())
    if (new["prompt_count"]!=old["prompt_count"] or new["sha256_by_shard"]!=old["sha256_by_shard"]
            or len(new["choices"])!=len(old["choices"])):
        raise ValueError("Timed repeat used different prompts or weights")
    timing["verified_choice_agreement"]=sum(a==b for a,b in zip(old["choices"],new["choices"]))/len(old["choices"])
    Artifacts(out).json("teacher_timing.json",timing)
    print(json.dumps(timing),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","annotate","verify","compare-timing"))
    p.add_argument("--out",type=Path)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--count",type=int,default=52)
    p.add_argument("--batch",type=int,default=64)
    args=p.parse_args()
    if args.mode=="prepare": prepare(args.tokenizer,args.out,args.count)
    if args.mode=="verify": verify(args.out)
    if args.mode=="annotate": annotate(BytesIO(sys.stdin.buffer.read()),args.batch,args.count)
    if args.mode=="compare-timing": compare_timing(args.out)

if __name__=="__main__":
    main()
