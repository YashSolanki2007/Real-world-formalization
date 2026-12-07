"""Verified structured-response distillation via the existing local Qwen runtime."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen

import numpy as np

from .semantics import NTASK,choice_options,make,teacher_question

GRAMMAR="""Statements are evaluated in order. DEFINE f(x): expression defines a pure
lexically scoped function. LET and PARAMETER bind variables. OBSERVE declares
physical state. FORCE has x and y coordinates. FIX assigns an action coordinate;
PREDICT delegates one. REQUIRE is mandatory; PREFER is a soft objective.
TRACK(expr,target,tolerance) compares a scalar expression with a target. DESCRIBE
states a physical relation. QUERY, QUERY_EDIT and EXPECT mark expressions for
evaluation or comparison. Arithmetic and Boolean infix operators follow Python.
abs, sign, square, sqrt, sin, cos, norm, min, max, clamp, vec and dot have their
standard mathematical meanings. IF is written 'x if predicate else y'. For
example, DEFINE f(t): 2*t+1 followed by QUERY f(3) has answer 7. A consistent
identifier rename changes no mathematical result. Return the correct option
letter for each numbered question. Output JSON with one key 'answers', a string of option letters in input order."""

def request(route,content):
    req=Request("http://127.0.0.1:11434/api/"+route,
                data=json.dumps(content).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=600) as reply:
        return json.load(reply)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path); p.add_argument("--model",default="qwen3:8b")
    p.add_argument("--target",type=int,default=5000)
    p.add_argument("--limit",type=int,default=7000)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--status-every",type=int,default=4)
    a=p.parse_args()
    root=a.output
    root.mkdir(parents=True,exist_ok=True)
    log=root/"qwen_examples.jsonl"
    existing=[json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    accepted=sum(x["verified"] for x in existing)
    total=len(existing)
    setup=request("show",{"model":a.model})
    env={"model":a.model,"runtime":"Ollama local API","details":setup.get("details"),
         "model_info":setup.get("model_info"),"generation":{"temperature":0,"think":False,
         "num_ctx":4096,"num_predict":96,"format":"JSON object with a packed answer string"},
         "full_dsl_prompt":GRAMMAR,"strategy":"verify each Qwen-selected answer against interpreter",
         "target":a.target,"limit":a.limit}
    with urlopen("http://127.0.0.1:11434/api/tags",timeout=10) as response:
        available=json.load(response)["models"]
    env["local_model_digest"]=next(x.get("digest") for x in available if x["name"]==a.model)
    env["tokenizer"]=setup.get("model_info",{}).get("tokenizer.ggml.model","GGUF-bundled")
    start=time.perf_counter()
    configs=root/"configs"
    configs.mkdir(exist_ok=True)
    elapsed=0.
    meta=configs/"qwen.json"
    if meta.exists(): elapsed=json.loads(meta.read_text()).get("wall_seconds",0.)
    while accepted<a.target and total<a.limit:
        batch=min(a.batch,a.limit-total)
        examples=[]
        messages=[]
        for j in range(batch):
            rng=np.random.default_rng(849019+37*(total+j))
            task=(total+j)%NTASK
            program,out=make(rng,task,compact=True)
            options,correct=choice_options(rng,task,out)
            letters="ABCD"[:len(options)]
            options_text=" ".join(f"{key}={','.join(format(v,'.6g') for v in val)}" for key,val in zip(letters,options))
            examples.append({"id":total+j,"task":task,"program":program.source,"options":options,"correct":correct})
            messages.append(f"{j+1}. {teacher_question(task)}\n{program.source}\n{options_text}")
        response=request("generate",{"model":a.model,"system":GRAMMAR,"prompt":"\n\n".join(messages),
                         "stream":False,"think":False,"keep_alive":"10m",
                          "format":{"type":"object","properties":{"answers":{"type":"string",
                                      "pattern":"^[ABCD]{"+str(batch)+"}$"}},
                                   "required":["answers"],"additionalProperties":False},
                         "options":{"temperature":0,"seed":48911,"num_ctx":4096,"num_predict":96}})
        try: answers=list(json.loads(response["response"])["answers"])
        except (json.JSONDecodeError,KeyError,TypeError): answers=[]
        if len(answers)!=batch:
            print(f"invalid-batch output={response.get('response','')[:100]!r}",flush=True)
            answers=[""]*batch
        with log.open("a") as stream:
            for e,answer in zip(examples,answers):
                val="ABCD".find(answer) if isinstance(answer,str) and len(answer)==1 else -1
                e.update({"teacher_choice":val,"verified":val==e["correct"],"format":"packed_json"})
                stream.write(json.dumps(e)+"\n")
                accepted+=e["verified"]
        total+=batch
        progress={**env,"attempted":total,"verified":accepted,"acceptance_rate":accepted/total,
                  "wall_seconds":elapsed+time.perf_counter()-start}
        tmp=meta.with_suffix(".new")
        tmp.write_text(json.dumps(progress,indent=2)+"\n")
        tmp.replace(meta)
        if (total//batch)%a.status_every==0 or total==batch or total==a.limit:
            print(f"Qwen attempted={total} verified={accepted} seconds={progress['wall_seconds']:.1f}",flush=True)

if __name__=="__main__":
    main()
