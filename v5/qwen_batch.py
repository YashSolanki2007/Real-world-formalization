"""Constrained one-token Qwen2.5 teacher annotation with streamed public weights.

The local preparation uses the official tokenizer. Hyak receives question IDs
and tokens only. The teacher choice is verified where the dataset is collected.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
from urllib.request import Request,urlopen

import numpy as np

from .artifacts import Artifacts
from .qwen import GRAMMAR
from .semantics import NTASK,choice_options,make,teacher_question

MODEL="Qwen/Qwen2.5-7B-Instruct"
REV="a09a35458c702b33eeacc393d103063234e8bc28"
PREFIX=f"https://huggingface.co/{MODEL}/resolve/{REV}"
DTYPES={"BF16":"bfloat16","F16":"float16","F32":"float32"}

def download(name):
    url=f"{PREFIX}/{name}?download=true&v5run={int(time.time())//3600}"
    return urlopen(Request(url,headers={"User-Agent":"V5-semantic-research/1.0"}),timeout=90)

def prepare(root,count):
    from tokenizers import Tokenizer
    root.mkdir(parents=True,exist_ok=True)
    tokfile=root/"tokenizer.json"
    if not tokfile.exists():
        with download("tokenizer.json") as response:
            tokfile.write_bytes(response.read())
    tok=Tokenizer.from_file(str(tokfile))
    options=[tok.encode(x,add_special_tokens=False).ids for x in "ABCD"]
    if any(len(x)!=1 for x in options): raise ValueError("Choice tokens must be atomic")
    letters=np.asarray(options,np.int32).ravel()
    prompts=[]
    records=[]
    sys_prompt=GRAMMAR.replace("Return the correct option\nletter for each numbered question. Output only a JSON array in input order.",
                "Return a single option letter.").replace(
                "Return the correct option\nletter for each numbered question. Output JSON with one key 'answers', a string of option letters in input order.",
                "Return a single option letter.")
    header=f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n"
    for i in range(count):
        rng=np.random.default_rng(7321117+i*73)
        task=i%NTASK
        prog,value=make(rng,task,compact=True)
        opts,answer=choice_options(rng,task,value)
        labels="\n".join(key+": "+", ".join(format(z,".6g") for z in nums)
                         for key,nums in zip("ABCD",opts))
        source=header+f"{teacher_question(task)}\n{prog.source}\n{labels}\nReply with one capital letter only.<|im_end|>\n<|im_start|>assistant\n"
        prompts.append(tok.encode(source,add_special_tokens=False).ids)
        records.append({"id":i,"task":task,"program":prog.source,"options":opts,"correct":answer,
                        "teacher_model":MODEL,"revision":REV,"format":"constrained_single_token"})
    width=max(map(len,prompts))
    rows=np.zeros((len(prompts),width),np.int32)
    lengths=np.asarray(list(map(len,prompts)),np.int32)
    for i,q in enumerate(prompts): rows[i,:len(q)]=q
    np.savez_compressed(root/"questions.npz",tokens=rows,length=lengths,num_options=np.asarray(
                        [len(r["options"]) for r in records],np.int32),letters=letters)
    (root/"questions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (root/"tokenizer.sha256").write_text(hashlib.sha256(tokfile.read_bytes()).hexdigest()+"\n")
    print(f"Tokenized {count} questions, max sequence length {width}")

def exact_read(response,size):
    buf=bytearray(size)
    view=memoryview(buf)
    ptr=0
    while ptr<size:
        n=response.readinto(view[ptr:min(ptr+2**22,size)])
        if not n: raise IOError("Truncated safetensors response")
        ptr+=n
    return buf

def weights(model_config,index,letters):
    import torch
    keys=index["weight_map"]
    shards=sorted(set(keys.values()))
    result={}
    checksums={}
    for name in shards:
        for attempt in range(2):
            try:
                with download(name) as stream:
                    digest=hashlib.sha256()
                    size=exact_read(stream,8); digest.update(size)
                    length=struct.unpack("<Q",size)[0]
                    if not 0<length<5*1024*1024: raise ValueError("Unexpected tensor header length")
                    header=exact_read(stream,length); digest.update(header)
                    entries=json.loads(header)
                    offset=0
                    for key,meta in sorted(((k,v) for k,v in entries.items() if k!="__metadata__"),
                                           key=lambda item:item[1]["data_offsets"][0]):
                        lo,hi=meta["data_offsets"]
                        if lo!=offset or keys.get(key)!=name or hi-lo>2**31:
                            raise ValueError("Invalid safetensors offset or index")
                        buf=exact_read(stream,hi-lo)
                        digest.update(buf)
                        arr=torch.frombuffer(buf,dtype=getattr(torch,DTYPES[meta["dtype"]])).reshape(meta["shape"])
                        if key=="lm_head.weight":
                            arr=arr[letters]
                        result[key]=arr.to("cuda",dtype=torch.bfloat16)
                        del arr,buf
                        offset=hi
                    checksums[name]=digest.hexdigest()
                break
            except (OSError,TimeoutError) as error:
                print(f"Weight download retry {name}: {error!r}",flush=True)
                if attempt: raise
        print(f"Loaded {name} as BF16 from official pinned release",flush=True)
    if set(result)!=set(keys): raise ValueError("Incomplete model state")
    if model_config["num_key_value_heads"]!=4: raise ValueError("Unexpected checkpoint layout")
    return result,checksums

def annotate(input_path,batch,count):
    import torch
    import torch.nn.functional as F

    wire=Artifacts(stream=sys.stdout.buffer)
    sys.stdout=sys.stderr
    start=time.perf_counter()
    with download("config.json") as item: cfg=json.load(item)
    with download("model.safetensors.index.json") as item: index=json.load(item)
    entries=np.load(input_path)
    tokens,length,options,letters=[entries[k] for k in ("tokens","length","num_options","letters")]
    tokens,length,options=tokens[:count],length[:count],options[:count]
    weights_now,hashes=weights(cfg,index,letters.tolist())
    heads,kv=cfg["num_attention_heads"],cfg["num_key_value_heads"]
    dim=cfg["hidden_size"]//heads
    inv=torch.pow(cfg["rope_theta"],-torch.arange(0,dim,2,device="cuda").float()/dim)
    def norm(x,w):
        xs=x.float()
        return (xs*torch.rsqrt(xs.square().mean(dim=-1,keepdim=True)+cfg["rms_norm_eps"])).to(x.dtype)*w
    def rotated(x,cos,sin):
        x1,x2=x.chunk(2,dim=-1)
        return x*cos+torch.cat((-x2,x1),dim=-1)*sin
    @torch.inference_mode()
    def forward(ids,sizes):
        x=F.embedding(ids,weights_now["model.embed_tokens.weight"])
        B,T,_=x.shape
        theta=torch.arange(T,device="cuda").float()[:,None]*inv[None]
        theta=torch.cat((theta,theta),-1)[None,None]
        cos,sin=theta.cos().bfloat16(),theta.sin().bfloat16()
        for i in range(cfg["num_hidden_layers"]):
            prefix=f"model.layers.{i}."
            take=lambda key:weights_now[prefix+key]
            h=norm(x,take("input_layernorm.weight"))
            def project(key,n):
                base=f"self_attn.{key}_proj"
                return F.linear(h,take(base+".weight"),take(base+".bias")).view(B,T,n,dim).transpose(1,2)
            q,k,v=project("q",heads),project("k",kv),project("v",kv)
            q,k=rotated(q,cos,sin),rotated(k,cos,sin)
            z=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
            x=x+F.linear(z.transpose(1,2).reshape(B,T,-1),take("self_attn.o_proj.weight"))
            h=norm(x,take("post_attention_layernorm.weight"))
            x=x+F.linear(F.silu(F.linear(h,take("mlp.gate_proj.weight")))*
                         F.linear(h,take("mlp.up_proj.weight")),take("mlp.down_proj.weight"))
        x=norm(x[torch.arange(B,device="cuda"),sizes-1],weights_now["model.norm.weight"])
        return F.linear(x,weights_now["lm_head.weight"]).float()
    sorted_indices=np.argsort(length,kind="stable")
    result=np.zeros(len(tokens),np.int32)
    for start_ix in range(0,len(tokens),batch):
        ids=sorted_indices[start_ix:start_ix+batch]
        shape=torch.from_numpy(length[ids]).to("cuda").long()
        inputs=torch.from_numpy(tokens[ids,:int(length[ids].max())]).to("cuda").long()
        scores=forward(inputs,shape)
        limits=torch.from_numpy(options[ids]).to("cuda")
        scores=scores.masked_fill(torch.arange(4,device="cuda")>=limits[:,None],-float("inf"))
        result[ids]=scores.argmax(dim=-1).cpu().numpy()
        done=start_ix+len(ids)
        if done//(8*batch) != start_ix//(8*batch) or done==len(tokens):
            print(f"Qwen completed {done}/{len(tokens)} prompts",flush=True)
    wire.json("qwen_hyak_choices.json",{"model":MODEL,"revision":REV,"precision":"BF16","choice_ids":letters.tolist(),
                 "device":torch.cuda.get_device_name(),"decoding":"constrained greedy one-token response",
                 "job":os.getenv("SLURM_JOB_ID"),"sha256_by_shard":hashes,
                 "prompt_count":len(tokens),"wall_seconds":time.perf_counter()-start,"choices":result.tolist()})

def verify(root,output):
    remote=json.loads((root/"qwen_hyak_choices.json").read_text())
    raw=[json.loads(x) for x in (root/"questions.jsonl").read_text().splitlines()]
    count=0
    with output.open("w") as stream:
        for record,chosen in zip(raw,remote["choices"]):
            answer=record["correct"]
            count+=int(chosen==answer)
            record.update({"teacher_choice":chosen,"verified":chosen==answer})
            stream.write(json.dumps(record)+"\n")
    picked={k:v for k,v in remote.items() if k!="choices"}
    picked["verified"]=count
    picked["attempted"]=remote["prompt_count"]
    picked["tokenizer_sha256"]=(root/"tokenizer.sha256").read_text().strip()
    (root/"qwen_hyak_verified.json").write_text(json.dumps(picked,indent=2)+"\n")
    print(f"{count} verified Qwen answers from {picked['attempted']} prompts")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","annotate","verify"))
    p.add_argument("path",type=Path)
    p.add_argument("--count",type=int,default=12000)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.mode=="prepare": prepare(a.path,a.count)
    if a.mode=="annotate": annotate(a.path,a.batch,a.count)
    if a.mode=="verify": verify(a.path,a.output)

if __name__=="__main__":
    main()
