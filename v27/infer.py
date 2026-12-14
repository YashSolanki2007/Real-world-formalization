"""Batched, resumable greedy inference on the pinned H200 checkpoints."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers


def model_hashes(folder):
    files=sorted(p for p in folder.iterdir() if p.is_file() and p.suffix in (".safetensors",".json",".txt"))
    result={}
    for item in files:
        with item.open("rb") as handle:
            result[item.name]=file_digest(handle,"sha256").hexdigest()
    return result


def encode_reply(raw):
    try:
        if raw.strip().startswith("```") and raw.strip().endswith("```"):
            raw="\n".join(raw.strip().splitlines()[1:-1])
        def finite(value):
            number=float(value)
            if not math.isfinite(number):
                raise ValueError(value)
            return number
        ans=json.loads(raw,parse_constant=finite,parse_float=finite)
        return ans if isinstance(ans,dict) else None
    except (ValueError,TypeError,OverflowError):
        return None


def write(target,value):
    stage=target.with_suffix(".tmp.json")
    stage.write_text(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n")
    stage.replace(target)


def run(model_path,pin,source,target,batch_size=24,max_tokens=80):
    data=json.loads(source.read_text())
    digest=sha256(source.read_bytes()).hexdigest()
    upto=target.with_suffix(".partial.json")
    if target.exists():
        current=json.loads(target.read_text())
        if current["input_sha256"]==digest:
            return
    cache={}
    if upto.exists():
        partial=json.loads(upto.read_text())
        if partial.get("input_sha256")==digest:
            cache=partial["answers"]
    if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("V27 expects one H200.")
    start=perf_counter()
    before=model_hashes(model_path)
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    tokenizer.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.bfloat16,
                                              local_files_only=True,attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    count=sum(x.numel() for x in model.parameters())
    outstanding=[x for x in data if x["key"] not in cache]
    for index in range(0,len(outstanding),batch_size):
        batch=outstanding[index:index+batch_size]
        messages=[tokenizer.apply_chat_template(x["messages"],tokenize=False,add_generation_prompt=True) for x in batch]
        pack=tokenizer(messages,padding=True,return_tensors="pt").to("cuda")
        tick=perf_counter()
        with torch.inference_mode():
            ids=model.generate(**pack,do_sample=False,temperature=None,top_p=None,top_k=None,
                               max_new_tokens=max_tokens,pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        elapsed=perf_counter()-tick
        out=ids[:,pack.input_ids.shape[1]:].cpu()
        tokens=pack.attention_mask.sum(-1).cpu().tolist()
        generated=tokenizer.batch_decode(out,skip_special_tokens=True)
        for item,raw,n,i in zip(batch,generated,tokens,out):
            cache[item["key"]]=dict(raw=raw,reply=encode_reply(raw),input_tokens=n,
                                   generated_tokens=int((i!=tokenizer.pad_token_id).sum()),
                                   latency_s=elapsed,batch=len(batch))
        if index%(batch_size*4)==0:
            write(upto,{"input_sha256":digest,"answers":cache})
            print(f"{target.name} {len(cache)}/{len(data)} in {elapsed:.2f}s per latest batch",flush=True)
    after=model_hashes(model_path)
    if before!=after:
        raise RuntimeError("Frozen model changed.")
    write(target,dict(config=dict(pin=pin,parameters=count,dtype="bfloat16",decoding="greedy",batch=batch_size,
                                 max_tokens=max_tokens,torch=torch.__version__,transformers=transformers.__version__,
                                 device=torch.cuda.get_device_name()),
                      input_sha256=digest,hash_before=before,hash_after=after,
                      wall_seconds=perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                      answers=cache))
    upto.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pin",required=True)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--max-tokens",type=int,default=80)
    args=p.parse_args()
    run(args.weights,args.pin,args.source,args.out,args.batch,args.max_tokens)


if __name__=="__main__":
    main()
