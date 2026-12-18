"""Local, resumable H200 sampling with token-level grammar enforcement."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

from lmformatenforcer import RegexParser
from lmformatenforcer.integrations.transformers import (build_token_enforcer_tokenizer_data,
                                                         build_transformers_prefix_allowed_tokens_fn)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

from v27.infer import model_hashes
from v28.study import read,write


def infer(weights,source,target,pin,batch_size):
    items=read(source)
    file_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    if target.is_file() and read(target)["requests_sha256"]==file_hash:
        return
    partial=target.with_suffix(".partial.json")
    prior=read(partial) if partial.exists() else {}
    answers=prior.get("answers",{}) if prior.get("requests_sha256")==file_hash else {}
    if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("The V28 job requires one H200.")
    before=model_hashes(weights)
    tokenizer=AutoTokenizer.from_pretrained(weights,local_files_only=True)
    tokenizer.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(weights,torch_dtype=torch.bfloat16,
                                               attn_implementation="sdpa",local_files_only=True).to("cuda").eval()
    model.requires_grad_(False)
    tokenizer_data=build_token_enforcer_tokenizer_data(tokenizer)
    jobs=defaultdict(list)
    for item in items:
        jobs[item["grammar"],item["seed"]].append(item)
    print(f"{target.name}: {len(items)} requests, {len(jobs)} grammar/seed groups",flush=True)
    for gi,((grammar,seed),requests) in enumerate(jobs.items()):
        parser=RegexParser(grammar) if grammar is not None else None
        for start in range(0,len(requests),batch_size):
            batch=requests[start:start+batch_size]
            if all(item["key"] in answers for item in batch):
                continue
            decode=(build_transformers_prefix_allowed_tokens_fn(tokenizer_data,parser) if parser is not None else None)
            prompts=[tokenizer.apply_chat_template(x["messages"],tokenize=False,add_generation_prompt=True) for x in batch]
            inputs=tokenizer(prompts,padding=True,return_tensors="pt").to("cuda")
            torch.manual_seed(seed+97*start)
            stamp=perf_counter()
            with torch.inference_mode():
                output=model.generate(**inputs,max_new_tokens=80,do_sample=True,temperature=.42,top_p=.88,
                                      top_k=None,pad_token_id=tokenizer.pad_token_id,
                                      prefix_allowed_tokens_fn=decode)
            torch.cuda.synchronize()
            elapsed=perf_counter()-stamp
            tails=output[:,inputs.input_ids.shape[1]:].cpu()
            decoded=tokenizer.batch_decode(tails,skip_special_tokens=True)
            lengths=inputs.attention_mask.sum(-1).cpu().tolist()
            for item,text,length,tokens in zip(batch,decoded,lengths,tails):
                answers[item["key"]]=dict(raw=text.strip(),latency_s=elapsed,batch=len(batch),seed=seed,
                    constrained=grammar is not None,input_tokens=length,
                    output_tokens=int((tokens!=tokenizer.pad_token_id).sum()))
        if gi%3==0 or gi==len(jobs)-1:
            write(partial,{"requests_sha256":file_hash,"answers":answers})
            print(f"{target.name}: {len(answers)}/{len(items)}",flush=True)
    after=model_hashes(weights)
    if before!=after:
        raise RuntimeError("Frozen checkpoint changed.")
    write(target,dict(requests_sha256=file_hash,answers=answers,hash_before=before,hash_after=after,
                      config=dict(pin=pin,parameters=sum(v.numel() for v in model.parameters()),
                                  torch=torch.__version__,transformers=transformers.__version__,
                                  grammar="lm-format-enforcer 0.11.3",temperature=.42,top_p=.88,dtype="bf16",
                                  gpu=torch.cuda.get_device_name(),gpu_peak_bytes=torch.cuda.max_memory_allocated())))
    partial.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--batch",type=int,default=24)
    args=parser.parse_args()
    infer(args.weights,args.source,args.out,args.pin,args.batch)
