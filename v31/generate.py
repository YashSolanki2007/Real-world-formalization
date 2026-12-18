"""Counterfactual generator. Same private sensor packet for each arm."""
import hashlib,json,sys,time
from pathlib import Path
from .world import ROOT, SEEDS, schedule, prefix, observe, explicit

def inputs(tag=""):
    out={c.key:(explicit if tag else observe)(prefix(c)[0]) for s in SEEDS for c in schedule(s) if c.phase!="locked"}
    path=ROOT/f"messages{tag}.json"
    path.write_text(json.dumps(out,separators=(",",":")))
    print(path,len(out),hashlib.sha256(path.read_bytes()).hexdigest())

def main(size,tag=""):
    import torch,vllm
    from transformers import AutoTokenizer
    path=Path("/gpfs/models")/{"4":"Qwen3.5-4B","27":"Qwen3.8-27B"}[size]
    assert "H200" in torch.cuda.get_device_name()
    source=ROOT/f"messages{tag}.json"
    messages=json.loads(source.read_text())
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    prompts=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False) for m in messages.values()]
    model=vllm.LLM(model=str(path),max_model_len=2560,gpu_memory_utilization=.83,
                max_num_seqs=96,enforce_eager=True,seed=31,limit_mm_per_prompt={"image":0,"video":0})
    begin=time.perf_counter()
    replies=model.generate(prompts,vllm.SamplingParams(temperature=0,max_tokens=120))
    answers={k:dict(raw=o.outputs[0].text.strip(),tokens=len(o.outputs[0].token_ids),
                 prompt=len(o.prompt_token_ids)) for k,o in zip(messages,replies)}
    assert len(answers)==len(messages)
    record=dict(answers=answers,seconds=time.perf_counter()-begin,model=str(path),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                vllm=vllm.__version__,inventory={f.name:f.stat().st_size for f in path.glob("*.safetensors")})
    dest=ROOT/f"qwen{size}{tag}.json"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(dest)
    print("saved",size,len(answers),record["seconds"])
if __name__=="__main__":
    if len(sys.argv)==1: inputs()
    elif sys.argv[1]=="explicit": inputs("-explicit")
    else: main(*sys.argv[1:])
