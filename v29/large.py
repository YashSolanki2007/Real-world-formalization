"""Hyak-only inference with the shared open-weight model and no network service."""
import hashlib,json,time,sys
from pathlib import Path

def main():
    import torch, vllm
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    path=Path("/gpfs/models/Qwen3.8-27B")
    assert "H200" in torch.cuda.get_device_name()
    def inventory():
        return {p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in path.glob("*.safetensors")}
    start=inventory()
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    model=LLM(model=str(path),max_model_len=2048,gpu_memory_utilization=.88,
              max_num_seqs=96,enforce_eager=True,seed=29,limit_mm_per_prompt={"image":0,"video":0})
    for study in sys.argv[1:]:
        src=Path(f"inputs/{study}.json")
        out=Path(f"results/large-{study}.json")
        digest=hashlib.sha256(src.read_bytes()).hexdigest()
        if out.exists() and json.loads(out.read_text())["input_sha256"]==digest: continue
        rows=json.loads(src.read_text())
        prompts=[tok.apply_chat_template(r["messages"],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in rows]
        print(study,len(rows),flush=True)
        begin=time.perf_counter()
        responses=model.generate(prompts,SamplingParams(temperature=0,max_tokens=14),use_tqdm=False)
        answers={r["key"]:dict(raw=o.outputs[0].text.strip(),input_tokens=len(o.prompt_token_ids),generated_tokens=len(o.outputs[0].token_ids)) for r,o in zip(rows,responses)}
        assert start==inventory() and len(answers)==len(rows)
        out.write_text(json.dumps(dict(config=dict(model=str(path),device=torch.cuda.get_device_name(),vllm=vllm.__version__,
            thinking=False,greedy=True,inventory=start,config_sha256=hashlib.sha256((path/"config.json").read_bytes()).hexdigest()),
            input_sha256=digest,wall_seconds=time.perf_counter()-begin,answers=answers),separators=(",",":")))
        print("Saved",out,time.perf_counter()-begin,flush=True)
if __name__=="__main__": main()
