"""Run a real sequence of conditional calls to a local 27B teacher."""
import json, time
from pathlib import Path
def main():
    import torch, vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from .online import sequential, ROOT
    path=Path("/gpfs/models/Qwen3.8-27B")
    assert "H200" in torch.cuda.get_device_name()
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    model=LLM(model=str(path),max_model_len=2048,gpu_memory_utilization=.84,
              max_num_seqs=48,enforce_eager=True,seed=30,limit_mm_per_prompt={"image":0,"video":0})
    def query(batch):
        p=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False) for m in batch]
        result=model.generate(p,SamplingParams(temperature=0,max_tokens=85),use_tqdm=False)
        return [dict(raw=o.outputs[0].text.strip(),input_tokens=len(o.prompt_token_ids),
                     generated_tokens=len(o.outputs[0].token_ids)) for o in result]
    for mode in ("teacher","hybrid"): sequential(mode,query)
    (ROOT/"online-config.json").write_text(json.dumps(dict(model=str(path),vllm=vllm.__version__,
                  gpu=torch.cuda.get_device_name(),thinking=False,max_tokens=85)))
if __name__=="__main__": main()
