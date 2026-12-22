"""Offline batched language-model proposals from anonymized calibration evidence."""

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path("results/v35")


def main(size, tag=""):
    import torch
    import vllm
    from transformers import AutoTokenizer

    path = Path("/gpfs/models") / {"4": "Qwen3.5-4B", "27": "Qwen3.8-27B"}[size]
    assert "H200" in torch.cuda.get_device_name()
    source = ROOT / f"messages{tag}.json"
    messages = json.loads(source.read_text())
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    prompts = [
        tok.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for m in messages.values()
    ]
    model = vllm.LLM(
        model=str(path),
        max_model_len=2560,
        gpu_memory_utilization=0.83,
        max_num_seqs=96,
        enforce_eager=True,
        seed=34,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    begin = time.perf_counter()
    replies = model.generate(
        prompts, vllm.SamplingParams(temperature=0, max_tokens=140)
    )
    answers = {
        k: dict(
            raw=o.outputs[0].text.strip(),
            tokens=len(o.outputs[0].token_ids),
            prompt=len(o.prompt_token_ids),
        )
        for k, o in zip(messages, replies)
    }
    assert len(answers) == len(messages)
    record = dict(
        answers=answers,
        seconds=time.perf_counter() - begin,
        model=str(path),
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(),
        vllm=vllm.__version__,
        inventory={f.name: f.stat().st_size for f in path.glob("*.safetensors")},
    )
    dest = ROOT / f"qwen{size}{tag}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(dest)
    print("saved", size, len(answers), record["seconds"])


if __name__ == "__main__":
    main(*sys.argv[1:])
