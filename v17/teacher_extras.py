"""Small Qwen token-alignment and verified paraphrase pilots."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

from v5.artifacts import Artifacts
from .data import MAX_TOKENS, TOK_PATTERN, tokens

NUM = r"(?:\d+(?:\.\d+)?)"
MASS = re.compile(rf"(?:the (?:sliding )?block (?:has a mass of|has mass|weighs)|its mass is)\s+({NUM})\s+(?:kg|kilograms?)\.?", re.I)
MU = re.compile(rf"(?:(?:the )?(?:coefficient of kinetic friction|kinetic friction coefficient) is|kinetic friction has a coefficient of|kinetic friction (?:follows the relation|is applied|acts) with a coefficient of)\s+({NUM})\.?", re.I)
OPPOSE = re.compile(r"(?:kinetic )?friction opposes (?:the direction of )?(?:the block's )?(?:motion|travel)\.?", re.I)


def verified(text, mass, mu):
    clauses = [value.strip() for value in re.split(r"(?<=\.)\s+|\n+", text.strip()) if value.strip()]
    values = {}
    for clause in clauses:
        for regex, name in ((MASS, "mass"), (MU, "mu")):
            m = regex.fullmatch(clause)
            if m:
                if name in values:
                    return False
                values[name] = float(m.group(1))
                break
        else:
            if not OPPOSE.fullmatch(clause):
                return False
    return set(values) == {"mass", "mu"} and abs(values["mass"]-mass)<1e-6 and abs(values["mu"]-mu)<1e-6


def aligned_hidden(model, tokenizer, strings, device):
    model_tokens = tokenizer(strings, padding=True, return_offsets_mapping=True, return_tensors="pt")
    spans = model_tokens.pop("offset_mapping").numpy()
    model_tokens = model_tokens.to(device)
    states = model.model(**model_tokens, output_hidden_states=True, use_cache=False).hidden_states[-1].float()
    rng = torch.Generator(device=device).manual_seed(1725)
    rank = torch.randn(states.shape[-1], 128, device=device, generator=rng) / states.shape[-1]**.5
    projected = torch.nn.functional.layer_norm(states @ rank, (128,)).half().cpu().numpy()
    y = np.zeros((len(strings), MAX_TOKENS, 128), dtype=np.float16)
    keep = np.zeros((len(strings), MAX_TOKENS), dtype=bool)
    for row, text in enumerate(strings):
        for index, match in enumerate(TOK_PATTERN.finditer(text.lower()), 1):
            start, stop = match.span()
            overlap = np.maximum(0, np.minimum(spans[row, :, 1], stop) - np.maximum(spans[row, :, 0], start))
            if overlap.any():
                y[row, index] = np.average(projected[row].astype(np.float32), axis=0, weights=overlap)
                keep[row, index] = True
    return y, keep


@torch.inference_mode()
def main(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.qwen, local_files_only=True, torch_dtype=torch.bfloat16).to(device).eval()
    model.requires_grad_(False)
    manifest = json.loads((args.data / "language.json").read_text())
    train = manifest["train_ids"]
    ids = np.random.default_rng(45).choice(train, min(512, len(train)), replace=False)
    examples = [manifest["texts"][i] for i in ids]
    blocks = [aligned_hidden(model, tokenizer, examples[i:i+32], device) for i in range(0,len(examples),32)]
    store = Artifacts(args.out)
    store.arrays("token_teacher.npz", inputs=np.stack([tokens(s) for s in examples]),
                 targets=np.concatenate([x[0] for x in blocks]),
                 mask=np.concatenate([x[1] for x in blocks]),
                 source_ids=ids)
    settings = [(mass, mu) for mass in (1.25, 2., 2.75, 3.5, 4.25) for mu in (.1, .2, .3, .4)]
    messages = []
    for mass, mu in settings:
        question = (
            f"Paraphrase these two facts exactly: the block has a mass of {mass:g} kilograms. "
            f"The kinetic friction coefficient is {mu:g}. Use two short sentences. "
            "Keep the original numbers and use only kg or kilograms for mass. "
            "Call the relation kinetic friction. Output the two sentences only."
        )
        messages.append(tokenizer.apply_chat_template([{"role":"user","content":question}], tokenize=False, add_generation_prompt=True))
    model_tokens = tokenizer(messages, padding=True, return_tensors="pt").to(device)
    generated = model.generate(**model_tokens, max_new_tokens=72, do_sample=False,
                               pad_token_id=tokenizer.pad_token_id)
    strings = tokenizer.batch_decode(generated[:,model_tokens.input_ids.shape[1]:], skip_special_tokens=True)
    rows = [{"mass":m,"friction":u,"text":s,"verified":verified(s,m,u)}
            for (m,u),s in zip(settings,strings)]
    store.json("qwen_paraphrases.json", rows)
    print("Valid paraphrases", sum(x["verified"] for x in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--qwen", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    main(cli.parse_args())
