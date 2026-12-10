"""Frozen Qwen targets and independently verified qualitative supervision."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .data import tokens

REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
TARGET_DIM = 128


def linguistic_bank():
    records = []
    for i in range(96):
        variant = i % 4
        a, b = i % 5 + 1, i % 5 + 3
        ratio = (0.09, .19, .29, .39)[i % 4]
        if variant == 0:
            fact, q, answer = (
                "Constant force produces a greater acceleration on a lighter body.",
                f"The masses are {a} and {b} kilograms. Which accelerates more under equal force, the lighter block or heavier block?",
                "lighter block",
            )
        elif variant == 1:
            fact, q, answer = (
                "Dry kinetic friction acts against the direction of travel.",
                f"If a moving block reverses at speed {a}, does kinetic friction also reverse or keep its direction?",
                "reverse",
            )
        elif variant == 2:
            fact, q, answer = (
                "A linear resisting force is proportional to speed. Doubling speed doubles drag.",
                f"In linear drag, speed changes from {a} to {2*a}. Does drag double or quadruple?",
                "double",
            )
        else:
            fact, q, answer = (
                "An anchored spring pulls toward its attachment point.",
                f"A block is left of its spring anchor by {b} meters. Does the spring pull right or left?",
                "right",
            )
        options = {0: ("lighter block", "heavier block"), 1: ("reverse", "keep"),
                   2: ("double", "quadruple"), 3: ("right", "left")}[variant]
        if (i // 2) % 2:
            options = options[::-1]
        records.append({"topic": "known", "fact": fact, "text": q + f" A. {options[0]}. B. {options[1]}.",
                        "expected": options.index(answer)})
        options = ("double", "quadruple") if i % 2 else ("quadruple", "double")
        fact = f"Quadratic drag has strength {ratio:.2f} and grows with the square of speed. Its direction is opposite travel."
        question = f"For a quadratic resisting force of strength {ratio:.2f}, when speed rises from {a} to {2*a}, does drag double or quadruple?"
        records.append({"topic": "quadratic", "fact": fact,
                        "text": question + f" A. {options[0]}. B. {options[1]}.",
                        "expected": options.index("quadruple")})
        value = (i % 9) + 1
        options = ("six", "seven") if i % 2 else ("seven", "six")
        records.append({"topic": "unrelated", "fact": f"One week contains seven days. There are {value} ink marks.",
                        "text": f"A calendar next to row {i} spans one week. How many days? A. {options[0]}. B. {options[1]}.",
                        "expected": options.index("seven")})
    return records


def project_hidden(net, tokenizer, texts, device, batch, matrices):
    last_features, mid_features, answers = [], [], []
    choices = [tokenizer.encode(" " + letter, add_special_tokens=False)[-1] for letter in ("A", "B")]
    start = monotonic()
    for start_index in range(0, len(texts), batch):
        words = texts[start_index:start_index + batch]
        batch_data = tokenizer(words, padding=True, truncation=True, max_length=196, return_tensors="pt").to(device)
        base = getattr(net, "model", net)
        out = base(**batch_data, output_hidden_states=True, use_cache=False)
        mask = batch_data["attention_mask"]
        length = mask.sum(1).clamp_min(1)
        # Right padding, compatible across literal and alternative wording.
        for feature_list, h, matrix in (
            (last_features, out.hidden_states[-1], matrices[0]),
            (mid_features, out.hidden_states[len(out.hidden_states)//2], matrices[1]),
        ):
            mean = (h.float() * mask.unsqueeze(-1)).sum(1) / length.unsqueeze(-1)
            projected = mean @ matrix
            feature_list.append(torch.nn.functional.layer_norm(projected, (TARGET_DIM,)).cpu().half().numpy())
        if hasattr(net, "lm_head"):
            state = out.last_hidden_state[torch.arange(len(words), device=device), length - 1]
            rows = net.lm_head.weight[choices].float()
            answers.extend((state.float() @ rows.T).argmax(-1).cpu().tolist())
        if start_index % (batch * 20) == 0:
            print(f"Cached {start_index + len(words)}/{len(texts)}", flush=True)
    return np.concatenate(last_features), np.concatenate(mid_features), answers, monotonic() - start


@torch.inference_mode()
def build(args):
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    manifest = json.loads((args.data / "language.json").read_text())
    texts = manifest["texts"]
    raw_bank = linguistic_bank()
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True, padding_side="right")
    config = AutoConfig.from_pretrained(args.qwen, local_files_only=True)
    rng = torch.Generator(device=dev).manual_seed(1717)
    matrices = [torch.randn((config.hidden_size, TARGET_DIM), device=dev, generator=rng) / config.hidden_size ** .5
                for _ in range(2)]
    teacher = AutoModelForCausalLM.from_pretrained(
        args.qwen, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa"
    ).to(dev).eval()
    teacher.requires_grad_(False)
    params = sum(p.numel() for p in teacher.parameters())
    if args.train_only:
        selected = sorted(set(manifest["train_ids"]))
        all_texts = [texts[i] for i in selected]
    else:
        selected = list(range(len(texts)))
        all_texts = list(texts)
    count = len(all_texts)
    all_texts += [entry["fact"] for entry in raw_bank]
    last, middle, _, seconds = project_hidden(teacher, tokenizer, all_texts, dev, args.batch, matrices)
    questions = ["Choose the correct option.\n" + entry["text"] + "\nAnswer:" for entry in raw_bank]
    _, _, labels, qa_seconds = project_hidden(teacher, tokenizer, questions, dev, args.batch, matrices)
    for entry, label in zip(raw_bank, labels):
        entry["teacher_choice"] = label
        entry["accepted"] = label == entry["expected"]
    del teacher
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    torch.manual_seed(9903)
    random = AutoModel.from_config(config, torch_dtype=dtype, attn_implementation="sdpa").to(dev).eval()
    random.requires_grad_(False)
    random_last, _, _, random_seconds = project_hidden(random, tokenizer,
                                                       [texts[i] for i in manifest["train_ids"]], dev,
                                                       args.batch, matrices)
    text_targets = np.zeros((len(texts), TARGET_DIM), np.float16)
    mid_targets = np.zeros_like(text_targets)
    random_targets = np.zeros_like(text_targets)
    text_targets[selected] = last[:count]
    mid_targets[selected] = middle[:count]
    random_targets[manifest["train_ids"]] = random_last
    np.savez(args.out / "teacher.npz", final=text_targets, middle=mid_targets, random=random_targets,
             language_final=last[count:], language_middle=middle[count:],
             fact_tokens=np.stack([tokens(entry["fact"]) for entry in raw_bank]),
             question_tokens=np.stack([tokens(entry["text"]) for entry in raw_bank]))
    metadata = {
        "revision": REVISION, "model_parameters": params, "teacher_frozen": True, "random_frozen": True,
        "cached_descriptions": count, "used_train_descriptions": len(manifest["train_ids"]),
        "cache_train_only": args.train_only, "qwen_seconds": seconds, "qwen_reasoning_seconds": qa_seconds,
        "random_teacher_seconds": random_seconds,
        "language_sha256": hashlib.sha256((args.data / "language.json").read_bytes()).hexdigest(),
        "reasoning": {topic: {"count": n, "accepted": sum(entry["accepted"] for entry in raw_bank if entry["topic"] == topic)}
                      for topic in ("known","quadratic","unrelated")
                      for n in (sum(entry["topic"] == topic for entry in raw_bank),)},
    }
    (args.out / "teacher.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.out / "linguistic_examples.json").write_text(json.dumps(raw_bank, indent=2) + "\n")
    print(metadata, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--qwen", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--batch", type=int, default=48)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--train-only", action="store_true")
    build(cli.parse_args())
