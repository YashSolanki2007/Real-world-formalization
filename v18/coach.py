"""Run a frozen Qwen coach and save paired pre- and post-computation hidden states."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from v5.artifacts import Artifacts

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TRAIN_MU = (.12, .22, .30, .40, .52, .62)
TEST_MU = (.07, .17, .35, .56, .72, .86)
MASS = (1., 1.7)
TARGET = (5., 10.)


@dataclass(frozen=True)
class Case:
    mu: float
    mass: float
    target: float
    split: str


def cases():
    return [Case(mu, m, v, split) for split, coefficients, masses in (
        ("train", TRAIN_MU, MASS),
        ("interpolation", (.17, .35, .56), MASS),
        ("extrapolation", (.07, .72, .86), MASS),
        ("new_mass", (.17, .35, .72), (.75, 2.3)),
    ) for mu in coefficients for m in masses for v in TARGET]


def prompt(tokenizer, template, case):
    world = template.format(mass=f"{case.mass:g}", mu=f"{case.mu:.2f}")
    objective = f"Maintain the block at a constant forward speed of {case.target:g} m/s."
    messages = [
        {"role": "system", "content": "You are a physics coach. Follow the supplied blueprint and output format exactly. Be brief."},
        {"role": "user", "content": f"BLUEPRINT FILE\n{world}\nOBJECTIVE\n{objective}"},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def readout(completion):
    """Validate the answer object even if the coach omits the optional marker."""
    match = re.search(r"\bFINAL\b\s*:?\s*(?:\x60\x60\x60(?:json)?\s*)?(\{[^{}]+\})", completion,
                      re.I | re.S)
    if not match:
        match = re.search(r"(\{[^{}]+\})\s*(?:\x60\x60\x60)?\s*$", completion, re.S)
    if not match:
        return None, None
    try:
        value = json.loads(match.group(1))
        if set(value) != {"force_n", "actuator_acceleration_mps2"}:
            return None, None
        f, u = value["force_n"], value["actuator_acceleration_mps2"]
        if any(type(x) not in (float, int) or not np.isfinite(x) for x in (f, u)):
            return None, None
        return float(f), float(u)
    except (ValueError, TypeError):
        return None, None


@torch.inference_mode()
def hidden(model, tokenizer, prompts, device):
    tokenizer.padding_side = "right"
    inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
    final = inputs["attention_mask"].sum(1) - 1
    states = model.model(**inputs, use_cache=False).last_hidden_state
    return states[torch.arange(len(final), device=device), final].cpu().float().numpy()


def calculation_text(completion):
    before_payload = completion.split("{", 1)[0]
    return re.sub(r"\bFINAL\s*:?\s*(?:\x60\x60\x60(?:json)?)?\s*$", "", before_payload,
                  flags=re.I).strip()


def capture(net, tokenizer, prompts, calculations, device):
    marker = "\nMotor handoff:"
    before = [p + marker for p in prompts]
    after = [p + x + marker for p, x in zip(prompts, calculations)]
    masked = [p + re.sub(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", "[number]", x) + marker
              for p, x in zip(prompts, calculations)]
    neutral = [p + (" The motor uses the specified units." * max(1, len(x.split()) // 6)) + marker
               for p, x in zip(prompts, calculations)]
    return {name: hidden(net, tokenizer, texts, device) for name, texts in {
        "before": before, "computed": after, "computed_numbers_masked": masked, "neutral": neutral,
    }.items()}


def replay(args, net, tokenizer, device, start):
    cached = json.loads((args.replay / "coach.json").read_text())
    rows = cached["cases"]
    template = cached["blueprint_template"]
    features = defaultdict(list)
    for begin in range(0, len(rows), args.batch):
        pack = rows[begin:begin + args.batch]
        prompts = [prompt(tokenizer, template, Case(row["mu"], row["mass"], row["target"], row["split"]))
                   for row in pack]
        calculations = [calculation_text(row["generated"]) for row in pack]
        for name, array in capture(net, tokenizer, prompts, calculations, device).items():
            features[name].append(array)
        for row, calc in zip(pack, calculations):
            row["calculation"] = calc
            row["force_n"], row["actuator_acceleration_mps2"] = readout(row["generated"])
    store = Artifacts(args.out)
    store.arrays("features.npz", **{name: np.concatenate(arrays) for name, arrays in features.items()})
    store.json("coach.json", {**cached, "capture_replay_seconds": monotonic() - start})


@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    all_cases = cases()
    if args.smoke:
        all_cases = [all_cases[0], next(c for c in all_cases if c.mu == .72)]
    template = args.blueprint.read_text()
    device = torch.device(args.device)
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    start = monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).eval().to(device)
    net.requires_grad_(False)
    loaded = monotonic() - start
    if args.replay is not None:
        replay(args, net, tokenizer, device, start)
        return
    groups = defaultdict(list)
    for case in all_cases:
        rendered = prompt(tokenizer, template, case)
        input_ids = tokenizer.encode(rendered, add_special_tokens=False)
        groups[len(input_ids)].append((case, rendered, input_ids))
    batches = [group[start:start + args.batch] for group in groups.values()
               for start in range(0, len(group), args.batch)]
    rows = []
    features = defaultdict(list)
    for batch in batches:
        pack, prompts, ids = zip(*batch)
        # Keep generation free of fully masked rows in the MPS attention kernel.
        inputs = torch.tensor(ids, device=device)
        tick = monotonic()
        generated = net.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=args.max_tokens,
                                 do_sample=False, pad_token_id=tokenizer.pad_token_id)
        new_tokens = generated[:, inputs.shape[1]:]
        completions = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        elapsed = monotonic() - tick
        calculations = [calculation_text(completion) for completion in completions]
        for name, array in capture(net, tokenizer, prompts, calculations, device).items():
            features[name].append(array)
        for c, completion, calc in zip(pack, completions, calculations):
            force, actuator = readout(completion)
            rows.append({**asdict(c), "force_n": force, "actuator_acceleration_mps2": actuator,
                         "calculation": calc, "generated": completion, "seconds_batched": elapsed / len(pack)})
        print(f"Cached {len(rows)} / {len(all_cases)} cases in {monotonic() - start:.1f} s", flush=True)
    store = Artifacts(args.out)
    store.arrays("features.npz", **{name: np.concatenate(arrays) for name, arrays in features.items()})
    store.json("coach.json", {"model": MODEL, "revision": REVISION, "device": str(device),
                              "setup_seconds": loaded, "wall_seconds": monotonic() - start,
                              "parameters": sum(p.numel() for p in net.parameters()),
                              "frozen": True, "blueprint_template": template,
                              "max_new_tokens": args.max_tokens, "cases": rows})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--blueprint", type=Path, default=Path("v18/sliding.blueprint"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--replay", type=Path, help="Re-score cached generations and recapture their hidden states.")
    cli.add_argument("--device", default="mps")
    cli.add_argument("--batch", type=int, default=6)
    cli.add_argument("--max-tokens", type=int, default=200)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    run(args)


if __name__ == "__main__":
    main()
