"""Run the frozen Qwen coach on paired dry-friction and linear-drag blueprints."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v5.artifacts import Artifacts
from v18.coach import MODEL, REVISION, calculation_text, readout
from v18.constrained import AnswerGrammar, decode_batch, parse_answer

COEFFICIENTS = (.16, .24, .30)
TARGETS = (4., 5., 8., 10.)
REFERENCE_SPEED = 5.
LAWS = {
    "dry": "The resisting force is independent of speed while sliding. Its magnitude is F_resist = k * m * g.",
    "drag": "The resisting force rises in proportion to speed. Its magnitude is F_resist = k * m * g * (v / v_ref).",
}


def scenarios():
    return [{"law": law, "mu": coefficient, "target": target}
            for law in LAWS for coefficient in COEFFICIENTS for target in TARGETS]


def prompt_messages(template, case):
    blueprint = template.format(coefficient=case["mu"], law=LAWS[case["law"]])
    objective = f"Maintain the block at a constant forward speed of {case['target']:.1f} m/s."
    return [
        {"role": "system", "content": "You are a physics coach. Follow the supplied blueprint and output format exactly. Be brief."},
        {"role": "user", "content": f"BLUEPRINT FILE\n{blueprint}\nOBJECTIVE\n{objective}"},
    ]


def build_prompt(tokenizer, template, case):
    return tokenizer.apply_chat_template(prompt_messages(template, case), tokenize=False, add_generation_prompt=True)


def batches(rows, batch_size):
    groups = defaultdict(list)
    for case, ids in rows:
        groups[len(ids)].append((case, ids))
    for group in groups.values():
        for begin in range(0, len(group), batch_size):
            yield group[begin:begin + batch_size]


@torch.inference_mode()
def run(args):
    start = monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = torch.device(args.device)
    net = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32 if device.type == "cpu" else torch.float16,
        attn_implementation="sdpa",
    ).eval().to(device)
    net.requires_grad_(False)
    grammar = AnswerGrammar(tokenizer)
    template = args.blueprint.read_text()
    cases = scenarios()
    prompts = [build_prompt(tokenizer, template, case) for case in cases]
    encoded = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    needs_repair = []
    completed = 0
    for batch in batches(zip(cases, encoded), args.batch):
        input_ids = torch.tensor([ids for _, ids in batch], device=device)
        generated = net.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                 max_new_tokens=80, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        replies = tokenizer.batch_decode(generated[:, input_ids.shape[1]:], skip_special_tokens=True)
        for (case, _), reply in zip(batch, replies):
            force, actuator = readout(reply)
            case["raw"] = reply
            case["calculation"] = calculation_text(reply)
            if actuator is None:
                needs_repair.append(case)
            else:
                case.update(force_n=force, actuator_acceleration_mps2=actuator, source="initial")
        completed += len(batch)
        print(f"Generated {completed}/{len(cases)} law-swap replies in {monotonic() - start:.1f}s", flush=True)

    repairs = []
    for case in needs_repair:
        rendered = build_prompt(tokenizer, template, case) + case["calculation"] + "\nFINAL "
        repairs.append((case, tokenizer.encode(rendered, add_special_tokens=False)))
    for batch in batches(repairs, args.batch):
        replies = decode_batch(net, tokenizer, grammar, [ids for _, ids in batch], device, paired=False)
        for (case, _), reply in zip(batch, replies):
            kind, answer = parse_answer(reply)
            if kind == "invalid":
                raise ValueError(f"Constrained reply escaped the grammar: {reply!r}")
            case.update(answer or {"force_n": None, "actuator_acceleration_mps2": None},
                        source=kind if kind == "unknown" else "repaired", repair_json=reply)
    store = Artifacts(args.out)
    store.json("coach.json", {"model": MODEL, "revision": REVISION, "device": str(device),
                              "blueprint_template": template, "laws": LAWS, "cases": cases,
                              "wall_seconds": monotonic() - start})
    print(f"Saved {len(cases)} replies including {len(repairs)} constrained completions.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--blueprint", type=Path, default=Path("v18/law_swap.blueprint"))
    cli.add_argument("--device", default="mps")
    cli.add_argument("--batch", type=int, default=12)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
