"""Compare free and JSON-constrained output from the frozen V18 coach."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

from v5.artifacts import Artifacts
from v18.coach import MODEL, REVISION, Case, cases, prompt

MOTOR_FIELDS = {"force_n", "actuator_acceleration_mps2"}
UNKNOWN = {"status": "unknown"}
ANSWER_SECTION = '''5. Handoff
Return only one JSON object. For a different block with mu_k = 0.50 and m = 2 kg, an example is:
{{"force_n": 9.81, "actuator_acceleration_mps2": 4.905}}
Calculate both fields for THIS block with mu_k = {mu} and m = {mass} kg. Use the current values.
If a required property is unavailable, answer {{"status":"unknown"}}.
'''


def parse_answer(reply):
    try:
        value = json.loads(reply)
    except ValueError:
        return "invalid", None
    if isinstance(value, dict):
        if value == UNKNOWN:
            return "unknown", None
        if value.keys() == MOTOR_FIELDS and all(type(x) in (int, float) and 0 <= x < 100
                                                for x in value.values()):
            return "numeric", value
    return "invalid", None


class AnswerGrammar:
    """Token-level grammar for two bounded decimals, or the unknown object."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.edges = [{}]
        end = self.add_state()
        self.edges[end][tokenizer.eos_token_id] = end
        self.literal(0, '{"status":"unknown"}', end)
        force = self.literal(0, '{"force_n": ')
        acceleration = self.add_state()
        self.number(force, ', "actuator_acceleration_mps2": ', acceleration)
        self.number(acceleration, "}", end)
        self.eos = tokenizer.eos_token_id

    def add_state(self):
        self.edges.append({})
        return len(self.edges) - 1

    def encode(self, literal):
        return self.tokenizer.encode(literal, add_special_tokens=False)

    def literal(self, start, literal, end=None):
        tokens = self.encode(literal)
        for index, token in enumerate(tokens):
            node = self.edges[start]
            if index == len(tokens) - 1 and end is not None:
                node[token] = end
            elif token not in node:
                node[token] = self.add_state()
            start = node[token]
        return start

    def number(self, start, suffix, end):
        digits = [self.encode(str(digit))[0] for digit in range(10)]
        zero, one, two = (self.add_state() for _ in range(3))
        self.edges[start].update({digit: one for digit in digits[1:]} | {digits[0]: zero})
        self.edges[one].update(dict.fromkeys(digits, two))
        complete = [zero, one, two]
        point, = self.encode(".")
        fractional = self.add_state()
        for node in complete:
            self.edges[node][point] = fractional
        for _ in range(6):
            next_digit = self.add_state()
            self.edges[fractional].update(dict.fromkeys(digits, next_digit))
            complete.append(next_digit)
            fractional = next_digit
        for node in complete:
            self.literal(node, suffix, end)

    def allowed(self, prefix):
        node = 0
        for token in prefix:
            if token == self.eos:
                return (self.eos,)
            node = self.edges[node][token]
        return tuple(self.edges[node])


class MaskConstrainedRows(LogitsProcessor):
    def __init__(self, grammar, first_row, prompt_width):
        self.grammar = grammar
        self.first_row = first_row
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores):
        prefixes = input_ids[self.first_row:, self.prompt_width:].tolist()
        rows, tokens = [], []
        for index, prefix in enumerate(prefixes):
            allowed = self.grammar.allowed(prefix)
            rows.extend([index] * len(allowed))
            tokens.extend(allowed)
        constrained = scores[self.first_row:]
        row_ids = torch.tensor(rows, device=scores.device)
        token_ids = torch.tensor(tokens, device=scores.device)
        selected = constrained[row_ids, token_ids]
        # Keep the grammar valid if the backend supplies non-finite logits.
        selected = torch.where(torch.isfinite(selected), selected, torch.finfo(selected.dtype).min)
        constrained.fill_(-torch.inf)
        constrained[row_ids, token_ids] = selected
        return scores


def decode_batch(model, tokenizer, grammar, ids, device, *, paired):
    input_ids = torch.tensor(ids + ids if paired else ids, device=device)
    width = input_ids.shape[1]
    mask = MaskConstrainedRows(grammar, len(ids) if paired else 0, width)
    outputs = model.generate(
        input_ids, attention_mask=torch.ones_like(input_ids), logits_processor=[mask],
        max_new_tokens=56, do_sample=False, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True)


def repair_cached(args, model, tokenizer, grammar, device, start):
    cache = json.loads((args.repair_from / "coach.json").read_text())
    groups = defaultdict(list)
    rows = []
    for row in cache["cases"]:
        case = Case(row["mu"], row["mass"], row["target"], row["split"])
        fields = {key: row[key] for key in sorted(MOTOR_FIELDS)}
        preserved = json.dumps(fields)
        if parse_answer(preserved)[0] == "numeric":
            rows.append({**asdict(case), "json": preserved, "source": "preserved"})
            continue
        rendered = prompt(tokenizer, cache["blueprint_template"], case)
        prefix = rendered + row["calculation"].strip() + "\nFINAL "
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        groups[len(ids)].append((case, ids))

    for group in groups.values():
        for begin in range(0, len(group), args.batch):
            batch = group[begin:begin + args.batch]
            replies = decode_batch(model, tokenizer, grammar, [ids for _, ids in batch], device, paired=False)
            for (case, _), reply in zip(batch, replies):
                if parse_answer(reply)[0] == "invalid":
                    raise RuntimeError(f"Constrained completion escaped the grammar: {reply!r}")
                rows.append({**asdict(case), "json": reply, "source": "constrained_completion"})
            print(f"Recovered {len(rows)}/{len(cache['cases'])} cached handoffs in {monotonic() - start:.1f}s",
                  flush=True)
    Artifacts(args.out).json("repaired.json", {"baseline": str(args.repair_from), "cases": rows,
                                             "wall_seconds": monotonic() - start})


@torch.inference_mode()
def generate(args):
    start = monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32 if device.type == "cpu" else torch.float16,
        attn_implementation="sdpa",
    ).eval().to(device)
    grammar = AnswerGrammar(tokenizer)
    if args.repair_from:
        repair_cached(args, model, tokenizer, grammar, device, start)
        return
    blueprint = args.blueprint.read_text().split("5. Handoff", 1)[0] + ANSWER_SECTION
    all_cases = cases()
    inputs = [(c, False) for c in all_cases] + [(c, True) for c in all_cases[:4]]
    if args.smoke:
        inputs = [(all_cases[0], False), (all_cases[-1], False), (all_cases[0], True)]
    groups = defaultdict(list)
    for case, missing in inputs:
        template = blueprint.replace("{mu}", "unavailable") if missing else blueprint
        ids = tokenizer.encode(prompt(tokenizer, template, case), add_special_tokens=False)
        groups[len(ids)].append((case, missing, ids))

    results = []
    for group in groups.values():
        for begin in range(0, len(group), args.batch):
            batch = group[begin:begin + args.batch]
            ids = [ids for _, _, ids in batch]
            replies = decode_batch(model, tokenizer, grammar, ids, device, paired=True)
            for (case, missing, _), free, constrained in zip(batch, replies, replies[len(batch):]):
                if parse_answer(constrained)[0] == "invalid":
                    raise RuntimeError(f"Constrained output escaped the grammar: {constrained!r}")
                results.append({**asdict(case), "coefficient_missing": missing,
                                "free": free, "constrained": constrained})
            print(f"Generated {len(results)}/{len(inputs)} paired replies in {monotonic() - start:.1f}s",
                  flush=True)
    Artifacts(args.out).json("replies.json", {"model": MODEL, "revision": REVISION, "device": str(device),
                                           "blueprint_template": blueprint, "cases": results,
                                           "wall_seconds": monotonic() - start})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--blueprint", type=Path, default=Path("v18/sliding.blueprint"))
    cli.add_argument("--device", default="mps")
    cli.add_argument("--batch", type=int, default=8, help="Number of matched prompts in one batch.")
    cli.add_argument("--repair-from", type=Path, help="Constrain missing answers after cached calculations.")
    cli.add_argument("--smoke", action="store_true")
    generate(cli.parse_args())


if __name__ == "__main__":
    main()
