"""Frozen language-model translation into two equivalent structured interfaces."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from .compiler import KINDS, Interaction, compile_program, formalize, numeric_route
from .model import Dynamics, Wiring
from .scenes import decode_source, load

REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
VARIANTS = ("literal", "paraphrase", "irrelevant")
FORMATS = ("dsl", "numeric")


def word(value):
    return f"{value:.5g}"


def description(masses, edges, variant):
    if variant == "paraphrase":
        weights = [f"The mass of body{i} is {word(mass)} kilograms." for i, mass in enumerate(masses)]
    else:
        weights = [f"Block body{i} has mass {word(mass)} kg." for i, mass in enumerate(masses)]
    clauses = []
    for edge in edges:
        here, peer = f"body{edge.receiver}", f"body{edge.peer}"
        value = word(edge.parameter)
        direction = "positive x" if edge.direction > 0 else "negative x"
        if edge.kind == "spring" and edge.peer >= 0:
            line = (f"Link {here} and {peer} elastically, using stiffness {value}."
                    if variant == "paraphrase" else f"A spring of stiffness {value} connects {here} to {peer}.")
        elif edge.kind == "spring":
            line = f"An anchored spring of stiffness {value} connects {here} to a fixed point at x={word(edge.anchor)}."
        elif edge.kind == "drag" and edge.peer >= 0:
            line = f"A two-body linear damper of coefficient {value} connects {here} and {peer}."
        elif edge.kind == "drag":
            line = f"{here} experiences linear drag against the environment with coefficient {value}."
        elif edge.kind == "friction":
            line = (f"The surface under {here} has a dry-friction coefficient of {value}."
                    if variant == "paraphrase" else f"Dry friction with coefficient {value} acts on {here}.")
        elif edge.kind == "external":
            line = f"A constant external force of magnitude {value} N pushes {here} in the {direction} direction."
        else:
            line = f"The signed incline effect on {here} points in {direction} and has sine magnitude {value}."
        clauses.append(line)
    body = " ".join(weights + (list(reversed(clauses)) if variant == "paraphrase" else clauses))
    if variant == "irrelevant":
        body += " The experiment is recorded by a blue camera, and the labels on the blocks are decorative."
    return body


def numeric_text(masses, edges):
    return json.dumps({"masses": [[f"body{i}", float(m)] for i, m in enumerate(masses)],
                       "edges": [[e.kind, f"body{e.receiver}", None if e.peer < 0 else f"body{e.peer}",
                                  e.parameter, e.direction, e.anchor] for e in edges]}, separators=(",", ":"))


DEMO_MASSES = (1.6, 2.2, 2.8)
DEMO = (
    Interaction("spring", 0, 1, 1.35), Interaction("drag", 1, 2, 1.6),
    Interaction("friction", 2, -1, .32), Interaction("external", 0, -1, 3.7, -1),
    Interaction("incline", 1, -1, .16), Interaction("spring", 2, -1, .8, 1, -.6),
)
HEADER = "Convert physical descriptions to the requested formal format. Preserve all values and body names. Ignore appearance and other irrelevant prose. Output the specification only."
DSL = """Use ENTITY(body0, rigid_body), ENTITY(surface, plane), ENTITY(world, environment) and PROPERTY(body0, mass, 1.6).
Use INTERACTION(id, kind, primary_body, other_participant) with PROPERTY(id, coefficient, value) for friction or drag, PROPERTY(id, stiffness, value) for springs, and PROPERTY(id, strength, value) for external force or incline. Kind is friction, drag, spring, external or incline. Put the block first. Use surface for friction and world for unary drag, external and incline. For an anchored spring declare ENTITY(anchor0, anchor) and PROPERTY(anchor0, position, signed_number). A two-body spring or damper uses one interaction with both bodies and acts on both. Add RELATION(id, direction, negative_x) for negative external or incline direction. Use positive magnitudes and omit any other annotations. Return only DSL statements."""
NUMERIC = """Return strict JSON with only keys masses and edges. The masses field is an array of [body_name,mass]. The edges field is an array of [kind,primary_body,other_body_or_null,positive_magnitude,direction,anchor_position]. Kinds are friction, drag, spring, external and incline. Null means a stationary source, an anchor, the surface or world. A two-body spring or damper uses one edge with both bodies and acts on both. Direction is -1 for negative x external or incline, and 1 otherwise. Anchor position is a signed number for an anchored spring and 0 for everything else. Preserve all numbers."""
PROMPTS = {"dsl": DSL, "numeric": NUMERIC}


def response_prefix(fmt, text):
    if fmt == "dsl":
        fewshot = formalize(DEMO_MASSES, DEMO)[0]
        fewshot = re.sub(r"(?<=, )-?\d+\.\d+(?=\))", lambda m: word(float(m.group())), fewshot)
    else:
        fewshot = numeric_text(DEMO_MASSES, DEMO)
    return [
        {"role": "system", "content": HEADER + "\n" + PROMPTS[fmt]},
        {"role": "user", "content": description(DEMO_MASSES, DEMO, "literal")},
        {"role": "assistant", "content": fewshot},
        {"role": "user", "content": text},
    ]


def clean(text):
    text = text.strip()
    lines = text.splitlines()
    if lines and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def numeric_parse(text, binding):
    data = json.loads(text)
    if set(data) != {"masses", "edges"}:
        raise ValueError("Expected masses and edges")
    table = dict(data["masses"])
    if set(table) != set(binding) or len(data["masses"]) != len(table):
        raise ValueError("Missing or duplicated visual bodies")
    masses = tuple(float(table[name]) for name in binding)
    if any(not np.isfinite(m) or m <= 0 for m in masses):
        raise ValueError("Expected positive finite masses")
    edges = []
    for kind, target, peer, val, direction, anchor in data["edges"]:
        dst, src = binding[target], -1 if peer is None else binding[peer]
        if (kind not in KINDS or dst == src or float(val) < 0 or
                not np.isfinite(float(val)) or direction not in (1, -1) or not np.isfinite(float(anchor))):
            raise ValueError("Invalid numerical edge")
        edges.append(Interaction(kind, dst, src, float(val), int(direction), float(anchor)))
    return numeric_route(masses, edges)


def edge_key(edge):
    return edge.kind, edge.receiver, edge.peer, edge.direction


def semantic(reference, actual):
    if actual is None:
        return {"exact": False, "edge_precision": 0.0, "edge_recall": 0.0,
                "entity_accuracy": 0.0, "mass_mae": None, "strength_mae": None}
    unmatched = list(actual.edges)
    strength_errors, matched = [], 0
    for edge in reference.edges:
        candidates = [i for i, value in enumerate(unmatched) if edge_key(edge) == edge_key(value)]
        if candidates:
            best = min(candidates, key=lambda i: abs(unmatched[i].parameter - edge.parameter))
            actual_edge = unmatched.pop(best)
            strength_errors.append(max(abs(actual_edge.parameter - edge.parameter),
                                       abs(actual_edge.anchor - edge.anchor)))
            matched += 1
    errors = [abs(x - y) for x, y in zip(reference.masses, actual.masses)]
    exact = matched == len(reference.edges) == len(actual.edges) and max(errors + strength_errors) < 1e-4
    return {"exact": exact, "edge_precision": matched / max(1, len(actual.edges)),
            "edge_recall": matched / max(1, len(reference.edges)), "entity_accuracy": 1.0,
            "mass_mae": float(np.mean(errors)),
            "strength_mae": float(np.mean(strength_errors)) if strength_errors else None}


def wiring(circuits, device):
    max_edges = max(1, max(len(c.edges) for c in circuits))
    n = len(circuits[0].masses)
    masses = np.zeros((len(circuits), 1, n), np.float32)
    edges = np.zeros((len(circuits), 1, max_edges, 3), np.int64)
    values = np.zeros_like(edges, dtype=np.float32)
    for row, circuit in enumerate(circuits):
        masses[row, 0] = circuit.masses
        for index, e in enumerate(circuit.edges):
            edges[row, 0, index] = KINDS.index(e.kind) + 1, e.receiver, e.peer
            values[row, 0, index] = e.parameter, e.direction, e.anchor
    parts = (masses, edges, values, np.zeros((len(circuits), 1, max_edges, max_edges), bool),
             np.ones((len(circuits), n), bool))
    return Wiring(*(torch.as_tensor(array, device=device) for array in parts))


def inference(model, stats, data, examples, circuits):
    device = next(model.parameters()).device
    images = torch.as_tensor(data.images[[row for row, _ in examples]], device=device).float() / 255
    actions = torch.as_tensor(data.actions[[row for row, _ in examples]], device=device) / stats[2]
    mean, std = [torch.tensor(part, device=device) for part in stats[:2]]
    predictions = []
    for start in range(0, len(examples), 16):
        result = model(images[start:start + 16], actions[start:start + 16],
                       wiring(circuits[start:start + 16], device))[0]
        predictions.append((result[:, 0].float() * std + mean).cpu().numpy())
    return np.concatenate(predictions)


@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data = load(args.data / "rewire.npz")
    choice = np.random.default_rng(347).choice(len(data.images), args.families, replace=False)
    examples = [(int(row), trajectory) for row in choice for trajectory in (0, 1)]
    masses = [tuple(map(float, data.mass[row, member])) for row, member in examples]
    source = [decode_source(data.original_edge[row, member], data.original_values[row, member])
              for row, member in examples]
    references = [numeric_route(m, e) for m, e in zip(masses, source)]
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True, padding_side="left")
    net = AutoModelForCausalLM.from_pretrained(args.qwen, local_files_only=True, torch_dtype=torch.bfloat16).to(device)
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    all_fits = {"revision": REVISION, "examples": len(examples), "total_parameters": sum(p.numel() for p in net.parameters())}
    predictions = {}
    rows = []
    binding = {f"body{i}": i for i in range(len(masses[0]))}

    for fmt in FORMATS:
        for variant in VARIANTS:
            text = [description(m, e, variant) for m, e in zip(masses, source)]
            prompts = [tokenizer.apply_chat_template(response_prefix(fmt, words), add_generation_prompt=True,
                                                     tokenize=False) for words in text]
            outputs = []
            for start in range(0, len(prompts), args.batch):
                encoded = tokenizer(prompts[start:start + args.batch], return_tensors="pt",
                                    padding=True).to(device)
                result = net.generate(**encoded, max_new_tokens=450, do_sample=False,
                                      pad_token_id=tokenizer.pad_token_id)
                outputs.extend(tokenizer.batch_decode(result[:, encoded.input_ids.shape[1]:],
                                                      skip_special_tokens=True))
            circuits = []
            summaries = []
            for words, output, ref, pair in zip(text, outputs, references, examples):
                parsed, syntax, reason = None, False, None
                statement = clean(output)
                try:
                    if fmt == "dsl":
                        from .compiler import parse
                        parse(statement)
                        syntax = True
                        parsed = compile_program(statement, binding)
                    else:
                        json.loads(statement)
                        syntax = True
                        parsed = numeric_parse(statement, binding)
                except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
                    reason = str(exc)
                circuits.append(parsed)
                scores = semantic(ref, parsed)
                summaries.append(scores | {"syntax": syntax, "executable": parsed is not None})
                rows.append({"format": fmt, "variant": variant, "pair": pair, "description": words,
                             "output": output, "error": reason, **summaries[-1]})
            key = f"{fmt}_{variant}"
            predictions[key] = circuits
            all_fits[key] = {field: float(np.mean([d[field] for d in summaries if d[field] is not None]))
                             for field in summaries[0] if any(d[field] is not None for d in summaries)}
            print(key, all_fits[key], flush=True)

    del net
    truth = np.stack([data.future[row, member] for row, member in examples])
    common = [i for i in range(len(examples)) if all(v[i] is not None for v in predictions.values())]
    all_fits["shared_executable_examples"] = len(common)
    for key, circuits in predictions.items():
        ok = [i for i, v in enumerate(circuits) if v is not None]
        model_for_key = "H" if key.startswith("dsl") else "J"
        fits = []
        for path in sorted(args.weights.glob("H-100-*-s1400.pt")):
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            model = Dynamics(model_for_key, width=checkpoint["width"], latent=checkpoint["latent"],
                             message=checkpoint["message"]).to(device).eval()
            model.load_state_dict(checkpoint["state"])
            scores = {"seed": checkpoint["seed"]}
            for group, indices in (("valid", ok), ("shared", common)):
                if not indices:
                    continue
                evaluation = [examples[i] for i in indices]
                stats = checkpoint["stats"]
                translated = inference(model, stats, data, evaluation, [circuits[i] for i in indices])
                oracle = inference(model, stats, data, evaluation, [references[i] for i in indices])
                target = truth[indices]
                scores[group] = {
                    "translation_velocity_rmse": float(np.sqrt(np.mean((translated[..., -1, 1] - target[..., -1, 1])**2))),
                    "oracle_velocity_rmse": float(np.sqrt(np.mean((oracle[..., -1, 1] - target[..., -1, 1])**2))),
                    "translation_position_rmse": float(np.sqrt(np.mean((translated[..., -1, 0] - target[..., -1, 0])**2))),
                }
            fits.append(scores)
        all_fits[key]["end_to_end"] = fits
    store = Artifacts(args.out)
    store.json("translation_metrics.json", all_fits)
    store.json("translation_examples.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
