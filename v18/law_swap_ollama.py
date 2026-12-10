"""Evaluate an open-weight reasoning coach through the local Ollama API."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen

from v5.artifacts import Artifacts
from v18.coach import calculation_text, readout
from v18.constrained import parse_answer
from v18.law_swap import LAWS, prompt_messages, scenarios

FIELDS = ("force_n", "actuator_acceleration_mps2")
SCHEMA = {
    "type": "object",
    "required": list(FIELDS),
    "properties": {key: {"type": "number", "minimum": 0, "exclusiveMaximum": 100} for key in FIELDS},
    "additionalProperties": False,
}


def request(endpoint, route, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    with urlopen(Request(endpoint + route, data=body, headers=headers), timeout=240) as response:
        return json.load(response)


def query(endpoint, model, messages, *, budget, think, temperature=0, schema=None):
    payload = {
        "model": model, "messages": messages, "think": think, "stream": False,
        "options": {"temperature": temperature, "seed": 17, "num_ctx": 4096, "num_predict": budget},
    }
    if schema is not None:
        payload["format"] = schema
    return request(endpoint, "/api/chat", payload)


def answer(content):
    _, fields = parse_answer(content)
    if fields is not None:
        return fields
    force, acceleration = readout(content)
    if acceleration is None or not (0 <= force < 100 and 0 <= acceleration < 100):
        return None
    return dict(zip(FIELDS, (force, acceleration)))


def generate_case(case, *, args, template):
    messages = prompt_messages(template, case)
    mode = {"think": args.think, "temperature": args.temperature}
    response = query(args.endpoint, args.model, messages, budget=args.budget, **mode)
    raw = response["message"].get("content", "")
    fields = answer(raw)
    retry = False
    if fields is None and response.get("done_reason") == "length":
        response = query(args.endpoint, args.model, messages, budget=2 * args.budget, **mode)
        raw = response["message"].get("content", "")
        fields = answer(raw)
        retry = True

    source = "initial"
    repair_json = None
    if fields is None:
        # Retain the answer text, if any, and ask for the same numeric fields in a structured final reply.
        repair_messages = list(messages)
        if raw.strip():
            repair_messages.append({"role": "assistant", "content": raw})
        repair_messages.append({"role": "user", "content": "Return the two numeric fields for this block as a JSON object."})
        repair = query(args.endpoint, args.model, repair_messages, budget=128, think=False, schema=SCHEMA)
        repair_json = repair["message"].get("content", "")
        fields = answer(repair_json)
        source = "repaired" if fields is not None else "missing"

    return {**case, **(fields or dict.fromkeys(FIELDS)), "raw": raw, "calculation": calculation_text(raw),
            "source": source, "repair_json": repair_json, "retried_after_length_limit": retry,
            "done_reason": response.get("done_reason"), "output_tokens": response.get("eval_count"),
            "thinking_present": bool(response["message"].get("thinking")),
            "generation_seconds": response.get("eval_duration", 0) / 1e9}


def run(args):
    start = monotonic()
    template = args.blueprint.read_text()
    meta = request(args.endpoint, "/api/show", {"model": args.model})
    tags = request(args.endpoint, "/api/tags")["models"]
    requested_tag = args.model.casefold().removesuffix(":latest")
    revision = next((row["digest"] for row in tags
                     if row["name"].casefold().removesuffix(":latest") == requested_tag), None)
    version = request(args.endpoint, "/api/version")["version"]
    cases = scenarios()
    store = Artifacts(args.out)
    record = {"model": args.model, "revision": revision, "details": meta.get("details", {}),
              "ollama_version": version, "capabilities": meta.get("capabilities", []),
              "device": "local Ollama", "thinking_requested": args.think, "initial_token_budget": args.budget,
              "temperature": args.temperature,
              "blueprint_template": template, "laws": LAWS, "cases": []}
    previous = args.out / "coach.json"
    elapsed_previous = 0
    if previous.exists():
        cached = json.loads(previous.read_text())
        keys = ("model", "revision", "blueprint_template", "initial_token_budget", "ollama_version", "thinking_requested")
        if any(record[key] != cached[key] for key in keys) or args.temperature != cached.get("temperature", 0):
            raise ValueError("Existing results use a different model or configuration. Choose another output directory.")
        record["cases"] = cached["cases"]
        elapsed_previous = cached.get("wall_seconds", 0)
    complete = {(case["law"], case["mu"], case["target"]) for case in record["cases"]}
    remaining = [case for case in cases if (case["law"], case["mu"], case["target"]) not in complete]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = pool.map(lambda case: generate_case(case, args=args, template=template), remaining)
        for done, result in enumerate(pending, start=len(complete) + 1):
            record["cases"].append(result)
            record["wall_seconds"] = elapsed_previous + monotonic() - start
            store.json("coach.json", record)
            print(f"{done}/{len(cases)}  {result['law']} k={result['mu']:.2f} v={result['target']:g}  "
                  f"u={result['actuator_acceleration_mps2']}  tokens={result['output_tokens']}  "
                  f"{result['source']}  {record['wall_seconds']:.1f}s", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, help="Tag of a model already available in local Ollama.")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--blueprint", type=Path, default=Path("v18/law_swap_examples.blueprint"))
    cli.add_argument("--endpoint", default="http://127.0.0.1:11434")
    cli.add_argument("--budget", type=int, default=768)
    cli.add_argument("--think", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--temperature", type=float, default=0.)
    cli.add_argument("--workers", type=int, default=2)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
