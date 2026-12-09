"""Freeze the force policy and intervene on its friction prompt and activations."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from .block import FORCE_LIMIT, GRAVITY, MASS, REFERENCE_MU, TARGETS, TEST_MU, TRAIN_MU
from .block import observation
from .experiment import Actor, blueprint

QWEN_POLICIES = ("qwen_coefficient", "qwen_law")
SWEEP = sorted({round(i / 50, 2) for i in range(76)} | set(TEST_MU) |
               set(TRAIN_MU["varied"]) | {2.0})
PAIR_COEFFICIENTS = ((0.30, 0.56), (0.30, 0.86), (0.00, 1.50))


def fixed_observations():
    target = np.tile(TARGETS, 3)
    velocity = target + np.repeat([0.0, -0.5, 0.5], len(TARGETS))
    return observation(
        velocity, target, np.full_like(target, REFERENCE_MU * MASS * GRAVITY),
        np.zeros_like(target), np.ones_like(target),
    )


def text_context(actor, texts, device):
    return dict(actor.tokenizer(texts, padding=True, return_tensors="pt").to(device))


def encode(actor, context):
    hidden = actor.backbone(**context, use_cache=False).last_hidden_state
    end = context["attention_mask"].sum(dim=1) - 1
    return hidden[torch.arange(len(end), device=end.device), end]


def force_from_table(actor, observations, embedding):
    contexts = torch.arange(len(embedding), device=observations.device).repeat_interleave(
        len(observations)
    )
    repeated = observations.repeat(len(embedding), 1)
    force = actor.action(repeated, embedding, contexts) * FORCE_LIMIT
    return force.reshape(len(embedding), len(observations))


def decoding_probe(values, representation, train_mask):
    """Fit a linear ridge readout on even-indexed coefficients and score the rest."""
    x = representation.double().cpu().numpy()
    ref = x[train_mask]
    centered = ref - ref.mean(axis=0)
    scale = np.linalg.norm(centered) ** 2 / len(ref)
    if scale == 0:
        prediction = np.full(len(values), values[train_mask].mean())
    else:
        target = values[train_mask]
        kernel = centered @ centered.T
        alpha = np.linalg.solve(kernel + 0.01 * scale * np.eye(len(ref)), target - target.mean())
        prediction = target.mean() + ((x - ref.mean(axis=0)) @ centered.T) @ alpha
    return float(np.abs(prediction[~train_mask] - values[~train_mask]).mean())


def patch_pair(actor, observations, coefficient_a, coefficient_b):
    device = observations.device
    texts = [blueprint(actor.policy, value) for value in (coefficient_a, coefficient_b)]
    pair = text_context(actor, texts, device)
    token_a, token_b = pair["input_ids"]
    different = torch.where(token_a != token_b)[0]
    if not len(different) or not torch.equal(*pair["attention_mask"]):
        raise ValueError(f"Expected equal-length prompts with edited tokens for {texts}")
    end = int(pair["attention_mask"][0].sum()) - 1
    input_a = {key: value[:1] for key, value in pair.items()}
    original = force_from_table(actor, observations, actor.encode_context(pair))[:, :2]
    layers = actor.backbone.layers
    patches = []

    for index in sorted({0, len(layers) // 3, 2 * len(layers) // 3, len(layers) - 1}):
        with torch.no_grad():
            saved = []

            def save_source(_module, _inputs, output):
                saved.append(output[0][1].clone())

            handle = layers[index].register_forward_hook(save_source)
            try:
                actor.encode_context(pair)
            finally:
                handle.remove()

        for label, positions in (
            ("edited_digits", different),
            ("readout_token", torch.tensor([end], device=device)),
            ("entire_suffix", torch.arange(int(different[0]), end + 1, device=device)),
        ):
            def transplant(_module, _inputs, output):
                changed = output[0].clone()
                changed[0, positions] = saved[0][positions]
                return (changed, *output[1:])

            handle = layers[index].register_forward_hook(transplant)
            try:
                embedding = actor.encode_context(input_a)
            finally:
                handle.remove()
            patched = force_from_table(actor, observations, embedding)[0, :2]
            patches.append({
                "decoder_layer_zero_based": index,
                "positions": label,
                "patched_force_n": patched.tolist(),
            })
    return {
        "coefficients": [coefficient_a, coefficient_b],
        "text": texts,
        "changed_token_positions": different.tolist(),
        "original_tokens": actor.tokenizer.convert_ids_to_tokens(token_a[different].tolist()),
        "edited_tokens": actor.tokenizer.convert_ids_to_tokens(token_b[different].tolist()),
        "readout_token": actor.tokenizer.convert_ids_to_tokens([int(token_a[end])])[0],
        "original_and_edited_force_n": original.tolist(),
        "patches": patches,
    }


@torch.inference_mode()
def probe(actor, device):
    obs = torch.as_tensor(fixed_observations(), device=device)
    context = actor.prepare_context(SWEEP, device)
    raw = encode(actor, context)
    projected = actor.project(raw)
    force = force_from_table(actor, obs, projected)
    # This mirrors the original lookup and verifies that bookkeeping preserves the prompt edit.
    check = [SWEEP.index(value) for value in TEST_MU]
    direct = torch.stack([
        force_from_table(
            actor, obs, actor.encode_context(actor.prepare_context([mu], device))
        )[0]
        for mu in TEST_MU
    ])
    table_error = (direct - force[check]).abs().max()
    amp_context = (
        torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    )
    with amp_context:
        amp = force_from_table(actor, obs, actor.encode_context(context))
    values = np.asarray(SWEEP)
    in_range = (values <= 1.50)
    calibration = np.arange(in_range.sum()) % 2 == 0
    ref_index = SWEEP.index(REFERENCE_MU)
    result = {
        "mu": SWEEP,
        "force_n": force.tolist(),
        "amp_max_difference_n": float((amp.float() - force).abs().max()),
        "lookup_max_difference_n": float(table_error),
        "target_mps": list(TARGETS) * 3,
        "initial_speed_offset_mps": [0, 0, -0.5, -0.5, 0.5, 0.5],
        "readout_delta_norm": (raw - raw[ref_index]).norm(dim=-1).tolist(),
        "projected_delta_norm": (projected - projected[ref_index]).norm(dim=-1).tolist(),
        "first_head_text_delta_norm": (
            (projected - projected[ref_index]) @ actor.head[0].weight[:, 5:].T
        ).norm(dim=-1).tolist(),
        "coefficient_linear_probe_mae": {
            "last_token_before_projection": decoding_probe(values[in_range], raw[in_range], calibration),
            "after_projection": decoding_probe(values[in_range], projected[in_range], calibration),
            "mean_only": float(np.abs(
                values[in_range][~calibration] - values[in_range][calibration].mean()
            ).mean()),
        },
        "patch_pairs": [patch_pair(actor, obs, a, b) for a, b in PAIR_COEFFICIENTS],
    }
    if actor.policy == "qwen_law":
        coefficients = [0.30, 0.72, 1.50]
        valid = [blueprint(actor.policy, value) for value in coefficients]
        reversed_sign = [text.replace("= -mu", "= +mu") for text in valid]
        contexts = text_context(actor, valid + reversed_sign, device)
        commands = force_from_table(actor, obs, actor.encode_context(contexts))
        result["counterfactual_equation"] = {
            "mu": coefficients,
            "original_force_n": commands[:len(valid), :2].tolist(),
            "flipped_sign_force_n": commands[len(valid):, :2].tolist(),
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--qwen-path", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    artifacts = Artifacts(args.out)
    for regime in TRAIN_MU:
        for policy in QWEN_POLICIES:
            actor = Actor(policy, args.qwen_path)
            weights = args.weights / f"{regime}_{policy}_17.pt"
            actor.load_state_dict(torch.load(weights, weights_only=True, mmap=True))
            actor.to(device).eval()
            result = probe(actor, device)
            artifacts.json(f"{regime}_{policy}.json", {
                "device": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
                "weights": weights.name,
                **result,
            })
            print(json.dumps({
                "regime": regime,
                "policy": policy,
                "lookup_max_difference_n": result["lookup_max_difference_n"],
                "coefficient_linear_probe_mae": result["coefficient_linear_probe_mae"],
            }), flush=True)
            del actor


if __name__ == "__main__":
    main()
