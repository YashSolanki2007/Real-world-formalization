"""Frozen LeRobot 0.4.4 policy adapters. Both use identical 8D proprioception."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from safetensors.torch import load_file

HOME = Path(os.environ.get("V34_HOME", ".v34-runtime"))


def observe(raw):
    q = raw["robot0_eef_quat"]
    w = np.clip(q[-1], -1, 1)
    den = np.sqrt(1 - w * w)
    axis = q[:3] * (2 * np.arccos(w) / den if den > 1.0e-10 else 0.0)
    state = np.concatenate(
        [raw["robot0_eef_pos"], axis, raw["robot0_gripper_qpos"]]
    ).astype(np.float32)
    return (
        state,
        raw["agentview_image"][::-1, ::-1].copy(),
        raw["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
    )


class Frozen:
    def __init__(self, name):
        start = time.time()
        loc = HOME / name
        self.name = name
        d = json.loads((loc / "config.json").read_text())
        self.small = name == "smolvla"
        if self.small:
            from lerobot.policies.smolvla.modeling_smolvla import (
                SmolVLAConfig as Config,
            )
            from lerobot.policies.smolvla.modeling_smolvla import (
                SmolVLAPolicy as Policy,
            )

            d.update(load_vlm_weights=False, vlm_model_name=str(HOME / "tokenizer"))
            self.images = ("camera1", "camera2")
        else:
            import sentencepiece
            from lerobot.policies.pi05.modeling_pi05 import PI05Config as Config
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy as Policy

            self.sp = sentencepiece.SentencePieceProcessor(
                model_file=str(HOME / "gemma/tokenizer.model")
            )
            self.images = ("image", "image2")
        import dataclasses

        import draccus

        keys = {f.name for f in dataclasses.fields(Config) if f.init}
        d.update(
            compile_model=False,
            gradient_checkpointing=False,
            device="cuda",
            pretrained_path=None,
        )
        config = draccus.decode(Config, {k: v for k, v in d.items() if k in keys})
        policy = Policy(config)
        weights = load_file(loc / "model.safetensors")
        if not self.small:
            for key in policy.state_dict():
                if key not in weights and key.endswith("embed_tokens.weight"):
                    weights[key] = weights[
                        "model.paligemma_with_expert.paligemma.lm_head.weight"
                    ]
        print(policy.load_state_dict(weights, strict=True))
        self.net = policy.to("cuda").eval().requires_grad_(False)
        if self.small:
            self.tok = policy.model.vlm_with_expert.processor.tokenizer
        self.stats = load_file(next(loc.glob("policy_pre*.safetensors")))
        self.nparams = sum(p.numel() for p in policy.parameters())
        print("loaded", name, self.nparams, round(time.time() - start, 2))

    @torch.inference_mode()
    def chunk(self, raw, task, seed):
        s, i, j = observe(raw)
        st = (torch.from_numpy(s) - self.stats["observation.state.mean"]) / (
            self.stats["observation.state.std"] + 1.0e-8
        )
        if self.small:
            pack = self.tok(
                task + "\n",
                return_tensors="pt",
                padding="max_length",
                max_length=48,
                truncation=True,
            )
            ids = pack.input_ids
            mask = pack.attention_mask.bool()
        else:
            bins = (
                np.digitize(np.pad(st.numpy(), (0, 24)), np.linspace(-1, 1, 257)[:-1])
                - 1
            )
            prompt = f"Task: {task.strip().replace('_', ' ')}, State: {' '.join(map(str, bins))};\nAction: "
            tokens = [self.sp.bos_id()] + self.sp.encode(prompt)
            ids = torch.tensor([(tokens + [0] * 200)[:200]])
            mask = ids != 0
        batch = {
            OBS_LANGUAGE_TOKENS: ids.cuda(),
            OBS_LANGUAGE_ATTENTION_MASK: mask.cuda(),
            OBS_STATE: st[None].cuda(),
        }
        for name, arr in zip(self.images, (i, j)):
            batch["observation.images." + name] = (
                torch.from_numpy(arr).permute(2, 0, 1)[None].cuda().float() / 255
            )
        torch.cuda.manual_seed(seed)
        a = self.net.predict_action_chunk(batch)[0].float().cpu()
        return (a * self.stats["action.std"] + self.stats["action.mean"]).numpy()
