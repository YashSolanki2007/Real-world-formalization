"""Check dataset isolation, novel laws, and inference input boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import NOVEL, SPLITS, describe, spelling, tokens
from .isolated import isolated
from .model import Student
from .train import load


def checks(source):
    manifest = json.loads((source / "language.json").read_text())
    train = [load(source / f"train_{p}.npz") for p in ("friction","composition")]
    text = [manifest["texts"][i].lower() for i in manifest["train_ids"]]
    assert not any("square of speed" in w or "triples to the right" in w or "turns on only" in w for w in text)
    assert all(len(set(p["families"])) == len(p["families"]) for p in train)
    train_groups = set(np.concatenate([p["families"] for p in train]).tolist())
    mu = set(train[0]["numeric"][..., 1].ravel())
    for name in SPLITS:
        data = load(source / f"{name}.npz")
        assert not train_groups.intersection(data["families"])
        if name in ("mu_inside","mu_outside"):
            assert not mu.intersection(data["numeric"][...,1].ravel())
        assert np.isfinite(data["future"]).all()
        if name in NOVEL:
            same = isolated(data)
            assert np.max(np.abs(same["future"][:,0]-same["future"][:,1])) > .01
    assert not np.array_equal(tokens("0.35"), tokens("zero point three five"))
    assert spelling(.35) == "zero point three five"
    assert "leftward" in describe(2., [[4,0,-1]], [[3,-1,0]], "standard")


def inputs():
    model = Student("A", width=48).eval()
    image = torch.rand(1,4,64,64)
    acts = torch.zeros(1,20)
    words = torch.as_tensor(np.stack([tokens("friction is .2"),tokens("friction is .8")]))[None].long()
    context = torch.rand(1,2,14)
    with torch.inference_mode():
        out = model(image,acts,words,context)[0]
        assert torch.equal(out[:,0],out[:,1])
        lite = Student("F", width=48, strategy="joint").eval()
        left = lite(image,acts,words,context)[0]
        right = lite(image,acts,words,context+50.,teacher=torch.randn(1,2,128))[0]
        assert torch.equal(left,right)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    checks(cli.parse_args().data)
    inputs()
    print("Validated trajectory-family isolation, held-out laws, numeric spellings, and student-only inference.")
