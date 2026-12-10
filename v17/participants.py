"""Test whether object assignments remain decodable from multi-object text latents."""

import argparse
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from v16.scenes import load
from .multi import Dataset, MultiModel


def targets(data):
    definitions = []
    ids = data.original_edge[..., 0]
    receiver = data.original_edge[..., 1]
    peer = data.original_edge[..., 2]
    for label, a, b in (("spring_0_1",0,1),("spring_0_2",0,2)):
        edge = ((receiver == a) & (peer == b)) | ((receiver == b) & (peer == a))
        definitions.append((label, ((ids == 3) & edge).any(-1)))
    for i in range(3):
        definitions.append((f"friction_body_{i}", ((ids == 1) & (receiver == i)).any(-1)))
        definitions.append((f"positive_force_body_{i}", ((ids == 4) & (receiver == i) &
                            (data.original_values[..., 1] > 0)).any(-1)))
    return [label for label, _ in definitions], np.stack([y for _, y in definitions], axis=-1)


def balanced(features, labels, split):
    x = features.astype(np.float64)
    s = x[split].std(axis=0).clip(1e-4)
    x = (x-x[split].mean(0))/s
    bias = labels[split].mean(0)
    fit = np.linalg.solve(x[split].T@x[split]+8*np.eye(x.shape[1]),x[split].T@(labels[split]-bias))
    estimate = (x[~split]@fit+bias) > .5
    truth = labels[~split]
    tp = (estimate & truth).sum(0) / truth.sum(0).clip(1)
    tn = (~estimate & ~truth).sum(0) / (~truth).sum(0).clip(1)
    return (.5*(tp+tn)).tolist()


@torch.inference_mode()
def run(args):
    data = load(args.data/"rewire.npz")
    names,y = targets(data)
    stats=(torch.zeros(2),torch.ones(2),torch.ones(()))
    device=torch.device("cpu")
    points=Dataset(data,device,stats).tokens.flatten(0,1)
    train=(np.repeat(np.arange(len(data.images)),y.shape[1])%4)!=0
    y=y.reshape(len(points),-1)
    outputs=[]
    for path in sorted((args.study/"multi"/"weights").glob("text-*-17.pt")):
        torch.manual_seed(17)
        version=torch.load(path,weights_only=True,map_location=device)
        graph=MultiModel(version["width"],True).eval()
        first=torch.cat([graph.text(x).pooled for x in points.split(40)]).numpy()
        graph.load_state_dict(version["model"])
        last=torch.cat([graph.text(x).pooled for x in points.split(40)]).numpy()
        outputs.append({"model":path.name,"targets":names,"untrained_balanced_accuracy":balanced(first,y,train),
                        "trained_balanced_accuracy":balanced(last,y,train)})
    Artifacts(args.study).json("object_participant_probes.json",outputs)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--study",type=Path,required=True)
    run(cli.parse_args())
