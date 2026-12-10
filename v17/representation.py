"""Compare teacher and student geometry without relying on visual cluster plots."""

import argparse
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from .evaluate import restore
from .train import load, representation_probe


def geometry(x, target):
    x = x.astype(np.float64)
    x -= x.mean(0)
    x /= np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)
    similarities = x @ x.T
    vis = np.abs(target[:, None, 1]-target[None, :, 1])
    mass_match = target[:, None, 0] == target[None, :, 0]
    select = np.triu(mass_match, k=1)
    values = similarities[select]
    numeric = vis[select]
    return similarities, {"same_mass_friction_distance_correlation": float(np.corrcoef(1-values,numeric)[0,1]),
                          "equal_mu_centered_cosine": float(values[numeric < 1e-6].mean()),
                          "different_mu_centered_cosine": float(values[numeric > 1e-6].mean())}


@torch.inference_mode()
def run(args):
    root = args.study
    rows = []
    for prefix in ("main", "transfer"):
        for path in sorted((root/prefix).glob("?-*-geometry.npz")):
            with np.load(path, allow_pickle=False) as d:
                numeric = d["numerical"].reshape(-1, d["numerical"].shape[-1])
                size = d["numerical"].shape[1]
                fold = (np.arange(len(numeric)) // size) % 4 != 0
                teacher, _ = geometry(d["teacher"].reshape(len(numeric), -1), numeric)
                comparison = np.triu_indices(len(numeric), k=1)
                result = {"file":path.name,"representations":{}}
                for key in ("teacher","initial","distilled","representations"):
                    values = d[key].reshape(len(numeric), -1)
                    if not values.shape[1]:
                        continue
                    probe = representation_probe(values[fold],values[~fold],numeric[fold],numeric[~fold])
                    relation, props = geometry(values,numeric)
                    result["representations"][key] = {
                        "mass_probe_rmse":probe["property_rmse"][0],"friction_probe_rmse":probe["property_rmse"][1],
                        "teacher_similarity_pearson":float(np.corrcoef(relation[comparison],teacher[comparison])[0,1]),
                        **props,
                    }
                rows.append(result)
    vis = load(args.data/"id.npz")
    for model_name in ("E-scratch-17","F-joint-17"):
        weight = root/"main"/"weights"/f"{model_name}-w96-f100-s1800.pt"
        settings, stats, model, _ = restore(weight,args.data,"cpu")
        image = torch.as_tensor(vis["images"][:,0]).float()/255
        feature = torch.cat([model.visual(chunk)[1] for chunk in image.split(16)]).numpy()
        truth = vis["current"][:,0]
        fit=(np.arange(len(feature))%4)!=0
        result=representation_probe(feature[fit],feature[~fit],truth[fit],truth[~fit])
        rows.append({"visual_only_probe":model_name,"position_velocity":result})
    Artifacts(root).json("representation_geometry.json",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--study",type=Path,required=True)
    run(cli.parse_args())
