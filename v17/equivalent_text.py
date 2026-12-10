"""Replay explicit coupled-law and teacher-paraphrase wording on frozen students."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from .data import tokens
from .evaluate import restore
from .model import TEXT
from .train import Data, load
from .teacher_extras import verified

CLAUSE = (" The block stays still until the combined forces exceed maximum static friction. "
          "Use the sum of the applied forces to determine whether it starts moving.")


@torch.inference_mode()
def run(args):
    original = load(args.data / "stiction.npz")
    id_data = load(args.data / "id.npz")
    language = json.loads((args.data / "language.json").read_text())["texts"]
    device = torch.device("cpu")
    paraphrases = args.study / "extras" / "artifacts" / "qwen_paraphrases.json"
    equivalent = [r for r in json.loads(paraphrases.read_text()) if verified(r["text"],r["mass"],r["friction"])] if paraphrases.exists() else []
    lookup = {(r["mass"],r["friction"]): r["text"] for r in equivalent}
    stiction_text = torch.from_numpy(np.stack([tokens(language[i] + CLAUSE) for i in original["text_id"][...,0].ravel()]))
    stiction_text = stiction_text.reshape(*original["text_id"].shape[:2], -1).long()
    candidates = []
    for (row, member), record in np.ndenumerate(id_data["numeric"][...,0]):
        mu = float(id_data["numeric"][row,member,1])
        key = round(float(record),4),round(mu,4)
        if key in lookup:
            candidates.append((row, member, lookup[key]))
    records = []
    for check in sorted((args.study/"main"/"weights").glob("[DEFGHIJM]-*-w96-f100-s1800.pt")):
        conf, stats, model, cache = restore(check,args.data,device)
        data=Data(original,stats,device)
        augmented=[]
        for r in torch.arange(len(data.images)).split(16):
            imgs = data.images[r,0].float()/255
            pred = model(imgs,data.actions[r],stiction_text[r],data.numeric[r])[0]
            augmented.append((pred.float()*stats[1]+stats[0]).numpy())
        output=np.concatenate(augmented)
        target=original["future"]
        synergy=lambda x: x[:,3,0,-1,1]-x[:,2,0,-1,1]-x[:,1,0,-1,1]+x[:,0,0,-1,1]
        err=np.sqrt(np.mean((synergy(output)-synergy(target))**2))
        report={"model":conf.model,"seed":conf.seed,"explicit_coupling_synergy_rmse":float(err),
                "paraphrase_families":len({i for i,j,s in candidates}),"paraphrase_trajectories":len(candidates)}
        if candidates:
            held=Data(id_data,stats,device)
            output_rows={}
            for use in ("literal","paraphrase"):
                arrays=[]
                for i in range(0,len(candidates),24):
                    batch=candidates[i:i+24]
                    indices=torch.tensor([s[0] for s in batch])
                    member=torch.tensor([s[1] for s in batch])
                    ids=cache.tokens[held.text_id[indices,member,0]] if use=="literal" else torch.from_numpy(
                        np.stack([tokens(s[2]) for s in batch])).long()
                    pred=model(held.images[indices,0].float()/255,held.actions[indices],ids[:,None],
                               held.numeric[indices,member][:,None])[0]
                    pred=(pred.float()*stats[1]+stats[0])[:,0,0,-1,1]
                    arrays.append(pred.numpy())
                target=id_data["future"][[b[0] for b in candidates],[b[1] for b in candidates],0,-1,1]
                output_rows[use]=float(np.sqrt(np.mean((np.concatenate(arrays)-target)**2)))
            report["paraphrase_velocity_rmse"]=output_rows
        records.append(report)
    Artifacts(args.study).json("explicit_and_generated_wording.json",records)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--study",type=Path,required=True)
    run(cli.parse_args())
