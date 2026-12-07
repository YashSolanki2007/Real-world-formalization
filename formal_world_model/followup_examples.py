"""Verify sampled edit replay and add an explicitly separate greedy edit control."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import evaluation_splits, train_data
from .environment import fingerprint
from .evaluate import details, trace_record
from .followup import checkpoint_model, compress
from .followup_eval import ScoreBank, Setting, bootstrap, edit_result, rollout
from .followup_report import load_results
from .run_experiments import validation_set
from .train import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--original", type=Path, default=Path("results/main"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    folder, original = args.folder, args.original
    manifest, runs = load_results(folder)
    start = json.loads((original/"manifest.json").read_text())
    train, fingerprints = train_data(start["train_trajectories"], 11, seed=start["dataset_seed"], workers=args.workers)
    del train
    _, seen = validation_set(start["validation_trajectories"], fingerprints)
    _, pairs = evaluation_splits(start["test_episodes_per_split"], start["pairs_per_edit"],
                                  seed=start["test_seed"], seen=seen)
    pairs_flat = [(name,pair) for name, cases in pairs.items() for pair in cases]
    with gzip.open(folder/"episode_index.json.gz","rt") as stream:
        known = json.load(stream)["edit"]
    if any(item["layout_sha256"] != hashlib.sha256(repr(fingerprint(pair.original.layout)).encode()).hexdigest()
           or item["seed"] != pair.original.seed for item, (_,pair) in zip(known, pairs_flat)):
        raise ValueError("Greedy editing used a different layout sequence")
    with gzip.open(folder/"representative_rollouts.json.gz","rt") as stream:
        traces = json.load(stream)
    left = [p.original for _,p in pairs_flat]
    right = [p.edited for _,p in pairs_flat]
    p = start["pairs_per_edit"]
    blocks = [np.arange(i*p,(i+1)*p) for i in range(len(pairs))]
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(max(1,min(4,args.workers)))
    device = torch.device("cuda")
    model = checkpoint_model(start["architecture"], original/"primary-D-1741-full.pt",1741,device)
    bank = ScoreBank()
    modes = [Setting("U",None,3,1), Setting("D",1741,0,0), Setting("D",1741,1,1), Setting("D",1741,3,1)]
    sample_out, result = {}, []
    for mode in modes:
        policy = None if mode.model == "U" else model
        for sampled in (True,False):
            before, _, i0 = rollout(left,mode,policy,bank, sample=sampled,seed=354,edit_group_size=p,record_initial=True)
            after, _, i1 = rollout(right,mode,policy,bank, sample=sampled,seed=354,edit_group_size=p,record_initial=True)
            rows = [edit_result(a,b) for a,b in zip(before,after)]
            if sampled:
                ref = runs[mode.key]["outcomes"]["edit"]
                found = "".join(str(int(row["success"])) for row in rows)
                if found != ref["success"]:
                    raise ValueError(f"Sampled strategy edit replay diverged for {mode.key}")
                sample_out[mode.key] = before,after,i0,i1,rows
            result.append({"mode":mode.key, "evaluation":"sampled" if sampled else "greedy",
                           **{key: bootstrap([row[key] for row in rows],blocks=blocks) for key in
                              ("success","original_success","unchanged_invariant_retention","appropriate_change")}})
    write_json(folder/"edited_rollout_selection.json",result)
    u = sample_out[modes[0].key]
    d = sample_out[modes[1].key]
    h = sample_out[modes[3].key]
    have = {record["type"] for record in traces}
    for label, source, required in (
            ("symbolic-only-failure",u,lambda a,b,c:not a),
            ("hybrid-only-success",h,lambda a,b,c:c and not a and not b),
            ("hybrid-failure-symbolic-success",h,lambda a,b,c:a and not c)):
        if label in have:
            continue
        for side, name in ((1,"edited"),(0,"original")):
            found = next((i for i,(ua,da,ha) in enumerate(zip(u[side],d[side],h[side]))
                          if required(*(details(out)["success"] for out in (ua,da,ha)))),None)
            if found is not None:
                trace = trace_record(source[side][found],label)
                trace.update(type=label,initial_action=source[side+2][found],
                             note=f"sampled {name} strategy in {pairs_flat[found][0]}",
                             comparison_outcomes={name:details(out[side][found])["success"]
                                                  for name,out in (("symbolic",u),("neural",d),("hybrid",h))})
                traces.append(trace)
                break
    compress(folder/"representative_rollouts.json.gz",traces)
    manifest["representative_types"] = [r["type"] for r in traces]
    write_json(folder/"manifest.json",manifest)


if __name__ == "__main__":
    main()
