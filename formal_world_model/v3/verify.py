"""Check deliverable hashes, native run inventory, and serialized inference evidence."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from PIL import Image

from .report import load,read


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for b in iter(lambda:fp.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    manifest=load(folder/"checkpoint_manifest.json")["runs"]
    train,evaluation=read(folder)
    assert len(manifest)==len(train)==len(evaluation)
    main_weights=0
    for run in manifest:
        for ckpt in [run["final"],*run["intermediate"]]:
            name=folder/ckpt["file"]
            assert name.stat().st_size==ckpt["bytes"] and sha(name)==ckpt["sha256"] and ckpt["load_verified"]
            main_weights+=1
    extra=load(folder/"extended_complete.json")["checkpoints"] if (folder/"extended_complete.json").exists() else []
    for item in extra:
        detail=item["checkpoint"]
        name=folder/"extended_budget"/str(item["steps"])/detail["file"]
        assert name.stat().st_size==detail["bytes"] and sha(name)==detail["sha256"] and detail["load_verified"]
    artifacts=("REPORT.md","training_procedure.md","formal_language_spec.md","architecture.md",
               "information_access_audit.md","dataset_manifest.json","metrics.csv","capacity_scaling.csv",
               "sample_efficiency.csv","compositional_generalization.csv","frozen_program_edits.csv",
               "conditioning_ablations.csv","inference_efficiency.csv","checkpoint_manifest.json")
    assert all((folder/a).stat().st_size>0 for a in artifacts)
    media={}
    for f in [*folder.glob("*.png"),*folder.glob("*.gif")]:
        with Image.open(f) as im:
            media[f.name]={"frames":getattr(im,"n_frames",1),"size":list(im.size)}
            im.verify()
    wb=load(folder/"wandb-offline.verified.json")
    assert wb["media_assets"]==len(media)
    assert sha(folder/wb["archive"])==wb["sha256"]
    with tarfile.open(folder/wb["archive"],"r:gz") as archive:
        files=[m for m in archive if m.name.endswith(".wandb")]
        assert len(files)==wb["native_runs"]==len(manifest)+len(extra)+1
    examples=load(folder/"training_examples.json.gz")
    traces=load(folder/"representative_rollouts.json.gz")
    if not {"D-success","D-failure"}.issubset(traces):
        raise ValueError("Expected both successful and failed executed-program rollouts")
    for example in traces.values():
        n=len(example["actions"])
        assert n==len(example["conditions"])==len(example["probabilities"])==len(example["events"])
        assert len(example["states"])==n+1
        assert all(abs(sum(p)-1)<1e-4 for p in example["probabilities"])
    chosen=traces["D-success"]
    rows=[
        "# Observed V3 example",
        "The saved training record and inference log below come from simulator execution.",
        "## Annotated demonstration",
        "    "+examples["full_task"][0]["source"],
        f"The recorded condition fields were {examples['full_task'][0]['condition']}. The expert action was "
        f"{examples['full_task'][0]['expert_action']} and the actual event code was {examples['full_task'][0]['actual_event']}.",
        "## Successful execution trace",
        "    "+chosen["source"],
        "| Step | Program counter | Operation ID | Target tile | Chosen action | Neural probabilities in action order | Actual event |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    different=[]
    prev=None
    for i,c in enumerate(chosen["conditions"]):
        if prev!=c["pc"] or i==len(chosen["conditions"])-1:
            different.append(i)
            prev=c["pc"]
    for i in different[:18]:
        c=chosen["conditions"][i]
        values=", ".join(f"{q:.3f}" for q in chosen["probabilities"][i])
        rows.append(f"| {i} | {c['pc']} | {c['op']} | {c['target']} | {chosen['actions'][i]} | {values} | {chosen['events'][i]} |")
    rows.extend(["","The compressed files contain the full categorical input, public observations, conditions, and outputs.",
                 "The action order is up, down, left, right, pick, drop, stay. Tile IDs use row-major coordinates."])
    (folder/"observed_examples.md").write_text("\n".join(rows)+"\n")
    sources={str(path):sha(path) for path in sorted(Path("formal_world_model/v3").glob("*.py"))}
    for script in ("v3_train.slurm","v3_eval.slurm","v3_extended.slurm","v3_finalize.slurm"):
        sources[script]=sha(Path(script))
    (folder/"source_manifest.json").write_text(json.dumps(sources,indent=2)+"\n")
    result={"primary_and_pilot_runs":len(manifest),"checkpoint_files":main_weights+len(extra),
            "supplemental_runs":len(extra),"checkpoint_hashes_verified":True,
            "native_wandb_runs":len(files),"visuals":media,"actual_traces":sorted(traces),"delivered_files":list(artifacts)}
    (folder/"artifact_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
