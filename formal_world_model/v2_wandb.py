"""Preserve official W&B offline training, evaluation, and media records for V2."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from .export_wandb import rollout_table
from .followup_wandb import native_sdk
from .v2_report import read

PROJECT="formal-strategy-world-models"
GROUP="uncertain-dynamics-neural-symbolic-v2"


def flat(value,prefix=""):
    entries={}
    for key,item in value.items():
        path=f"{prefix}/{key}" if prefix else key
        if isinstance(item,dict):
            entries.update(flat(item,path))
        elif item is not None and isinstance(item,(int,float,bool,str)):
            entries[path]=item
    return entries


@contextmanager
def native_run(sdk,root,bundle,name,settings):
    with sdk.init(project=PROJECT,group=GROUP,name=name,config=settings,mode="offline",dir=str(root),
                  settings=sdk.Settings(console="off",disable_git=True)) as run:
        yield run
        run_dir=Path(run.dir).parent.resolve()
    if run_dir.parent!=(root/"wandb").resolve() or not run_dir.name.startswith("offline-run-"):
        raise RuntimeError("Unexpected offline run storage")
    if len(list(run_dir.glob("run-*.wandb")))!=1:
        raise RuntimeError("Missing native W&B datastore")
    bundle.add(run_dir,arcname=f"wandb/{run_dir.name}")
    shutil.rmtree(run_dir)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    folder=p.parse_args().directory.resolve()
    conf,finish,runs=read(folder)
    marker=folder/"wandb-offline.verified.json"
    if marker.exists():
        raise FileExistsError(marker)
    root=folder/".runtime"/"wandb-v2"
    root.mkdir(parents=True,exist_ok=True)
    for name in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR"):
        os.environ[name]=str(root)
    tempfile.tempdir=str(root)
    sdk=native_sdk()
    sink=BytesIO()
    with tarfile.open(fileobj=sink,mode="w:gz",compresslevel=6) as bundle:
        for data in runs:
            seed=data["seed"]
            checkpoint=next(row for row in conf["trained_checkpoints"] if row["seed"]==seed)
            configuration={"seed":seed,**conf["configuration"],"validation_lambda":data["selected_lambda"],
                           "beta":checkpoint["beta"],"training_seconds":checkpoint["training_seconds"],
                           "parameters_combined":checkpoint["dynamics_and_shared_backbone_parameters"]+
                                                checkpoint["parameters_per_policy_head"]}
            with native_run(sdk,root,bundle,f"v2-seed-{seed}",configuration) as run:
                for line in (folder/f"training-{seed}.jsonl").read_text().splitlines():
                    record=json.loads(line)
                    run.log(flat(record,f"training/{record['stage']}"))
                for row in data["primary"]:
                    mode=row["mode"]["name"]
                    prefix=f"evaluation/{row['suite']}/{mode}"
                    run.log(flat({"noise":row["noise"],"physics":row["physics"],"mode":mode,
                                  "lambda":row["mode"]["strength"],**row["statistics"],**row["timing"]},prefix))
                for row in data["edits"]:
                    run.log(flat(row["statistics"],f"frozen_edits/{row['suite']}/{row['mode']['name']}"))
                for split,row in data["dynamics"].items():
                    for values in row["history"]:
                        run.log(flat(values,f"forecast/{split}/history_{values['history']}"))
                    for values in row["multistep_modal"]:
                        run.log(flat(values,f"forecast/{split}/horizon_{values['horizon']}"))
                for row in data["diversity"]:
                    run.log(flat(row["statistics"],f"diversity/{row['mode']['name']}"))
                for row in data["capability"]:
                    run.log(flat({**row["statistics"],"edit_success":row["edit_success"],"step":row["step"],
                                  **row["calibration"]},f"capability/{row['stage']}/{row['mode']['name']}"))
                run.summary["validation_guidance"]=data["validation"]
                run.summary["checkpoint_sha256"]=checkpoint["final"]["sha256"]
            print(f"Archived V2 seed {seed}",flush=True)
        with native_run(sdk,root,bundle,"v2-contribution-overview",
                        {"evaluation_job":finish["job"],"seeds":finish["seeds"],"oracle_privileged":True}) as run:
            with gzip.open(folder/"representative_rollouts.json.gz","rt") as stream:
                traces=list(json.load(stream).values())
            if traces:
                run.log({"representative_rollouts":rollout_table(sdk,traces)})
            for path in sorted(folder.glob("*.png")):
                run.log({path.stem:sdk.Image(str(path))})
            for path in sorted(folder.glob("*.gif")):
                run.log({path.stem:sdk.Video(str(path),format="gif")})
        for filename in ("metrics.csv","per_seed_metrics.csv","uncertainty_sweep.csv","capability_scaling.csv",
                         "guidance_ablation.csv","strategy_edit_results.csv","dynamics_calibration.csv",
                         "paired_effects.csv","diversity.csv","information_access_audit.md","checkpoint_manifest.json"):
            bundle.add(folder/filename,arcname=f"results/{filename}")
    blob=sink.getvalue()
    out=folder/"wandb-offline.tar.gz"
    temporary=out.with_suffix(".new")
    temporary.write_bytes(blob)
    temporary.replace(out)
    with tarfile.open(out,"r:gz") as archived:
        members=archived.getmembers()
        logs=[row for row in members if row.name.endswith(".wandb")]
        if len(logs)!=len(runs)+1 or any(archived.extractfile(log).read(4)!=b":W&B" for log in logs):
            raise ValueError("Invalid W&B run datastore")
        tables=sum("/media/table/" in row.name and row.name.endswith(".json") for row in members)
        media=sum("/media/" in row.name and row.name.endswith((".gif",".png")) for row in members)
        if not tables or media!=len(list(folder.glob("*.gif")))+len(list(folder.glob("*.png"))):
            raise ValueError("W&B archive is missing media or the representative table")
    digest=hashlib.sha256(blob).hexdigest()
    if hashlib.sha256(out.read_bytes()).hexdigest()!=digest:
        raise ValueError("W&B archive read-back checksum mismatch")
    marker.write_text(json.dumps({"archive":out.name,"sha256":digest,"runs":len(logs),
                                 "media_assets":media,"rollout_tables":tables,"project":PROJECT,"group":GROUP},indent=2)+"\n")


if __name__=="__main__":
    main()
