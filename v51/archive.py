"""Native offline W&B runs and independently verified semantic plot media."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

from v5.archive import history
from .report import gather,read,supplemental

PROJECT="formal-strategy-world-models"
GROUP="v5.1-compositional-semantic-learning"

def sha(path):
    dig=hashlib.sha256()
    with path.open("rb") as src:
        for b in iter(lambda:src.read(2**20),b""):
            dig.update(b)
    return dig.hexdigest()

def run_dir(official,stage):
    new=Path(official.dir).parent.resolve()
    official.finish()
    if new.parent!=(stage/"wandb").resolve() or not new.name.startswith("offline-run-"):
        raise ValueError("Unexpected SDK path")
    return new

def native(root):
    stores=list(root.glob("run-*.wandb"))
    if len(stores)!=1:
        raise ValueError(f"Missing native run record {root}")
    return history(stores[0])

def main():
    parse=argparse.ArgumentParser()
    parse.add_argument("out",type=Path)
    args=parse.parse_args()
    out=args.out.resolve()
    runs=[(out,item) for item in gather(out)]
    runs.extend(supplemental(out))
    dest=out/"wandb"
    dest.mkdir(exist_ok=True)
    stage=dest/".runtime"
    stage.mkdir(exist_ok=True)
    for name in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR","WANDB_DIR"):
        os.environ[name]=str(stage)
    os.environ.update(WANDB_MODE="offline",WANDB_SILENT="true")
    tempfile.tempdir=str(stage)
    # This archive uses no Arrow tables. Prevent an optional local Arrow/NumPy ABI mismatch.
    sys.modules.setdefault("pyarrow",None)
    import wandb
    def launch(name,config):
        return wandb.init(project=PROJECT,group=GROUP,name=name,dir=str(stage),mode="offline",config=config,
                          settings=wandb.Settings(disable_git=True,console="off",x_disable_stats=True))
    contents=[]
    checkpoints={}
    partial=dest/"offline.tar.gz.part"
    with tarfile.open(partial,"w:gz",compresslevel=3,dereference=True) as tar:
        for run_root,item in runs:
            cfg=item["config"]
            prefix="" if run_root==out else f"{run_root.name}/"
            session=launch(prefix+cfg["id"],cfg)
            for event in item["training"]:
                metrics={k:v for k,v in event.items() if type(v) in (int,float,bool)}
                for key,v in event["validation"].items():
                    if type(v) in (int,float): metrics[f"validation/{key}"]=v
                for key,v in event["validation"]["levels"].items(): metrics[f"curriculum/level_{key}"]=v
                if event["components"] is not None:
                    metrics.update({f"loss/{k}":v for k,v in zip(("total","answer","trace","structure","operator_local"),event["components"])})
                session.log(metrics,step=event["step"],commit=True)
            session.summary["heldout"]=item["summary"]
            by_task={}
            for row in item["metrics"]:
                condition=by_task.setdefault(row["split"],{})
                stat=condition.setdefault(row["task"],{"correct":0,"count":0,"absolute_error":0.})
                stat["correct"]+=row["correct"]
                stat["count"]+=1
                stat["absolute_error"]+=row["abs_error"]
            session.summary["heldout_by_task"]={k:{a:{"count":q["count"],"accuracy":q["correct"]/q["count"],
                "mae":q["absolute_error"]/q["count"]} for a,q in rows.items()} for k,rows in by_task.items()}
            session.summary["curriculum_progression"]=item["curriculum_progression"]
            session.summary["checkpoint"]=item["checkpoint"]
            session.summary["weight_hash_at_frozen_inference"]=item["weights_hash"]
            session.summary["train_seconds"]=item["train_seconds"]
            for group in ("composition","condition","depth"):
                path=run_root/"trace_examples"/f"{cfg['id']}-{group}.json"
                if path.is_file():
                    session.summary[f"examples/{group}"]=read(path)
            root=run_dir(session,stage)
            expected=[p["step"] for p in item["training"]]
            it=[p["_step"] for p in native(root)]
            if it!=expected:
                raise ValueError(f"Wrong optimizer timeline for {cfg['id']}: {it} vs {expected}")
            tar.add(root,arcname=f"wandb/{root.name}")
            checkpoint=item["checkpoint"]
            local=run_root/checkpoint["file"]
            if sha(local)!=checkpoint["sha256"]:
                raise ValueError(f"Checkpoint checksum failed: {local}")
            member=f"results/{local.relative_to(out)}"
            tar.add(local,arcname=member)
            checkpoints[member]=checkpoint["sha256"]
            contents.append({"run":prefix+cfg["id"],"record":root.name,"logged_optimizer_steps":it})
            print(f"Archived native {cfg['id']}",flush=True)
        session=launch("V5.1 study report and trace figures",{"dataset":read(out/"dataset_manifest.json")})
        pngs=sorted((out/"plots").glob("*.png"))+sorted((out/"trace_examples").glob("*.png"))
        for step,path in enumerate(pngs):
            session.log({f"{path.parent.name}/{path.stem}":wandb.Image(str(path))},step=step,commit=True)
        session.summary["split_audit"]=read(out/"split_audit.json")
        teacher=out/"qwen"/"qwen_teacher_raw.json"
        if teacher.is_file():
            session.summary["qwen_diagnostic"]=read(teacher)["execution"]
        timing=out/"qwen"/"teacher_timing.json"
        if timing.is_file():
            session.summary["qwen_diagnostic_timing"]=read(timing)
        root=run_dir(session,stage)
        images={}
        for row in native(root):
            for key,val in row.items():
                if key.endswith("/_type") and val=="image-file":
                    node=key.removesuffix("/_type")
                    image=root/"files"/row[node+"/path"]
                    digest=sha(image)
                    if digest!=row[node+"/sha256"]: raise ValueError(f"Image checksum failed: {image}")
                    images[f"wandb/{root.name}/files/"+row[node+"/path"]]=digest
                elif isinstance(val,dict) and val.get("_type")=="image-file":
                    image=root/"files"/val["path"]
                    digest=sha(image)
                    if digest!=val["sha256"]: raise ValueError(f"Image checksum failed: {image}")
                    images[f"wandb/{root.name}/files/"+val["path"]]=digest
        if len(images)!=len(pngs):
            raise ValueError("W&B report run misses figure media")
        tar.add(root,arcname=f"wandb/{root.name}")
        for src in (sorted(out.glob("*.md"))+sorted(out.glob("*.csv"))+sorted(out.glob("*.tsv"))+
                    sorted(out.glob("*manifest.json"))+list((out/"trace_examples").glob("*.json"))):
            tar.add(src,arcname=f"results/{src.relative_to(out)}")
        for name in ("split_audit.json","v5_data_audit.json","v5_overfit.json","v5_common_bridge.json",
                     "oracle_validation.json","qwen/teacher_setup.json","qwen/teacher_timing.json"):
            file=out/name
            if file.is_file(): tar.add(file,arcname=f"results/{name}")
        media=dest/"inventory.json"
        media.write_text(json.dumps({"runs":contents,"images":images,"checkpoints":checkpoints},indent=2)+"\n")
        tar.add(media,arcname="results/wandb_inventory.json")
    verified=set()
    verified_checkpoints=set()
    count=0
    with tarfile.open(partial,"r|gz") as tar:
        for entry in tar:
            if entry.name.endswith(".wandb"):
                with tar.extractfile(entry) as source:
                    if source.read(4)!=b":W&B": raise ValueError("Native signature mismatch")
                count+=1
            if entry.name in images:
                with tar.extractfile(entry) as source:
                    if hashlib.sha256(source.read()).hexdigest()!=images[entry.name]:
                        raise ValueError("Archived image byte mismatch")
                verified.add(entry.name)
            if entry.name in checkpoints:
                with tar.extractfile(entry) as source:
                    digest=hashlib.sha256()
                    for block in iter(lambda:source.read(2**20),b""):
                        digest.update(block)
                if digest.hexdigest()!=checkpoints[entry.name]:
                    raise ValueError("Archived checkpoint byte mismatch")
                verified_checkpoints.add(entry.name)
    if count!=len(runs)+1 or verified!=images.keys() or verified_checkpoints!=checkpoints.keys():
        raise ValueError("Incomplete W&B archive")
    final=dest/"offline.tar.gz"
    partial.replace(final)
    receipt={"project":PROJECT,"group":GROUP,"native_runs":count,"verified_figures":len(verified),
             "verified_checkpoints":len(verified_checkpoints),
             "directory":str(final.relative_to(out)),"sha256":sha(final),"bytes":final.stat().st_size,
             "sdk":wandb.__version__,"optimizer_step_mapping_verified":True,"offline":True}
    (dest/"verified.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)

if __name__=="__main__": main()
