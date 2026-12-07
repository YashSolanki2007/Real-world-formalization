"""Native W&B offline archive with checkpoint and reported media verification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

from v5.archive import checksum,history
from .data import RESULT
from .report import avg,read

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path,nargs="?",default=RESULT)
    root=p.parse_args().out.resolve()
    dest=root/"wandb"; dest.mkdir(exist_ok=True)
    staging=dest/".runtime"; staging.mkdir(exist_ok=True)
    for k in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DIR","WANDB_DATA_DIR","TMPDIR"):
        os.environ[k]=str(staging)
    tempfile.tempdir=str(staging)
    os.environ.update(WANDB_MODE="offline",WANDB_SILENT="true")
    sys.modules.setdefault("pyarrow",None)
    import wandb
    project="formal-strategy-world-models"
    group="v5.2-poc-active-blueprint-execution"
    runs=[read(p) for p in sorted((root/"runs").glob("*.json"))]
    verified_members={}
    audit=[]
    def new(label,cfg):
        return wandb.init(project=project,group=group,name=label,config=cfg,dir=str(staging),mode="offline",
                          settings=wandb.Settings(disable_git=True,console="off",x_disable_stats=True))
    def finish(run):
        directory=Path(run.dir).resolve().parent
        run.finish()
        native,=directory.glob("run-*.wandb")
        return directory,history(native)
    partial=dest/"offline.tar.gz.part"
    with tarfile.open(partial,"w:gz",compresslevel=3,dereference=True) as tar:
        for r in runs:
            c=r["config"]
            label=c.get("id",f"{c['architecture']}-s{c['seed']}-w{c['width']}")
            w=new(label,c)
            w.summary["physical_dataset"]=read(root/"dataset_manifest.json")["datasets"]
            event_path=root/"evaluation"/f"full-{label}.json"
            if event_path.is_file():
                raw=read(event_path)
                rows=raw["rows"]
                for k in sorted({(v["suite"],v["intervention"]) for v in rows}):
                    subset=[v for v in rows if (v["suite"],v["intervention"])==k]
                    w.summary[f"evaluation/{k[0]}/{k[1]}"]={"satisfaction":avg(subset,"satisfaction"),
                        "success":avg(subset,"success"),"count":len(subset),"tracking_error":avg(subset,"mae")}
                w.summary["latency"]=raw["latency"]
            for event in r["history"]:
                metrics={k:v for k,v in event.items() if isinstance(v,(float,int)) and k!="step"}
                w.log(metrics,step=event["step"],commit=True)
            w.summary["checkpoint"]=r["checkpoint"]
            d,rows=finish(w)
            steps=[a["_step"] for a in rows]
            if steps!=[a["step"] for a in r["history"]]: raise ValueError(f"Corrupt timeline for {label}")
            tar.add(d,arcname=f"wandb/{d.name}")
            path=root/r["checkpoint"]["file"]
            if checksum(path)!=r["checkpoint"]["sha256"]: raise ValueError("Checkpoint digest failed")
            key=f"results/{path.relative_to(root)}"
            tar.add(path,arcname=key)
            verified_members[key]=r["checkpoint"]["sha256"]
            audit.append({"model":label,"steps":steps,"native":d.name})
        chart=new("Frozen simulation comparisons",{"offline":True})
        media=sorted((root/"plots").glob("*.png"))+sorted((root/"media").glob("*.mp4"))
        for step,path in enumerate(media):
            obj=wandb.Image(str(path)) if path.suffix==".png" else wandb.Video(str(path),format="mp4")
            chart.log({f"{path.parent.name}/{path.stem}":obj},step=step,commit=True)
        chart.summary["compute"]=read(root/"selection.json")
        d,rows=finish(chart)
        added=0
        for row in rows:
            for key,value in row.items():
                if key.endswith("/_type") and value in ("image-file","video-file"):
                    stem=key.removesuffix("/_type")
                    path=d/"files"/row[stem+"/path"]
                    digest=checksum(path)
                    if digest!=row[stem+"/sha256"]: raise ValueError("W&B stored media mismatch")
                    verified_members[f"wandb/{d.name}/{path.relative_to(d)}"]=digest
                    added+=1
                if isinstance(value,dict) and value.get("_type") in ("image-file","video-file"):
                    path=d/"files"/value["path"]
                    digest=checksum(path)
                    if digest!=value["sha256"]: raise ValueError("W&B stored media mismatch")
                    verified_members[f"wandb/{d.name}/{path.relative_to(d)}"]=digest
                    added+=1
        if added!=len(media): raise ValueError("W&B dropped media")
        tar.add(d,arcname=f"wandb/{d.name}")
        for pat in ("*.md","*.csv","*manifest.json","*audit.json","slurm_accounting.tsv"):
            for f in root.glob(pat): tar.add(f,arcname=f"results/{f.name}")
        receipt=dest/"inventory.json"
        receipt.write_text(json.dumps({"training_runs":audit,"verified_members":verified_members},indent=2)+"\n")
        tar.add(receipt,arcname="results/wandb_inventory.json")
    members=set()
    native=0
    with tarfile.open(partial,"r|gz") as tar:
        for m in tar:
            if m.name.endswith(".wandb"):
                with tar.extractfile(m) as src:
                    if src.read(4)!=b":W&B": raise ValueError("Missing native W&B record")
                native+=1
            if m.name in verified_members:
                with tar.extractfile(m) as src:
                    digest=hashlib.sha256()
                    for data in iter(lambda:src.read(2**20),b""): digest.update(data)
                if digest.hexdigest()!=verified_members[m.name]: raise ValueError("Archive media or checkpoint corruption")
                members.add(m.name)
    if native!=len(runs)+1 or members!=verified_members.keys(): raise ValueError("Broken archive inventory")
    final=dest/"offline.tar.gz"
    partial.replace(final)
    report={"project":project,"group":group,"offline":True,"native_runs":native,
            "step_timelines_verified":len(runs),"media_verified":len(media),"checkpoints_verified":len(runs),
            "archive":"wandb/offline.tar.gz","sha256":checksum(final),"bytes":final.stat().st_size}
    (dest/"verified.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
if __name__=="__main__": main()
