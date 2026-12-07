"""Verified native offline W&B study, including checkpoint-step rollout media."""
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
from .report import read,mean


def main():
    p=argparse.ArgumentParser();p.add_argument("out",type=Path,nargs="?",default=RESULT)
    variants=p.add_mutually_exclusive_group()
    variants.add_argument("--scaling",action="store_true")
    variants.add_argument("--v7",action="store_true")
    variants.add_argument("--v8",action="store_true")
    a=p.parse_args()
    root=a.out.resolve()
    dest=root/"wandb";dest.mkdir(exist_ok=True)
    runtime=dest/".runtime";runtime.mkdir(exist_ok=True)
    for name in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR","WANDB_DIR"):
        os.environ[name]=str(runtime)
    os.environ.update(WANDB_MODE="offline",WANDB_SILENT="true")
    tempfile.tempdir=str(runtime)
    sys.modules.setdefault("pyarrow",None)
    import wandb
    project="formal-strategy-world-models"
    group="v8-executable-procedural-blueprints" if a.v8 else ("v7-environment-procedural-formalization" if a.v7 else (
           "v6.1-targeted-capacity-scaling" if a.scaling else "v6-active-blueprint-manipulation"))
    def new(label,config):
        return wandb.init(project=project,group=group,name=label,dir=str(runtime),mode="offline",config=config,
                          settings=wandb.Settings(disable_git=True,console="off",x_disable_stats=True))
    def bind(path):
        return wandb.Video(str(path),format="mp4") if path.suffix==".mp4" else wandb.Image(str(path))
    targeted=a.scaling or a.v7 or a.v8
    sources=[root] if targeted else [root/"pilot",root]
    if not targeted:
        sources.extend(p for p in (root/"efficiency"/"capacity",root/"efficiency"/"subset") if p.exists())
    all_runs=[(src,r) for src in sources for r in sorted((src/"runs").glob("*.json"))]
    inventory={}; timelines=[]; media_count=0
    partial=dest/"offline.tar.gz.part"
    def finish(w,tar,expected):
        folder=Path(w.dir).parent.resolve()
        w.finish()
        rec,=folder.glob("run-*.wandb")
        results=history(rec)
        actual={}
        for row in results:
            contents=[]
            for key,value in row.items():
                if key.endswith("/_type") and value in ("image-file","video-file"):
                    full=key.removesuffix("/_type")
                    contents.append((full,row[full+"/path"],row[full+"/sha256"]))
                elif isinstance(value,dict) and value.get("_type") in ("image-file","video-file"):
                    contents.append((key,value["path"],value["sha256"]))
            for key,part,wanted in contents:
                path=folder/"files"/part
                found=checksum(path)
                if found!=wanted: raise ValueError("W&B media file changed")
                actual[(int(row["_step"]),key)]=found
                inventory[f"wandb/{folder.name}/{path.relative_to(folder)}"]=found
        if actual!=expected:raise ValueError(f"W&B media step mismatch {sorted(actual)} vs {sorted(expected)}")
        tar.add(folder,arcname=f"wandb/{folder.name}")
        return [int(x["_step"]) for x in results]
    with tarfile.open(partial,"w:gz",compresslevel=3,dereference=True) as tar:
        for src,file in all_runs:
            r=read(file);cfg=r["config"]; label=cfg["id"]
            prefix="" if src==root else str(src.relative_to(root))+"/"
            run=new(prefix+label,cfg)
            run.summary["dataset_trajectories"]=cfg["available_trajectories"]
            run.summary["checkpoint"]=r["checkpoint"]
            run.summary["environment"]="V52 tabletop contact solver, 80 ms"
            if a.v8: run.summary["compiler_gate"]=read(root/"program_verification.json")
            elif a.v7: run.summary["compiler_gate"]=read(root/"compiler_verification.json")
            elif not a.scaling: run.summary["compiler_gate"]=read(root/"compiler_audit.json")
            metrics=(root/"evaluation"/f"pilot-{label}.json" if src==root/"pilot" else
                     src/"evaluation"/f"full-{label}.json")
            if a.v8: metrics=root/"evaluation"/f"verified-{cfg['seed']}.json"
            extension_file=root/"continuation"/"runs"/file.name
            extension=read(extension_file) if a.scaling and extension_file.exists() else None
            continuation_metrics=root/"continuation"/"evaluation"/f"full-{label}.json"
            def physical_metrics(path,phase):
                ev=read(path)
                for k in sorted({(q["suite"],q.get("mode","normal")) for q in ev["rows"]}):
                    subset=[q for q in ev["rows"] if (q["suite"],q.get("mode","normal"))==k]
                    run.summary[phase+"physical/"+"/".join(k)]={"success":mean(subset,"success"),
                        "n":len(subset),"terminal_violation":mean(subset,"terminal_violation")}
                run.summary[phase+"latency"]=ev["latency"]
            if metrics.exists(): physical_metrics(metrics,"matched/" if a.scaling else "")
            if extension:
                run.summary["continuation_checkpoint"]=extension["checkpoint"]
                physical_metrics(continuation_metrics,"continuation/")
            v_dir=src/"training_progress"/label
            expected={}
            timeline=extension["history"] if extension else r["history"]
            for item in timeline:
                step=item["step"]
                values={k:v for k,v in item.items() if type(v) in (int,float) and k!="step"}
                mp4=v_dir/f"step-{step:05d}.mp4"
                if mp4.exists():
                    key="training_progress/physical_rollout"
                    values[key]=bind(mp4)
                    expected[(step,key)]=checksum(mp4)
                run.log(values,step=step,commit=True)
            steps=finish(run,tar,expected)
            orig=[x["step"] for x in timeline]
            if steps!=orig: raise ValueError(f"Missing timeline for {label}: {steps} vs {orig}")
            timelines.append({"model":label,"stage":cfg["stage"],"steps":steps,"training_media":len(expected)})
            media_count+=len(expected)
            artifacts=[r["checkpoint"],*r["training_progress"]]
            if extension: artifacts.append(extension["checkpoint"])
            for item in artifacts:
                path=src/item["file"]
                digest=checksum(path)
                assert digest==item["sha256"]
                key=f"results/{path.relative_to(root)}"
                inventory[key]=digest
                tar.add(path,arcname=key)
        study_cfg=read(root/"configs"/"protocol.json") if targeted else read(root/"selection.json")
        study=new("Frozen evaluations and actual manipulation videos",{"protocol":study_cfg} if targeted
                  else {"selection":study_cfg})
        if targeted:
            study.summary["dataset"]=read(root/"dataset_manifest.json")["splits"]["train"]["sha256"]
            if a.v8:
                study.summary["allocation"]=(root/"slurm_accounting.tsv").read_text()
                qwen=read(root/"qwen/generation_records.json")
                study.summary["qwen"]={k:v for k,v in qwen.items() if k!="records"}
            else: study.summary["allocation"]=read(root/("completion-v7.json" if a.v7 else "completion-scaling.json"))
        expected={}
        for step,path in enumerate(sorted((root/"plots").glob("*.png"))+sorted((root/"media").glob("*.mp4"))):
            key=path.parent.name+"/"+path.stem
            study.log({key:bind(path)},step=step,commit=True)
            expected[(step,key)]=checksum(path)
        finish(study,tar,expected)
        media_count+=len(expected)
        for pattern in ("*.md","*.csv","*manifest.json","*selection.json","*audit.json","slurm_accounting.tsv"):
            for pth in root.glob(pattern):tar.add(pth,arcname=f"results/{pth.name}")
        if targeted:
            for relative in ("configs", "REPORT.html", "media/manifest.json", "continuation/evaluation/completion-full.json"):
                path=root/relative
                if path.exists(): tar.add(path,arcname=f"results/{relative}")
            if a.v7:
                for relative in ("programs", "compiler_verification.json", "plots/learning-curves.pdf"):
                    tar.add(root/relative,arcname=f"results/{relative}")
            if a.v8:
                for relative in ("programs","program_verification.json","qwen/generation_records.json","instruction_traces",
                                 "plots/learning-curves.pdf","interpreter_source"):
                    path=root/relative
                    for item in ([path] if path.is_file() else sorted(path.rglob("*"))):
                        if item.is_file():
                            key=f"results/{item.relative_to(root)}"
                            inventory[key]=checksum(item)
                            tar.add(item,arcname=key)
        else: tar.add(root/"main_data"/"dataset_manifest.json",arcname="results/main_dataset_manifest.json")
        file=dest/"inventory.json"
        file.write_text(json.dumps({"timelines":timelines,"checksums":inventory},indent=2)+"\n")
        tar.add(file,arcname="results/wandb_inventory.json")
    verified=set();native=0
    with tarfile.open(partial,"r|gz") as tar:
        for item in tar:
            if item.name.endswith(".wandb"):
                with tar.extractfile(item) as f:assert f.read(4)==b":W&B"
                native+=1
            if item.name in inventory:
                with tar.extractfile(item) as f:
                    h=hashlib.sha256()
                    for b in iter(lambda:f.read(2**20),b""):h.update(b)
                assert h.hexdigest()==inventory[item.name]
                verified.add(item.name)
    assert verified==inventory.keys() and native==len(all_runs)+1
    final=dest/"offline.tar.gz";partial.replace(final)
    receipt={"offline":True,"group":group,"project":project,"native_runs":native,"training_timelines":len(all_runs),
             "verified_media":media_count,"checksummed_checkpoint_and_media_items":len(verified),
             "file":"wandb/offline.tar.gz","sha256":checksum(final),"bytes":final.stat().st_size}
    (dest/"verified.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)
if __name__=="__main__":main()
