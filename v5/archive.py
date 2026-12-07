"""Native offline W&B records with media digest and optimizer-step verification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from .report import load,mean,read,select

def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda:stream.read(2**20),b""):
            h.update(part)
    return h.hexdigest()

def history(path):
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore
    store=DataStore()
    store.open_for_scan(str(path))
    rows=[]
    try:
        while True:
            data=store.scan_data()
            if data is None: break
            item=Record()
            item.ParseFromString(data)
            if item.HasField("history"):
                rows.append({i.key or "/".join(i.nested_key):json.loads(i.value_json) for i in item.history.item})
    finally:
        store.close()
    return rows

def collect(session,expected,staging,tar,listed):
    root=Path(session.dir).parent.resolve()
    session.finish()
    if root.parent!=(staging/"wandb").resolve() or not root.name.startswith("offline-run-"):
        raise RuntimeError("Unexpected W&B native output")
    native=next(root.glob("run-*.wandb"))
    found={}
    for row in history(native):
        videos={key:item for key,item in row.items() if isinstance(item,dict) and item.get("_type")=="video-file"}
        for key,value in row.items():
            if key.endswith("/_type") and value=="video-file":
                stem=key.removesuffix("/_type")
                videos[stem]={f:row[f"{stem}/{f}"] for f in ("path","sha256")}
        for key,item in videos.items():
            i=int(row["_step"]),key
            media=root/"files"/item["path"]
            digest=checksum(media)
            if digest!=item["sha256"] or digest!=expected[i]["sha256"]:
                raise ValueError("Media integrity mismatch")
            found[i]=media
            listed.append({**expected[i],"key":key,"step":i[0],"wandb_run":root.name,
                           "archive_file":str(Path("wandb")/root.name/"files"/item["path"])})
    if found.keys()!=expected.keys():
        raise RuntimeError("Offline W&B records do not match expected files or training steps")
    tar.add(root,arcname=f"wandb/{root.name}")
    shutil.rmtree(root)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    out=p.parse_args().output.resolve()
    dest=out/"wandb"; dest.mkdir(exist_ok=True)
    staging=dest/".staging"; staging.mkdir(exist_ok=True)
    for k in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR","WANDB_DIR"):
        os.environ[k]=str(staging)
    os.environ.update({"WANDB_SILENT":"true","WANDB_MODE":"offline"})
    tempfile.tempdir=str(staging)
    import wandb
    models,references=load(out)
    expected=[]
    temp=dest/"offline.tar.gz.part"
    def run(name,config):
        return wandb.init(project="formal-strategy-world-models",group="v5-semantic-blueprint-execution",
            name=name,dir=str(staging),config=config,mode="offline",
            settings=wandb.Settings(disable_git=True,console="off",x_disable_stats=True))
    def video(file,key,step,book):
        book[step,key]={"sha256":checksum(file),"local_file":str(file.relative_to(out))}
        return wandb.Video(str(file),format=file.suffix[1:])
    with tarfile.open(temp,"w:gz",compresslevel=3) as tar:
        for r in models:
            cfg=r["config"]
            a,s=cfg["architecture"],cfg["seed"]
            session=run(f"V5-{a}-{s}",{**cfg,"parameters":r["parameters"]})
            files={}
            for row in r["epochs"]:
                step=row["optimizer_step"]
                values={k:v for k,v in row.items() if type(v) in (int,float,bool)}
                for case in row["rendered"]:
                    file=out/"training_progress"/a/f"s{s}"/f"epoch_{row['epoch']:03d}"/f"{case}.gif"
                    key=f"training_progress/{case}"
                    values[key]=video(file,key,step,files)
                session.log(values,step=step)
            session.summary["semantic_pre"]=r["semantic_pre"]
            session.summary["semantic_post"]=r["semantic_post"]
            session.summary["checkpoint_manifest"]=r["checkpoints"]
            session.summary["frozen_hash"]=r["weights_sha256_before_and_after"]
            session.summary["semantic_wall_seconds"]=r["semantic_wall_seconds"]
            session.summary["parameters"]=r["parameters"]
            session.summary["gpu_peak_mib"]=r.get("gpu_peak_mib")
            session.summary["total_wall_seconds"]=r["wall_seconds"]
            for case in sorted({x["test"] for x in r["metrics"]}):
                q=select(r["metrics"],test=case,assignment_enforced=False)
                session.summary["evaluation/"+case]={k:mean(q,k) for k in ("satisfaction","rmse","mae","success")}
            collect(session,files,staging,tar,expected)
            print(f"Archived {a} seed {s}",flush=True)
        session=run("V5-study-artifacts",{"dataset":read(out/"dataset_manifest.json")})
        fo={}
        presentations=sorted((out/"media").rglob("*.gif"))+sorted((out/"media"/"comparisons").glob("*.mp4"))
        for step,media in enumerate(presentations):
            key="rollouts/"+str(media.relative_to(out/"media")).replace(".","-")
            session.log({key:video(media,key,step,fo)},step=step)
        for r in references:
            session.summary["reference/"+r["architecture"]]=mean(r["metrics"],"success")
        collect(session,fo,staging,tar,expected)
        for path in sorted(out.glob("*.csv"))+sorted(out.glob("*.md"))+sorted(out.glob("*.tsv"))+sorted(out.glob("*manifest.json")):
            tar.add(path,arcname=f"results/{path.name}")
        for path in sorted((out/"configs").glob("*.json")): tar.add(path,arcname=f"results/configs/{path.name}")
        index=dest/"media-index.json"
        index.write_text(json.dumps(expected,indent=2)+"\n")
        tar.add(index,arcname="results/media-index.json")
    byfile={m["archive_file"]:m for m in expected}
    seen=set()
    datastores=0
    with tarfile.open(temp,"r|gz") as tar:
        for member in tar:
            if member.name.endswith(".wandb"):
                with tar.extractfile(member) as chunk:
                    if chunk.read(4)!=b":W&B": raise ValueError("Invalid native datastore")
                datastores+=1
            if member.name in byfile:
                with tar.extractfile(member) as stream:
                    h=hashlib.sha256()
                    for part in iter(lambda:stream.read(2**20),b""): h.update(part)
                if h.hexdigest()!=byfile[member.name]["sha256"]:
                    raise ValueError("Media CRC mismatch within archive")
                seen.add(member.name)
    if datastores!=len(models)+1 or seen!=byfile.keys():
        raise ValueError("Native archive does not include all runs and periodical media")
    final=dest/"offline.tar.gz"
    temp.replace(final)
    marker={"native_records":datastores,"media":len(expected),"periodic_media":sum(
        r["key"].startswith("training_progress/") for r in expected),"sha256":checksum(final),
        "verified_media_and_optimizer_steps":True,"bytes":final.stat().st_size,"sdk":wandb.__version__}
    (dest/"verified.json").write_text(json.dumps(marker,indent=2)+"\n")
    print(json.dumps(marker),flush=True)

if __name__=="__main__":
    main()
