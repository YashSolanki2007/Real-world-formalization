"""Replay timed V4 data into native W&B runs and verify the portable archive."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from formal_world_model.followup_wandb import native_sdk

from .report import load_study,mean_rows,read,selected

PROJECT="formal-strategy-world-models"
GROUP="v4-formal-conditioned-locomotion"


def checksum(file):
    state=hashlib.sha256()
    with file.open("rb") as f:
        for data in iter(lambda:f.read(8*2**20),b""):
            state.update(data)
    return state.hexdigest()


def native_history(path):
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    store=DataStore()
    store.open_for_scan(str(path))
    try:
        items=[]
        while (raw:=store.scan_data()) is not None:
            record=Record()
            record.ParseFromString(raw)
            if record.HasField("history"):
                items.append({i.key or "/".join(i.nested_key):json.loads(i.value_json) for i in record.history.item})
        return items
    finally:
        store.close()


@contextmanager
def native_run(sdk,staging,archive,inventory,name,config):
    with sdk.init(project=PROJECT,group=GROUP,name=name,mode="offline",dir=str(staging),
                  config=config,settings=sdk.Settings(console="off",disable_git=True)) as run:
        expected={}
        yield run,expected
        root=Path(run.dir).parent.resolve()
    if root.parent!=(staging/"wandb").resolve() or not root.name.startswith("offline-run-"):
        raise ValueError(f"Unexpected SDK directory {root}")
    data=list(root.glob("run-*.wandb"))
    if len(data)!=1:
        raise ValueError(f"Native datastore missing in {root}")
    histories=native_history(data[0])
    actual={}
    for row in histories:
        for key,val in row.items():
            if not isinstance(val,dict) or val.get("_type")!="video-file":
                continue
            step=int(row["_step"])
            path=root/"files"/val["path"]
            if not path.is_file() or checksum(path)!=val.get("sha256"):
                raise ValueError(f"Native asset checksum mismatch for {path}")
            actual[step,key]=(val["path"],val["sha256"])
    if set(actual)!=set(expected):
        raise ValueError(f"Wrong recording keys or optimizer steps for {name}. Missing {set(expected)-set(actual)}; extra {set(actual)-set(expected)}.")
    for key,(source,source_sha) in expected.items():
        saved,digest=actual[key]
        if digest!=source_sha:
            raise ValueError(f"W&B media bytes differ from {source}")
        archive_name=f"wandb/{root.name}/files/{saved}"
        inventory.append({"run":name,"step":key[0],"media_key":key[1],"source":source,
                          "archive_path":archive_name,"sha256":digest})
    archive.add(root,arcname=f"wandb/{root.name}")
    shutil.rmtree(root)


def video(sdk,root,use,key,path,step):
    use[step,key]=(str(path.relative_to(root)),checksum(path))
    return sdk.Video(str(path),format=path.suffix[1:])


def run_payload(r,step):
    values={k:v for k,v in step.items() if type(v) in (int,float,bool)}
    for case,row in step["conditions"].items():
        values.update({f"validation/{case}/{k}":v for k,v in row.items() if v is not None})
    values["training_transitions"]=r["config"]["transitions"]
    values["parameters"]=r["parameters"]
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    out=p.parse_args().output.resolve()
    if (out/"wandb-offline.verified.json").exists():
        print("Previously verified W&B archive retained",flush=True)
        return
    records=load_study(out)
    staging=out/".runtime"/"wandb-v4"
    staging.mkdir(parents=True,exist_ok=True)
    for key in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR","WANDB_DIR"):
        os.environ[key]=str(staging)
    tempfile.tempdir=str(staging)
    sdk=native_sdk()
    filename="wandb-offline.tar.gz"
    draft=out/(filename+".new")
    expected=[]
    teacher=read(out/"teacher.json")
    examples=read(out/"formal_program_examples.json")
    quantities=read(out/"evaluation_complete.json")
    with tarfile.open(draft,"w:gz",compresslevel=3) as archive:
        for r in records:
            if not r["run"]:
                continue
            cfg={**r["config"],"parameters":r["parameters"],
                 "procedural_teacher_search_steps":teacher["total_simulator_interactions"]}
            with native_run(sdk,staging,archive,expected,r["id"],cfg) as (run,inventory):
                for event in r["run"]["epochs"]:
                    step=event["optimizer_step"]
                    payload=run_payload(r,event)
                    for m in event["media"]:
                        path=out/m["path"]
                        key=f"training_progress/{path.parent.name}"
                        payload[key]=video(sdk,out,inventory,key,path,step)
                    run.log(payload,step=step)
                run.summary["teacher_search_steps"]=teacher["total_simulator_interactions"]
                run.summary["estimated_linear_training_flops"]=r["run"]["estimated_training_flops"]
                run.summary["best_validation"]=r["run"]["best"]
                for case in sorted({m["condition"] for m in r["metrics"]}):
                    run.summary["test/"+case]=mean_rows(selected(r["metrics"],case))
                if r.get("timing"):
                    run.summary["inference"]=r["timing"]
                if r.get("interventions"):
                    run.summary["interventions"]=r["interventions"]
            print(f"W&B archived {r['id']}",flush=True)
        with native_run(sdk,staging,archive,expected,"study-media-and-provenance",{"programs":examples}) as (run,inventory):
            run.summary["teacher_search_steps"]=teacher["total_simulator_interactions"]
            run.summary["rl_reference"]=quantities["rl_reference"]
            run.summary["teacher_nominal_speeds"]=teacher["nominal_test_speeds"]
            for r in records:
                if r["run"] is None:
                    for case in ("nominal","unfamiliar","standard_return","edited"):
                        run.summary[f"{r['id']}/{case}"]=mean_rows(selected(r["metrics"],case))
            artifacts=sorted(path for path in (out/"media").glob("*") if path.suffix in (".mp4",".gif"))
            artifacts+=sorted((out/"training_progress"/"comparisons").glob("*.mp4"))
            for step,path in enumerate(artifacts):
                key=f"rollouts/{path.stem}-{path.suffix[1:]}"
                run.log({key:video(sdk,out,inventory,key,path,step)},step=step)
        for file in sorted(out.glob("*.csv"))+sorted(out.glob("*.md")):
            archive.add(file,arcname=f"results/{file.name}")
        for name in ("environment.json","dataset_manifest.json","formal_program_examples.json","teacher.json","cpg_reference.json",
                      "software_versions.json","dataset_generation_accounting.json","demonstration_residual_profile.json","selection.json",
                     "checkpoint_manifest.json","training_complete.json","evaluation_complete.json"):
            archive.add(out/name,arcname=f"results/{name}")
        archive.add(out/"training_progress"/"metrics.csv",arcname="results/training_progress/metrics.csv")
        provenance=out/"wandb-media-index.json"
        provenance.write_text(json.dumps(expected,indent=2)+"\n")
        archive.add(provenance,arcname="results/wandb-media-index.json")

    period=[item for item in expected if item["media_key"].startswith("training_progress/")]
    required=sum(len(e["media"]) for r in records if r["run"] for e in r["run"]["epochs"])
    if len(period)!=required:
        raise ValueError("Periodic W&B media count disagrees with training manifests")
    by_file={m["archive_path"]:m for m in expected}
    matches=set()
    datastores=0
    with tarfile.open(draft,"r|gz") as archive:
        for item in archive:
            if item.name.endswith(".wandb"):
                with archive.extractfile(item) as f:
                    if f.read(4)!=b":W&B":
                        raise ValueError(f"Unrecognized datastore {item.name}")
                    datastores+=1
            if item.name in by_file:
                with archive.extractfile(item) as f:
                    token=hashlib.sha256()
                    while (chunk:=f.read(2**20)):
                        token.update(chunk)
                if token.hexdigest()!=by_file[item.name]["sha256"]:
                    raise ValueError(f"Archive media checksum mismatch {item.name}")
                matches.add(item.name)
    if datastores!=len([r for r in records if r["run"]])+1 or len(matches)!=len(by_file):
        raise ValueError("Native archive is missing one or more runs or recordings")
    path=out/filename
    draft.replace(path)
    marker={"archive":filename,"bytes":path.stat().st_size,"sha256":checksum(path),"runs":datastores,
            "periodic_media":len(period),"rollout_and_comparison_media":len(expected)-len(period),
            "verified_native_step_mapping":True,"verified_all_media_hashes":True,"project":PROJECT,"group":GROUP,
            "media_index":"wandb-media-index.json","mode":"offline"}
    (out/"wandb-offline.verified.json").write_text(json.dumps(marker,indent=2)+"\n")
    print(json.dumps(marker),flush=True)


if __name__=="__main__":
    main()
