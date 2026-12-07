"""Write and verify a compact native offline W&B archive for every V3 run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile

from ..followup_wandb import native_sdk,offline_run
from ..v2_wandb import flat
from .report import load,read

PROJECT="formal-strategy-world-models"
GROUP="v3-executable-formal-conditioning"


def trim_trace(trace):
    pick=list(range(0,len(trace["actions"]),max(1,len(trace["actions"])//10)))[:12]
    examples=[{"step":i,"condition":trace["conditions"][i],"neural_probabilities":trace["probabilities"][i],
               "action":trace["actions"][i],"event":trace["events"][i]} for i in pick]
    return [trace["key"],trace["source"],trace["success"],trace["violation"],
            json.dumps(examples,separators=(",",":"))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    out=p.parse_args().folder.resolve()
    marker=out/"wandb-offline.verified.json"
    if marker.exists():
        old=load(marker)
        if hashlib.sha256((out/old["archive"]).read_bytes()).hexdigest()==old["sha256"]:
            print("V3 offline archive already verified",flush=True)
            return
    train,test=read(out)
    runtime=out/".runtime"/"wandb-v3"
    runtime.mkdir(parents=True,exist_ok=True)
    for name in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR"):
        os.environ[name]=str(runtime)
    tempfile.tempdir=str(runtime)
    sdk=native_sdk()
    manifest={"wandb_project":PROJECT,"wandb_group":GROUP}
    extended=load(out/"extended_complete.json")["checkpoints"] if (out/"extended_complete.json").exists() else []
    archive_name=out/"wandb-offline.tar.gz"
    draft=out/"wandb-offline.tar.gz.new"
    with tarfile.open(draft,"w:gz",compresslevel=5) as bundle:
        for index,(name,fit) in enumerate(train.items(),start=1):
            run_metrics=test[name]
            metadata=fit["configuration"]|{"parameters":fit["parameters"],"seed":fit["configuration"]["seed"],
                "training_flops":fit["training_flop_estimate"],"unique_transitions":fit["seen_training_transitions"]}
            with offline_run(sdk,bundle,runtime,manifest,name,metadata) as tracker:
                for row in fit["training"]:
                    tracker.log(flat(row,"training"))
                tracker.log(flat(fit["validation"],"validation"))
                tracker.log(flat(fit["validation_rollout"],"validation_rollout"))
                for row in run_metrics["rows"]+run_metrics["intermediate"]:
                    path=f"rollout/{row['stage']}/{row['suite']}/{row['intervention']}"
                    tracker.log(flat({"noise":row["noise"],"held_out_physics":row["held_physics"],
                        "independent_physics":row["independent_physics"],
                        **{k:v for k,v in row["metrics"].items() if not isinstance(v,list)},**row["timing"]},path))
                for row in run_metrics["edits"]:
                    tracker.log(flat({"noise":row["noise"],"held_out_physics":row["held_physics"],
                        **row["metrics"]},"edits"))
                for row in run_metrics["latency"]:
                    tracker.log(flat(row,"latency"))
                tracker.log(flat(run_metrics["teacher"],"teacher_states"))
                tracker.log(flat(run_metrics["condition_sensitivity"],"condition_sensitivity"))
                tracker.summary["checkpoint_sha256"]=fit["final"]["sha256"]
            if index%15==0: print(f"Archived {index}/{len(train)} configurations",flush=True)
        for overview in extended:
            root=out/"extended_budget"/str(overview["steps"])
            name=overview["name"]
            recorded=load(root/f"run-{name}.json")
            data=load(root/f"eval-{name}.json.gz")
            config=overview["config"]|{"supplemental":True,"parameters":recorded["parameters"]}
            with offline_run(sdk,bundle,runtime,manifest,f"{name}-{overview['steps']}",config) as tracker:
                for row in recorded["training"]:
                    tracker.log(flat(row,"training"))
                tracker.log(flat(recorded["validation"],"validation"))
                for row in data["rows"]:
                    tracker.log(flat({"noise":row["noise"],"held_out_physics":row["held_physics"],
                                      **row["metrics"]},f"eval/{row['suite']}"))
                for row in data["latency"]:
                    tracker.log(flat(row,"latency"))
                tracker.summary["checkpoint_sha256"]=overview["checkpoint"]["sha256"]
        if extended:
            bundle.add(out/"extended_complete.json",arcname="metrics/extended_checkpoint_manifest.json")
        with offline_run(sdk,bundle,runtime,manifest,"v3-experiment-overview",
                         {"evaluation_job":load(out/"evaluation_complete.json")["job"]}) as tracker:
            traces=load(out/"representative_rollouts.json.gz")
            tracker.log({"actual_rollouts":sdk.Table(columns=["program_key","program","success","violation",
                         "operation_and_neural_outputs"],data=[trim_trace(t) for t in traces.values()])})
            for path in sorted(out.glob("*.png")):
                tracker.log({path.stem:sdk.Image(str(path))})
            for path in sorted(out.glob("*.gif")):
                tracker.log({path.stem:sdk.Video(str(path),format="gif")})
            for row in load(out/"oracle.json.gz"):
                tracker.log(flat({"suite":row["suite"],"noise":row["noise"],"held_physics":row["held_physics"],
                                  "independent":row["independent_physics"],**row["metrics"]},"privileged_oracle"))
            tracker.summary["invalid_program_controls"]=len(load(out/"dataset_manifest.json")["verifier_invalid_controls"])
        for path in sorted([*out.glob("*.csv"),*(out/name for name in
                            ("dataset_manifest.json","checkpoint_manifest.json","information_access_audit.md"))]):
            bundle.add(path,arcname=f"metrics/{path.name}")
    with tarfile.open(draft,"r:gz") as archive:
        contents=archive.getmembers()
        logs=[row for row in contents if row.name.endswith(".wandb")]
        if len(logs)!=len(train)+len(extended)+1 or any(archive.extractfile(r).read(4)!=b":W&B" for r in logs):
            raise RuntimeError("Native W&B datastore validation failed")
        images=sum("/media/" in m.name and m.name.endswith((".gif",".png")) for m in contents)
        tables=sum("/media/table/" in m.name and m.name.endswith(".json") for m in contents)
        if images!=len(list(out.glob("*.gif")))+len(list(out.glob("*.png"))) or tables!=1:
            raise RuntimeError("Archived media differs from the output inventory")
    digest=hashlib.sha256(draft.read_bytes()).hexdigest()
    draft.replace(archive_name)
    if hashlib.sha256(archive_name.read_bytes()).hexdigest()!=digest:
        raise RuntimeError("Published W&B archive checksum differs")
    marker.write_text(json.dumps({"archive":archive_name.name,"sha256":digest,"native_runs":len(logs),
                       "rollout_tables":tables,"media_assets":images,"project":PROJECT,"group":GROUP},indent=2)+"\n")
    print(f"Verified native W&B archive with {len(logs)} runs, {images} visuals",flush=True)


if __name__=="__main__":
    main()
