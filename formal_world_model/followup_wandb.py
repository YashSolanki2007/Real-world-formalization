"""Bundle official W&B offline records from the follow-up inference telemetry."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from .export_wandb import rollout_table
from .followup_report import flat, load_results, write


def native_sdk():
    spec = importlib.util.spec_from_file_location("hyak_wandb_bootstrap", ".runtime/wandb-bootstrap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.bootstrap()


@contextmanager
def offline_run(sdk, archive, root, manifest, name, config):
    with sdk.init(project=manifest["wandb_project"], group=manifest["wandb_group"], name=name,
                  mode="offline", dir=str(root), config=config,
                  settings=sdk.Settings(console="off", disable_git=True)) as run:
        yield run
        run_dir = Path(run.dir).parent.resolve()
    if run_dir.parent != (root/"wandb").resolve() or not run_dir.name.startswith("offline-run-"):
        raise RuntimeError(f"Unexpected offline run directory {run_dir}")
    if len(list(run_dir.glob("run-*.wandb"))) != 1:
        raise RuntimeError("The offline run has no native datastore")
    archive.add(run_dir, arcname=f"wandb/{run_dir.name}")
    shutil.rmtree(run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    manifest,runs = load_results(folder)
    marker = folder/"wandb-offline.verified.json"
    if marker.exists():
        raise FileExistsError(marker)
    root = folder/".runtime"/"wandb-followup"
    root.mkdir(parents=True,exist_ok=True)
    for name in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR"):
        os.environ[name] = str(root)
    tempfile.tempdir = str(root)
    sdk = native_sdk()
    by_seed = defaultdict(list)
    for run in runs.values():
        by_seed[run["model"],run["seed"]].append(run)
    stream = BytesIO()
    with tarfile.open(fileobj=stream,mode="w:gz",compresslevel=6) as archive:
        for (kind,seed), rows in by_seed.items():
            name = f"frozen-{kind}-{seed}"
            config = {"model":kind,"seed":seed,"temperature":1.0,"guidance_strengths":manifest["lambda_values"],
                      "trained_weights":kind not in ("U","R"),"source_job":manifest["job"]}
            with offline_run(sdk,archive,root,manifest,name,config) as run:
                for result in sorted(rows,key=lambda r:(r["level"],r["lambda"],r["selection"])):
                    content = {"lambda":result["lambda"],"capability":result["level"],"selection":result["selection"]}
                    for split in result["metrics"]:
                        row = flat(result,split)
                        content.update({f"{split}/{key}":value for key,value in row.items()
                                        if value is not None and key not in
                                        {"model","seed","level","lambda","selection","split","status"}})
                    for kind_edit,metrics in result["edit_by_type"].items():
                        content.update({f"edits/{kind_edit}/{key}":value for key,value in metrics.items()})
                    run.log(content)
            print(f"Archived {name}",flush=True)
        with offline_run(sdk,archive,root,manifest,"contribution-overview",
                         {"experiment":"inference-only","source_job":manifest["job"]}) as run:
            with gzip.open(folder/"representative_rollouts.json.gz","rt") as handle:
                traces = json.load(handle)
            if traces:
                run.log({"representative_rollouts":rollout_table(sdk,traces)})
            for path in sorted(folder.glob("*.png")):
                run.log({path.stem:sdk.Image(str(path))})
            for path in sorted(folder.glob("*.gif")):
                run.log({path.stem:sdk.Video(str(path),format="gif")})
            for name in ("matched_contributions","logit_scale","edited_rollout_selection"):
                path = folder/f"{name}.json"
                if path.exists():
                    run.summary[name] = json.loads(path.read_text())
        for filename in ("manifest.json","metrics.csv","per_seed_metrics.csv","guidance_sweep.csv",
                         "symbolic_capability_ablation.csv","symbolic_information_audit.md"):
            archive.add(folder/filename,arcname=f"results/{filename}")
    stream.seek(0)
    with tarfile.open(fileobj=stream,mode="r:gz") as archive:
        members = archive.getmembers()
        records = [row for row in members if row.name.endswith(".wandb")]
        if len(records) != len(by_seed)+1 or any(not archive.extractfile(row).read(4)==b":W&B" for row in records):
            raise ValueError("Offline archive verification failed")
        tables = sum("/media/table/" in row.name and row.name.endswith(".json") for row in members)
        media = sum("/media/" in row.name and row.name.endswith((".gif",".png")) for row in members)
        if not tables or media != len(list(folder.glob("*.gif")))+len(list(folder.glob("*.png"))):
            raise ValueError("Offline archive lacks representative media or tables")
    data = stream.getvalue()
    parts, digest = [], hashlib.sha256(data).hexdigest()
    chunk = 90*1024
    for idx,offset in enumerate(range(0,len(data),chunk)):
        name = f"wandb-offline.tar.gz.part-{idx:02}"
        write(folder/name,data[offset:offset+chunk])
        parts.append(name)
    read_back = hashlib.sha256()
    for name in parts:
        read_back.update((folder/name).read_bytes())
    if read_back.hexdigest()!=digest:
        raise ValueError("Archive checksum mismatch")
    write(marker,json.dumps({"runs":len(records),"policy_configurations":len(runs),"rollout_tables":tables,
                             "media_assets":media,"parts":parts,"sha256":digest},indent=2)+"\n")


if __name__=="__main__":
    main()
