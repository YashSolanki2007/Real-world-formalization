"""Add the matched supplemental comparisons to the existing V2 offline W&B archive."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
import tempfile

from .followup_wandb import native_sdk
from .v2_wandb import flat,native_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder.resolve()
    source=folder/"wandb-offline.tar.gz"
    marker=folder/"wandb-offline.verified.json"
    status=json.loads(marker.read_text())
    if status.get("supplemental_controls"):
        raise FileExistsError("Supplemental controls already archived")
    if hashlib.sha256(source.read_bytes()).hexdigest()!=status["sha256"]:
        raise ValueError("Original W&B archive checksum mismatch")
    runtime=folder/".runtime"/"wandb-v2"
    for name in ("WANDB_CACHE_DIR","WANDB_CONFIG_DIR","WANDB_DATA_DIR","TMPDIR"):
        os.environ[name]=str(runtime)
    tempfile.tempdir=str(runtime)
    sdk=native_sdk()
    comparison=json.loads((folder/"supplemental.json").read_text())
    destination=BytesIO()
    with tarfile.open(fileobj=destination,mode="w:gz",compresslevel=6) as archive:
        with tarfile.open(source,"r:gz") as old:
            for member in old:
                archive.addfile(member,old.extractfile(member) if member.isfile() else None)
        with native_run(sdk,runtime,archive,"matched-physics-and-capability",
                        {"inference_only":True,"control":"matched marginal movement mode law"}) as run:
            for row in comparison["capability"]:
                run.log(flat(row,"capability_iid"))
            for row in comparison["movement_mechanism"]:
                run.log(flat(row,"movement_mechanism"))
        for filename in ("supplemental.json","capability_iid_extension.csv","dynamics_mechanism_ablation.csv"):
            archive.add(folder/filename,arcname=f"results/{filename}")
    raw=destination.getvalue()
    with tarfile.open(fileobj=BytesIO(raw),mode="r:gz") as archive:
        records=[member for member in archive if member.name.endswith(".wandb")]
        if len(records)!=status["runs"]+1 or any(archive.extractfile(r).read(4)!=b":W&B" for r in records):
            raise RuntimeError("Supplemental offline archive validation failed")
    temp=source.with_suffix(".new")
    temp.write_bytes(raw)
    if hashlib.sha256(temp.read_bytes()).digest()!=hashlib.sha256(raw).digest():
        raise RuntimeError("Staged W&B archive read-back failed")
    temp.replace(source)
    status.update(sha256=hashlib.sha256(raw).hexdigest(),runs=len(records),supplemental_controls=True)
    marker.write_text(json.dumps(status,indent=2)+"\n")


if __name__=="__main__":
    main()
