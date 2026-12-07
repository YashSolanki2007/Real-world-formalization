"""Independent artifact verifications for the final V5 record."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
import torch

from .report import load,read
from .train import frozen_hash,make

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as s:
        for data in iter(lambda:s.read(4*2**20),b""):
            h.update(data)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    out=p.parse_args().output
    torch.set_num_threads(3)
    runs,references=load(out)
    checkpoints=read(out/"checkpoint_manifest.json")
    dataset=read(out/"dataset_manifest.json")
    stats=read(out/"wandb"/"verified.json")
    if digest(out/"wandb"/"offline.tar.gz")!=stats["sha256"]:
        raise ValueError("Archived SDK media checksum mismatch")
    for split in ("train","validation","semantics"):
        record=dataset[split]
        if digest(out/record["file"])!=record["sha256"]:
            raise ValueError("Dataset file checksum mismatch")
    count=total=0
    for row in checkpoints:
        cfg=row["matched_training_protocol"]
        m=make(cfg["architecture"],cfg["width"],cfg["layers"])
        for check in [*row["checkpoints"],row["pretrained"]]:
            if check is None: continue
            filename=out/check["file"]
            if digest(filename)!=check["sha256"]: raise ValueError(str(filename))
            state=torch.load(filename,map_location="cpu",weights_only=True)
            m.load_state_dict(state["state_dict"],strict=True)
            if state["epoch"]!=check["epoch"] or state["config"]!=cfg:
                raise ValueError("Checkpoint manifest mismatch")
            if check["epoch"]==cfg["epochs"] and frozen_hash(m)!=row["frozen_model_hash"]:
                raise ValueError("Final checkpoint SHA and frozen evaluation disagree")
            total+=1
    for r in runs:
        cfg=r["config"]
        start=out/"training_progress"/cfg["architecture"]/f"s{cfg['seed']}"
        for e in r["epochs"]:
            epoch=e["epoch"]
            expected=epoch in (0,1,5,cfg["epochs"]) or epoch%cfg["render_every_epochs"]==0 or e["best"]
            if len(e["rendered"])!=(3 if expected else 0): raise ValueError("Incorrect render schedule")
            for case in e["rendered"]:
                with Image.open(start/f"epoch_{epoch:03d}"/f"{case}.gif") as gif:
                    gif.seek(59)
                    gif.load()
                    if gif.n_frames!=60 or gif.info["duration"]!=100: raise ValueError("GIF timing mismatch")
                count+=1
    videos=sorted((out/"media"/"comparisons").glob("*.mp4"))
    import imageio_ffmpeg
    import subprocess
    for video in videos:
        status=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-i",str(video)],
           stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,check=False)
        if "Duration: 00:00:06.00" not in status.stderr or "Video: h264" not in status.stderr:
            raise ValueError("Invalid synchronized video "+str(video))
    if stats["periodic_media"]!=count:
        raise ValueError("Missing periodic media in offline W&B")
    result={"fits":len(runs),"reference_controllers":len(references),"checkpoints_strict_loaded":total,
        "training_gif_decodes":count,"comparison_videos":len(list((out/"media"/"comparisons").glob("*.mp4"))),
        "scientific_plots":len(list((out/"plots").glob("*.pdf"))),
        "native_wandb_archive_verified":True,"dataset_checksums_verified":True,
        "all_frozen_neural_checksums_verified":all(r["freeze_verified"] for r in runs)}
    (out/"artifact_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    main()
