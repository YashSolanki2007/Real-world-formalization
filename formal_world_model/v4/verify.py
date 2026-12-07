"""Final independent checks on the delivered V4 research artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from PIL import Image

from .report import load_study,read,verify_training


def digest(path):
    sha=hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda:src.read(8*2**20),b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    out=p.parse_args().output.resolve()
    records=load_study(out)
    _,gifs=verify_training(out,records)
    manifest=read(out/"wandb-offline.verified.json")
    if (manifest["periodic_media"]!=len(gifs) or not manifest["verified_native_step_mapping"]
            or digest(out/manifest["archive"])!=manifest["sha256"]):
        raise ValueError("Verified W&B archive and scheduled GIF manifests disagree")
    data=read(out/"dataset_manifest.json")
    for key in ("train","validation"):
        row=data[key]
        if digest(out/row["file"])!=row["sha256"]:
            raise ValueError(f"Dataset checksum mismatch for {key}")
    periodic=[r for r in records if r["config"].get("render")]
    required_stages={(a,s,k) for a in "ACD" for s in data_seeds(periodic) for k in (32,64,128,256)}
    observed={(r["config"]["arch"],r["config"]["seed"],r["config"]["width"]) for r in periodic}
    if not required_stages.issubset(observed):
        raise ValueError("Missing primary model in the three-seed grid")
    for name in ("nominal","unfamiliar","edited"):
        for tag in ("epoch_000_untrained","epoch_005","final"):
            for r in periodic:
                path=out/r["run"]["media_root"]/name/f"{tag}.gif"
                with Image.open(path) as im:
                    im.seek(99)
                    im.load()
                    if im.info["duration"]!=100 or im.n_frames!=100:
                        raise ValueError(f"GIF playback mismatch {path}")
    plots=sorted((out/"plots").glob("*.png"))
    for plot in plots:
        with Image.open(plot) as png:
            png.verify()
        with plot.with_suffix(".pdf").open("rb") as doc:
            if doc.read(4)!=b"%PDF": raise ValueError(f"Missing PDF plot {plot}")
    movies=sorted((out/"training_progress"/"comparisons").glob("*.mp4"))
    if len(movies)!=len(periodic)+3*len(data_seeds(periodic)):
        raise ValueError("Missing synchronized progression video")
    ffmpeg=next((out/".runtime"/"python"/"imageio_ffmpeg"/"binaries").glob("ffmpeg-*"))
    for video in movies:
        execution=subprocess.run([str(ffmpeg),"-hide_banner","-i",str(video)],
                                 stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,check=False)
        if not re.search(r"Duration:\s+00:00:10\.00",execution.stderr) or "Video: h264" not in execution.stderr:
            raise ValueError(f"Invalid video duration or stream {video}")
    times=[out/"training_progress"/r["run"]["media_root"].split("training_progress/")[1]/"progress-metrics.pdf"
           for r in periodic]
    if any(not f.is_file() for f in times):
        raise ValueError("Missing individual training progress plot")
    unit=(out/"unit_tests.log").read_text()
    if "\nOK\n" not in unit:
        raise ValueError("Unit suite did not pass")
    result={"trained_models":sum(1 for r in records if r["run"]),"primary_models":len(periodic),
            "evaluated_controllers":len(records),"training_seeds":sorted(data_seeds(periodic)),
            "periodic_gifs":len(gifs),"verified_gif_decodes":9*len(periodic),
            "synchronized_progression_videos":len(movies),"per_controller_training_plots":len(times),
            "study_plots":len(plots),"dataset_checksums_verified":True,
            "wandb_archive_sha256_verified":True,"unit_tests_passed":True}
    (out/"artifact_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


def data_seeds(periodic):
    return {r["config"]["seed"] for r in periodic}


if __name__=="__main__":
    main()
