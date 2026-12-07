"""Verify requested files, strict frozen loads, scientific figures and MP4 decoding."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess

from PIL import Image
import imageio_ffmpeg

from v5.archive import checksum
from .data import RESULT
from .evaluate import load
from .report import read

REQUIRED=("REPORT.md REPORT.html architecture.md compiler_spec.md graph_representation.md "
          "deterministic_execution_tests.csv training_metrics.csv structural_edits.csv numerical_edits.csv "
          "dynamic_delegation.csv equivalence_tests.csv sensitivity_ablation.csv causal_ablations.csv "
          "interleaved_execution.csv inference_latency.csv compute_accounting.csv dataset_manifest.json "
          "checkpoint_manifest.json configs checkpoints plots media wandb").split()


class LocalLinks(HTMLParser):
    def __init__(self,out):
        super().__init__()
        self.out=out
        self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag not in ("a","img"): return
        link=dict(attrs).get("href" if tag=="a" else "src","")
        if link and not link.startswith("#") and "://" not in link:
            if not (self.out/link.split("#",1)[0]).exists(): raise ValueError(f"Broken report link {link}")
            self.links.append(link)


def main():
    p=argparse.ArgumentParser(); p.add_argument("out",type=Path,nargs="?",default=RESULT)
    out=p.parse_args().out
    missing=[f for f in REQUIRED if not (out/f).exists()]
    if missing: raise FileNotFoundError(missing)
    inventory=read(out/"checkpoint_manifest.json")["checkpoints"]
    views=read(out/"media"/"manifest.json")
    receipt=read(out/"wandb"/"verified.json")
    assert checksum(out/receipt["archive"])==receipt["sha256"]
    assert receipt["checkpoints_verified"]==len(inventory)
    for item in inventory:
        ck=out/item["file"]
        assert checksum(ck)==item["sha256"]
        _,_,digest=load(ck)
        assert digest==item["frozen_weight_sha256"]
    for name in views.values():
        with Image.open(out/name["gif"]) as im: assert im.n_frames==name["frames"]
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(out/name["mp4"]),
                        "-f","null","-"],check=True,capture_output=True)
    plots=list((out/"plots").glob("*.png"))
    for p in plots:
        with Image.open(p) as im: im.verify()
        assert p.with_suffix(".pdf").read_bytes()[:4]==b"%PDF"
    links=LocalLinks(out); links.feed((out/"REPORT.html").read_text())
    data={"required_paths":len(REQUIRED),"frozen_checkpoints":len(inventory),
          "decodable_simulator_videos":len(views),"verified_figures":len(plots),
          "verified_report_links":len(links.links),"offline_wandb_runs":receipt["native_runs"]}
    (out/"artifact_verification.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data),flush=True)
if __name__=="__main__": main()
