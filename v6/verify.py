"""Check all deliverables, archived media, checkpoint hashes and report links."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image

from v5.archive import checksum
from .data import RESULT
from .evaluate import load
from .report import read

REQUIRED=("REPORT.md REPORT.html architecture.md environment_spec.md formal_language_spec.md "
"semantic_interface_spec.md compiler_audit.md expert_controller.md information_access_audit.md "
"dataset_manifest.json checkpoint_manifest.json training_metrics.csv familiar_tasks.csv structural_generalization.csv "
"numerical_edits.csv structural_edits.csv dynamic_delegation.csv equivalence_tests.csv sensitivity_ablation.csv "
"semantic_representation_ablation.csv neural_necessity_ablation.csv blueprint_necessity_ablation.csv interleaved_refinement.csv "
"physics_robustness.csv capacity_scaling.csv sample_efficiency.csv inference_latency.csv compute_accounting.csv "
"configs checkpoints programs plots media training_progress wandb").split()

class Links(HTMLParser):
    def __init__(self,root):
        super().__init__();self.root=root;self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag not in ("a","img"):return
        v=dict(attrs).get("href" if tag=="a" else "src","")
        if v and not v.startswith("#") and "://" not in v:
            assert (self.root/v.split("#",1)[0]).exists(),v
            self.links.append(v)

def main():
    p=argparse.ArgumentParser();p.add_argument("out",type=Path,nargs="?",default=RESULT)
    p.add_argument("--scaling",action="store_true")
    a=p.parse_args()
    root=a.out
    scaling=("REPORT.md REPORT.html configs/protocol.json reproduce.md dataset_manifest.json checkpoint_manifest.json "
             "per_seed.csv success_by_suite.csv training_metrics.csv paired_differences.csv physical_metrics.csv "
             "physics_robustness.csv continuation_selection.csv inference_latency.csv compute_accounting.csv "
             "slurm_accounting.tsv checkpoints plots media wandb").split()
    required=scaling if a.scaling else REQUIRED
    missing=[k for k in required if not (root/k).exists()]
    if missing: raise FileNotFoundError(missing)
    source=Path(read(root/"configs/protocol.json")["dataset_source"]).parent if a.scaling else None
    if a.scaling: assert (root/"dataset_manifest.json").read_bytes()==(source/"dataset_manifest.json").read_bytes()
    for d in ((source,) if a.scaling else (root,root/"main_data")):
        manifest=read(d/"dataset_manifest.json")
        for record in manifest["splits"].values():assert checksum(d/record["file"])==record["sha256"]
        assert manifest["exact_scene_split_overlap"]==0
    if not a.scaling: assert read(root/"expert-gate.json")["expert_gate_passed"]
    manifest=read(root/"checkpoint_manifest.json")
    inv=manifest if a.scaling else manifest["checkpoints"]
    if a.scaling:
        assert len([r for r in inv if r["controller"].startswith("scaled") and r["updates"]==10000])==6
        assert {p.name for p in (root/"checkpoints").glob("*.pt")}=={Path(r["file"]).name for r in inv if r["controller"].startswith("scaled")}
    for r in inv:
        path=root/r["file"]
        assert checksum(path)==r["sha256"]
        _,_,_,digest=load(path)
        assert digest==r["weight_hash"]
    film=read(root/"media"/"manifest.json")
    if a.scaling: assert len(film)==3
    for item in film.values():
        video=root/(item["file"] if a.scaling else item["mp4"])
        with Image.open(video.with_suffix(".gif")) as m:assert m.n_frames==item["frames"]
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(video),"-f","null","-"],
                       capture_output=True,check=True)
    draws=list((root/"plots").glob("*.png"))
    for path in draws:
        with Image.open(path) as im:im.verify()
        assert path.with_suffix(".pdf").read_bytes()[:4]==b"%PDF"
    wandb=read(root/"wandb"/"verified.json")
    assert checksum(root/wandb["file"])==wandb["sha256"]
    if a.scaling: assert wandb["training_timelines"]==6 and wandb["native_runs"]==7 and wandb["verified_media"]==4
    parser=Links(root);parser.feed((root/"REPORT.html").read_text())
    verified={"required_artifacts":len(required),"strict_frozen_loads":len(inv),"real_comparison_videos":len(film),
              "plots_checked":len(draws),"working_report_links":len(parser.links),
              "verified_offline_native_runs":wandb["native_runs"],"verified_offline_media":wandb["verified_media"]}
    (root/"artifact_verification.json").write_text(json.dumps(verified,indent=2)+"\n")
    print(json.dumps(verified),flush=True)
if __name__=="__main__":main()
