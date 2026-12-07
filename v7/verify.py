"""Verify the complete V7 study and native archived artifacts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image

from v5.archive import checksum
from v6.data import RESULT as BASE
from v6.evaluate import load as old_load
from v6.report import read
from v6.verify import Links
from .model import RESULT, load


REQUIRED=("REPORT.md REPORT.html classical_controller_audit.md neural_failure_analysis.md information_access_audit.md "
          "environmental_formalization_spec.md procedural_formalization_spec.md semantic_interface_comparison.md "
          "per_seed.csv paired_differences.csv training_metrics.csv compiler_verification.json compute_accounting.csv "
          "physical_metrics.csv physics_robustness.csv pretraining_failures.csv failure_stages.csv causal_effects.csv "
          "inference_latency.csv checkpoint_manifest.json dataset_manifest.json configs/protocol.json programs/physical.blueprint "
          "media/manifest.json plots/learning-curves.png plots/learning-curves.pdf wandb/verified.json reproduce.md").split()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--out",type=Path,default=RESULT)
    root=parser.parse_args().out
    missing=[item for item in REQUIRED if not (root/item).is_file()]
    if missing: raise FileNotFoundError(missing)
    data=read(root/"dataset_manifest.json")
    assert data==read(BASE/"main_data/dataset_manifest.json") and data["exact_scene_split_overlap"]==0
    for row in data["splits"].values():
        assert checksum(BASE/"main_data"/row["file"])==row["sha256"]
    audit=read(root/"compiler_verification.json")
    assert audit["passed"] and audit["structural_identity"]["joint_value_and_jacobian_collisions"]==0
    inventory=read(root/"checkpoint_manifest.json")
    new={item["file"] for item in inventory if item["controller"] in ("I","J")}
    assert new=={str(p.relative_to(root)) for p in (root/"checkpoints").glob("*.pt")} and len(new)==6
    assert Counter(item["controller"] for item in inventory)=={"original_D":3,"scaled_A":3,"scaled_D":3,"I":3,"J":3}
    for r in inventory:
        p=root/r["file"]
        assert checksum(p)==r["sha256"]
        _,config,step,digest=(load if r["file"] in new else old_load)(p)
        assert step==10000 and digest==r["weight_hash"] and config["parameters"]==r["parameters"]
        if r["file"] in new: assert config["library_sha256"]==checksum(root/"programs/physical.blueprint")
    media=read(root/"media/manifest.json")
    assert len(media)==4
    for film in media.values():
        assert film["actual_physical_simulator"]
        with Image.open(root/film["gif"]) as image: assert image.n_frames==film["frames"]
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(root/film["mp4"]),"-f","null","-"],
                       check=True,capture_output=True)
    with Image.open(root/"plots/learning-curves.png") as image: image.verify()
    assert (root/"plots/learning-curves.pdf").read_bytes()[:4]==b"%PDF"
    archive=read(root/"wandb/verified.json")
    assert archive["training_timelines"]==6 and archive["native_runs"]==7 and archive["verified_media"]==5
    assert archive["group"]=="v7-environment-procedural-formalization"
    assert checksum(root/archive["file"])==archive["sha256"]
    links=Links(root)
    links.feed((root/"REPORT.html").read_text())
    result={"required_artifacts":len(REQUIRED),"new_frozen_loads":len(new),"total_frozen_loads":len(inventory),
            "real_comparison_videos":len(media),"working_report_links":len(links.links),
            "verified_offline_native_runs":archive["native_runs"],"verified_offline_media":archive["verified_media"]}
    (root/"artifact_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__": main()
