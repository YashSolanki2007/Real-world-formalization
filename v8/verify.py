"""Check frozen lineage, language receipts, actual videos and report links."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image

from v5.archive import checksum
from v6.data import RESULT as BASE
from v6.report import read
from v6.verify import Links
from .evaluate import SEEDS
from .language import decode
from .model import RESULT,load
from .qwen import SCENES,fixtures,verify


REQUIRED=("REPORT.md REPORT.html formal_language_spec.md instruction_semantics_spec.md interpreter_source/interpreter.py "
          "training_annotation_audit.md training_annotation_audit.json qwen/generation_records.json qwen/task_metrics.csv "
          "program_verification.json per_seed_metrics.csv paired_differences.csv physical_episodes.csv physics_robustness.csv "
          "checkpoint_manifest.json compute_accounting.csv inference_latency.csv training_metrics.csv reproduce.md "
          "structural_edit_same_state.csv causal_effects.csv dataset_manifest.json media/manifest.json "
          "plots/learning-curves.png plots/learning-curves.pdf wandb/verified.json").split()


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=RESULT)
    out=p.parse_args().out
    missing=[k for k in REQUIRED if not (out/k).is_file()]
    if missing: raise FileNotFoundError(missing)
    base=BASE/"main_data"
    manifest=read(out/"dataset_manifest.json")
    assert manifest==read(base/"dataset_manifest.json")
    for item in manifest["splits"].values(): assert checksum(base/item["file"])==item["sha256"]
    inv=read(out/"checkpoint_manifest.json")
    assert sorted(r["seed"] for r in inv)==list(SEEDS)
    assert {str(p.relative_to(out)) for p in (out/"checkpoints").glob("*.pt")}=={r["file"] for r in inv}
    for item in inv:
        path=out/item["file"]
        _,cfg,step,frozen=load(path)
        assert item["sha256"]==checksum(path) and cfg["parameters"]==497030
        assert item["weight_hash"]==frozen and step==10000
        assert checksum(out/"programs/verified.procedure")==cfg["procedure_sha256"]
    qwen=read(out/"qwen/generation_records.json")
    task=fixtures()
    assert set(task)=={r["id"] for r in qwen["records"]}
    assert qwen["language_model_calls"]==sum(len(r["attempts"]) for r in qwen["records"])
    assert qwen["repairs"]==qwen["language_model_calls"]-len(task)
    qualified=0
    for row in qwen["records"]:
        assert 1<=len(row["attempts"])<=3
        for attempt in row["attempts"]:
            assert verify(attempt["raw_program"],task[row["id"]])==attempt["validation"]
        if "file" in row:
            qualified+=1
            saved=decode((out/row["file"]).read_text())
            accepted=decode(row["attempts"][-1]["raw_program"])
            assert saved==accepted and row["attempts"][-1]["validation"]["executable"]
        else: assert not any(a["validation"]["executable"] for a in row["attempts"])
    assert qualified==qwen["eventual_executable"]
    evaluated=[]
    for seed in SEEDS:
        for flavor in ("verified","qwen"):
            result=read(out/"evaluation"/f"{flavor}-{seed}.json")
            assert checksum(out/result["receipt"]["file"])==result["receipt"]["sha256"]
            if flavor=="qwen":
                assert len(result["rows"])==len(task)*SCENES
                assert sum(r["physical_execution"] for r in result["rows"])==qualified*SCENES
                assert not any(r["success"] for r in result["rows"] if not r["physical_execution"])
            else: assert len(result["rows"])==744
            evaluated.append(result["receipt"]["file"])
    classical=read(out/"evaluation/matched-classical.json")
    assert len(classical["rows"])==744 and checksum(out/classical["receipt"]["file"])==classical["receipt"]["sha256"]
    archive=read(out/"wandb/verified.json")
    video=read(out/"media/manifest.json")
    assert len(video)==(4 if qualified else 3)
    for item in video.values():
        with Image.open(out/item["gif"]) as img: assert img.n_frames==item["frames"]
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(out/item["mp4"]),"-f","null","-"],
                       check=True,capture_output=True)
    assert archive["group"]=="v8-executable-procedural-blueprints" and archive["training_timelines"]==3
    assert archive["native_runs"]==4 and archive["verified_media"]==len(video)+1
    assert checksum(out/archive["file"])==archive["sha256"]
    with Image.open(out/"plots/learning-curves.png") as im: im.verify()
    assert (out/"plots/learning-curves.pdf").read_bytes()[:4]==b"%PDF"
    link=Links(out);link.feed((out/"REPORT.html").read_text())
    receipt={"required_artifacts":len(REQUIRED),"frozen_models":len(inv),"checked_instruction_trace_files":len(evaluated)+1,
             "qwen_attempts":qwen["language_model_calls"],"valid_qwen_programs":qualified,"decoded_rollout_videos":len(video),
             "native_wandb_runs":archive["native_runs"],"verified_wandb_media":archive["verified_media"],"working_report_links":len(link.links)}
    (out/"artifact_verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__": main()
