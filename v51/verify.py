"""Verify retained weights, frozen hashes, locked split integrity, and W&B artifacts."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .models import build,count
from .report import gather,read,supplemental
from .train import TRAIN_SEEDS,digest

class ReportLinks(HTMLParser):
    def __init__(self,root):
        super().__init__()
        self.root=root
        self.verified=[]

    def handle_starttag(self,tag,attrs):
        if tag not in ("a","img"): return
        target=dict(attrs).get("href" if tag=="a" else "src","")
        if target and not target.startswith("#") and "://" not in target:
            if not (self.root/target.split("#",1)[0]).exists():
                raise ValueError(f"Missing report link: {target}")
            self.verified.append(target)

def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*2**20),b""):
            h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    out=a.out
    summary=read(out/"dataset_manifest.json")
    data=summary["training_snapshot"]
    dataset=out/data["file"]
    if checksum(dataset)!=data["sha256"]: raise ValueError("Training dataset checksum differs")
    assert data["complete"], "Training archive is incomplete"
    with np.load(dataset) as src:
        ids=src["hash"]
        assert len(ids)==len(np.unique(ids))==summary["accepted"]
        lookup=set(ids)
        literal=src["literal"]
        assert np.min(literal)<0 and np.max(literal)>0
        assert len(src["task"])==summary["accepted"]
    checked=[]
    for file in sorted((out/"datasets").glob("*.npz")):
        if file==dataset: continue
        with np.load(file) as src:
            assert not any(h in lookup for h in src["hash"]),file
            checked.append(file.name)
    diverse=out/"syntax-diversity"
    diversity_counts={}
    if diverse.is_dir():
        manifest=read(diverse/"manifests"/"dataset-syntax-diversity.json")
        file=diverse/manifest["training_snapshot"]["file"]
        assert checksum(file)==manifest["training_snapshot"]["sha256"]
        with np.load(dataset) as baseline, np.load(file) as expanded:
            assert len(np.unique(expanded["hash"]))==len(expanded["hash"])==len(ids)
            original_shapes=set(baseline["shape"])
            expanded_shapes=set(expanded["shape"])
            assert len(expanded_shapes)==manifest["training_unique_ast_shapes"]
            diverse_ids=set(expanded["hash"])
        for name in checked:
            with np.load(out/"datasets"/name) as reference, np.load(diverse/"datasets"/name) as candidate:
                assert np.array_equal(reference["hash"],candidate["hash"])
                assert not any(h in diverse_ids for h in reference["hash"])
                assert not (set(reference["shape"])-original_shapes)&expanded_shapes
                if "novel" in reference:
                    assert np.array_equal(reference["novel"],candidate["novel"])
        diversity_counts={"template_ast_shapes":len(original_shapes),"expanded_ast_shapes":len(expanded_shapes),
                          "syntax_diversity_frozen_suite_match":True,"syntax_diversity_exact_overlap":0}
    main=gather(out)
    fits=[(out,r) for r in main]+supplemental(out)
    expected={(model,seed) for model in "ABCDEFGHRSUV" for seed in TRAIN_SEEDS}
    observed={(r["config"]["model"],r["config"]["seed"]) for r in main
              if r["config"]["size"]=="small" and r["config"]["numerics"]=="hybrid"}
    assert expected<=observed
    numeric={r["config"]["numerics"] for r in main if r["config"]["model"]=="B"}
    assert numeric=={"hybrid","token","continuous","sign","normalized"}
    assert {("T",1741),*(("W",seed) for seed in TRAIN_SEEDS)}<=observed
    assert {r["config"]["model"] for r in gather(out/"matched-compute")}==set("ABDEHR")
    assert {r["config"]["seed"] for r in gather(diverse)}==set(TRAIN_SEEDS)
    for run_root,r in fits:
        f=run_root/r["checkpoint"]["file"]
        if checksum(f)!=r["checkpoint"]["sha256"]: raise ValueError(f"Checkpoint SHA mismatch {f}")
        contents=torch.load(f,map_location="cpu",weights_only=True)
        cfg=r["config"]
        assert contents["config"]==cfg
        m=build(cfg["architecture"],cfg["width"],cfg["layers"],cfg["numerics"])
        m.load_state_dict(contents["state"],strict=True)
        if count(m)!=cfg["parameters"] or digest(m)!=r["weights_hash"] or not r["frozen"]:
            raise ValueError(f"Frozen architecture/hash mismatch {f}")
    archive=read(out/"wandb"/"verified.json")
    assert archive["native_runs"]==len(fits)+1
    if checksum(out/archive["directory"])!=archive["sha256"]:
        raise ValueError("Offline archive checksum mismatch")
    pngs=list((out/"plots").glob("*.png"))+list((out/"trace_examples").glob("*.png"))
    for file in pngs:
        with Image.open(file) as im: im.verify()
        assert file.with_suffix(".pdf").read_bytes()[:4]==b"%PDF"
    assert archive["verified_figures"]==len(pngs)
    assert archive["verified_checkpoints"]==len(fits)
    links=ReportLinks(out)
    links.feed((out/"REPORT.html").read_text())
    assert len(links.verified)>=8
    out_manifest={"frozen_models":len(fits),"main_study_models":len(main),"strict_checkpoint_loads":len(fits),
             "training_examples":len(ids),"locked_npz_pools_checked":checked,
             "plots_verified":len(pngs),"offline_wandb_runs":archive["native_runs"],
             "report_links_verified":len(links.verified),
             "dataset_and_checkpoint_sha256_verified":True,"frozen_weight_hashes_verified":True,
             "locked_train_test_exact_overlap":0,"requested_fit_matrix_verified":True,**diversity_counts}
    (out/"artifact_verification.json").write_text(json.dumps(out_manifest,indent=2)+"\n")
    print(json.dumps(out_manifest))

if __name__=="__main__": main()
