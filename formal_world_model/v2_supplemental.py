"""Matched independent-noise control and high-success capability checks."""
import argparse
import gzip
import json
from pathlib import Path

import torch

from .train import write_json
from .v2_eval import load_models,study
from .v2_forecast import diagnostics
from .v2_report import paired_ci,table
from .v2_rollout import PolicyMode,Tables


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    folder=p.parse_args().folder
    idx=json.loads((folder/"evaluation_cases.json").read_text())
    manifest=json.loads((folder/"checkpoint_manifest.json").read_text())["trained_checkpoints"]
    dev=torch.device("cuda")
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("One H200 is required")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cache=Tables()
    cap=[]
    mechanics=[]
    for rec in manifest:
        seed=rec["seed"]
        with gzip.open(folder/f"evaluation-{seed}.json.gz","rt") as handle:
            selected=json.load(handle)["selected_lambda"]
        for stage in ("intermediate","final"):
            artifact=rec[stage]
            core,heads,arch,step=load_models(folder/artifact["file"],artifact["sha256"])
            for noise in (0,.1):
                cases=[{**c,"noise":noise} for c in idx["iid"]]
                for head in ("A","C"):
                    raw,_=study(core,heads,cases,PolicyMode(head,head),cache,dev,"high_iid")
                    guided,_=study(core,heads,cases,PolicyMode(head+"_guided",head,"formal",strength=selected),
                                   cache,dev,"high_iid")
                    a,b=raw["statistics"]["success"],guided["statistics"]["success"]
                    delta=paired_ci([[y["success"]-x["success"] for x,y in zip(raw["cases"],guided["cases"])]])
                    cap.append({"seed":seed,"stage":stage,"step":step,"noise":noise,"head":head,
                                "unguided_success":a,"guided_success":b,"gain":b-a,"gain_ci_lower":delta[1],
                                "gain_ci_upper":delta[2],"relative_error_reduction":(b-a)/(1-a) if a<1 else None})
            if stage=="final":
                for independent in (False,True):
                    phases="independent_draws" if independent else "persistent_hidden_profile"
                    cases=[{**c,"noise":.3,"independent_movement":independent} for c in idx["composition"]]
                    forecast=diagnostics(core,cases[:24],dev)
                    histories={r["history"]:r["event_nll"] for r in forecast["history"]}
                    row={"seed":seed,"physics":phases,"noise":.3,"nll_h1":histories["1"],"nll_h32":histories["32"],
                         "nll_shuffled":histories["shuffled"],"history_effect":forecast["history32_minus_1_nll_ci"][0]}
                    for mode in (PolicyMode("unguided"),PolicyMode("hybrid",guidance="formal",strength=selected)):
                        experiment,_=study(core,heads,cases,mode,cache,dev,phases)
                        row[f"{mode.name}_success"]=experiment["statistics"]["success"]
                        row[f"{mode.name}_violations"]=experiment["statistics"]["violations"]
                    mechanics.append(row)
            del core,heads
    table(folder/"capability_iid_extension.csv",cap)
    table(folder/"dynamics_mechanism_ablation.csv",mechanics)
    write_json(folder/"supplemental.json",{"capability":cap,"movement_mechanism":mechanics,
        "inference_only":True,"matched_marginal":"Same profile-population mean movement mode weights and noise rate; pickup mechanism fixed."})


if __name__=="__main__":
    main()
