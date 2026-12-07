"""Matched V7 comparisons, causal summaries and scientific report."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from v5.archive import checksum
from v6.cases import evaluation
from v6.evaluate import load as old_load
from v6.report import case, mean, paired, pct, read, write_csv
from v6.scaling import suites
from .diagnose import BASE, SCALING
from .evaluate import timing
from .media import render_comparisons
from .model import DESIGNS, RESULT, load


SEEDS = (1741,2647,3571)
LABEL = {"original_D":"V6 compiled", "scaled_A":"V6.1 scaled numerical", "scaled_D":"V6.1 scaled compiled",
         "I":"V7 environmental", "J":"V7 environmental + procedural", "contact":"Contact-aware classical"}
MAIN = ("familiar","structural","structural_edit","numerical_edit","axis_feasible","dependency_edit")
PHYSICAL = ("success","post_edit_success","terminal_violation","violation_seconds","persistent_safety_failure",
            "terminal_position_error","contact_steps","object_object_contacts","rotation_change_rad","recovered",
            "raw_fixed_error","enforced_fixed_error")


def gather(out):
    group={"original_D":(BASE,"D",96),"scaled_A":(SCALING,"A",192),"scaled_D":(SCALING,"D",132),
           "I":(out,"I",132),"J":(out,"J",132)}
    frozen={}
    inventory=[]
    for name,(root,arch,width) in group.items():
        frozen[name]={}
        for seed in SEEDS:
            name_id=f"{arch}-s{seed}-w{width}"
            checkpoint=root/"checkpoints"/f"{name_id}.pt"
            ev=read(root/"evaluation"/f"full-{name_id}.json")
            run=read(root/"runs"/f"{name_id}.json")
            loader=load if name in DESIGNS else old_load
            model,config,step,digest=loader(checkpoint)
            assert step==ev["step"]==10000 and config["seed"]==seed and config["available_trajectories"]==5162
            assert config["batch"]==384 and digest==ev["frozen_weight_hash"]==run["weight_hash"]
            check=checksum(checkpoint)
            assert check==run["checkpoint"]["sha256"]
            if name in DESIGNS:
                assert config["parameters"]==491354
                assert all(r["planned_steps"]==0 for r in ev["rows"])
                fixed=[r["enforced_fixed_error"] for r in ev["rows"] if r["enforced_fixed_error"] is not None]
                assert fixed and max(fixed)<1e-7
                rel=checkpoint.relative_to(out)
            else:
                rel=Path("..")/checkpoint.relative_to(root.parent)
            inventory.append({"controller":name,"seed":seed,"file":str(rel),"sha256":check,"weight_hash":digest,
                              "parameters":config["parameters"],"step":step})
            ev["weight_path"]=checkpoint
            ev["run"]=run
            frozen[name][seed]=ev
    ev=read(BASE/"evaluation/full-contact.json")
    frozen["contact"]={0:ev}
    expected={(case(r),r["id"]) for r in ev["rows"] if r["mode"]=="normal"}
    for design in frozen.values():
        for ev in design.values():
            ev["rows"]=[r for r in ev["rows"] if r["mode"]=="normal"]
            assert len(ev["rows"])==len(expected)==744 and {(case(r),r["id"]) for r in ev["rows"]}==expected
            assert ev["settings"]["split"]=="test" and ev["settings"]["cases"]==24
    (out/"checkpoint_manifest.json").write_text(json.dumps(inventory,indent=2)+"\n")
    return frozen


def metrics(out,frozen):
    by=defaultdict(list)
    per_seed,episodes,aggregate,effects=[],[],{},[]
    for name,seeds in frozen.items():
        for seed,ev in seeds.items():
            rows=[{**r,"controller":name,"seed":seed} for r in ev["rows"]]
            episodes.extend(rows)
            for part,group in suites(rows).items():
                by[name,part].extend(group)
                per_seed.append({"controller":name,"seed":seed,"suite":part,"episodes":len(group),
                                 **{field:mean(group,field) for field in PHYSICAL}})
    for name,part in by:
        selection=[r for r in per_seed if (r["controller"],r["suite"])==(name,part)]
        values=[r["success"] for r in selection]
        aggregate[name,part]={"controller":name,"suite":part,"seeds":len(values) if name!="contact" else 0,
                              "episodes":sum(x["episodes"] for x in selection),
                              "success_sd_across_seeds":float(np.std(values,ddof=1)) if len(values)>1 else None,
                              **{field:mean(selection,field) for field in PHYSICAL}}
    contrasts=(("I","scaled_D"),("J","I"),("J","scaled_D"),("I","scaled_A"),("J","scaled_A"),("I","contact"),("J","contact"))
    for left,right in contrasts:
        for part in sorted(s for name,s in by if name==left):
            control=by[right,part]
            if right=="contact": control=[{**r,"seed":s} for s in SEEDS for r in control]
            effects.append({"left":left,"right":right,"suite":part,**paired(by[left,part],control)})
    write_csv(out/"physical_metrics.csv",episodes)
    write_csv(out/"per_seed.csv",per_seed)
    write_csv(out/"success_by_suite.csv",list(aggregate.values()))
    write_csv(out/"paired_differences.csv",effects)
    write_csv(out/"physics_robustness.csv",[r for r in per_seed if r["suite"].startswith("robustness/")])
    return aggregate,effects


def timing_and_curves(out,frozen):
    timing_rows=[]
    training_rows=[]
    first=evaluation("test",24)[0]
    for name,group in frozen.items():
        if name=="contact": continue
        for seed,ev in group.items():
            if name in DESIGNS: latency=ev["latency"]
            else: latency=timing(old_load(ev["weight_path"])[0],first)
            timing_rows.append({"controller":name,"seed":seed,**latency})
            training_rows.extend({"controller":name,"seed":seed,**r} for r in ev["run"]["history"])
    write_csv(out/"inference_latency.csv",timing_rows)
    write_csv(out/"training_metrics.csv",training_rows)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),layout="constrained")
    colors={"scaled_D":"#65718a","I":"#19689f","J":"#12825e"}
    for axis,y,label in zip(axes,("train_mse","validation_mse"),("Behavior cloning loss","Validation action MSE")):
        for name,color in colors.items():
            for i,seed in enumerate(SEEDS):
                rows=[r for r in training_rows if r["controller"]==name and r["seed"]==seed and r[y] is not None]
                axis.plot([r["step"] for r in rows],[r[y] for r in rows],color=color,alpha=.76,label=LABEL[name] if i==0 else None)
        axis.set(xlabel="Optimizer updates",ylabel=label,yscale="log")
        axis.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    (out/"plots").mkdir(exist_ok=True)
    for suffix in ("png","pdf"): fig.savefig(out/"plots"/f"learning-curves.{suffix}",dpi=165)
    plt.close(fig)
    return timing_rows


def compute(out,frozen,render_time,cpu_time):
    job,label,status,seconds,tres,start,end,code=(out/"slurm_accounting.tsv").read_text().strip().split("\t")
    assert "gres/gpu=1" in tres.split(",") and status=="COMPLETED" and code=="0:0" and int(seconds)<=3600
    records=[{"scope":"single H200 allocation","job":job,"label":label,"seconds":int(seconds),"gpu_minutes":int(seconds)/60,
              "resources":tres,"started":start,"finished":end}]
    for key in DESIGNS:
        for seed,ev in frozen[key].items():
            last=ev["run"]["history"][-1]
            records.append({"scope":"training interval wall time","controller":key,"seed":seed,"seconds":last["optimizer_interval_seconds"],
                            "draws":last["draws"],"updates":last["step"],"unique_indices":last["unique_transition_indices_seen"]})
            records.append({"scope":"full frozen CPU evaluation","controller":key,"seed":seed,
                            "seconds":ev["accounting"]["elapsed_seconds"],"steps":ev["accounting"]["simulator_steps"]})
    records.extend(({"scope":"compiler verification","seconds":read(out/"compiler_verification.json")["cpu_seconds"]},
                    {"scope":"rendering and selected media replay","seconds":render_time},
                    {"scope":"analysis, plotting and timing","seconds":cpu_time}))
    for name in ("pretraining_failures","failure_stages","causal"):
        path=out/f"{name}_accounting.json"
        if path.is_file(): records.append({"scope":name,"seconds":read(path)["cpu_wall_seconds"]})
    write_csv(out/"compute_accounting.csv",records)
    return records[0]


def csv_rows(path):
    with path.open() as source: return list(csv.DictReader(source))


def make_report(out,pack,stats,effects,latency,cost,media):
    results=lambda model,suite: stats[model,suite]["success"]
    def difference(left,right,suite):
        row=next(r for r in effects if (r["left"],r["right"],r["suite"])==(left,right,suite))
        a,lo,hi=(100*row[field] for field in ("paired_difference","lower_95","upper_95"))
        return f"{a:+.1f} pp (95% CI {lo:+.1f} to {hi:+.1f})"

    text=["# V7 · Environmental and procedural formalization", "",
          f"On held-out expressions, the V6.1 compiled controller scored **{pct(results('scaled_D','structural'))}**, "
          f"environmental formalization scored **{pct(results('I','structural'))}**, and environmental plus procedural "
          f"formalization scored **{pct(results('J','structural'))}**. On the frozen midpoint-to-weighted edit, the two V7 "
          f"controllers scored **{pct(results('I','structural_edit'))}** and **{pct(results('J','structural_edit'))}**.", "",
          "## Frozen performance", "",
          "| Controller | Parameters | Familiar | Held-out expressions | Structural edit | Numerical edit | Feasible axis swap | Dependency swap |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model in LABEL:
        size=next(iter(pack[model].values()))["config"]["parameters"]
        values=" | ".join(pct(results(model,k)) for k in MAIN)
        text.append(f"| {LABEL[model]} | {size:,} | {values} |")
    text += ["", "Each neural entry averages the same three independent seeds. All entries use the 744 original V6 episodes. "
             "Every phase must satisfy its mandatory clauses on at least seven of its last eight observations, with persistent safety failures.", "",
             "| Paired comparison | Familiar | Held-out expressions | Structural edit |",
             "| --- | ---: | ---: | ---: |"]
    for left,right in (("I","scaled_D"),("J","I"),("J","scaled_D"),("J","contact")):
        columns=" | ".join(difference(left,right,k) for k in MAIN[:3])
        text.append(f"| {LABEL[left]} minus {LABEL[right]} | {columns} |")
    text += ["", "The intervals use the original paired bootstrap over training seeds and physical scene clusters. "
             "An interval can collapse when all matched outcomes are equal in the observed fixture.", "",
             "| Controller | Midpoint | Weighted position | Formation | Alignment | Conditional | Edited phase alone |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    key=("midpoint","weighted","formation","alignment","conditional")
    for k in ("scaled_D","I","J","contact"):
        scored=[pct(results(k,"structural/"+x)) for x in key]
        scored.append(pct(stats[k,"structural_edit"]["post_edit_success"]))
        text.append(f"| {LABEL[k]} | " + " | ".join(scored) + " |")

    focus=[r for r in csv_rows(out/"failure_stages.csv") if r["suite"] in ("structural","structural_edit")]
    text += ["", "## Where manipulation breaks down", "",
             "This small replay subset covers midpoint, weighted position, formation and both halves of the structural edit. "
             "A phase can contact a relevant object without moving it along the objective. The table uses actual simulator contact "
             "events for diagnosis and local objective gradients for judging motion. These labels describe observable behavior.", "",
             "| Controller | Phase observations | Aligned approach | Target contact | Productive contact | Sustained pushing | First contact incidental |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in ("scaled_D","I","J","contact"):
        group=[r for r in focus if r["controller"]==k]
        cols=("aligned_approach","target_contact","productive_contact","sustained_pushing","incidental_contact_first")
        values=[pct(np.mean([int(r[c]) for r in group])) for c in cols]
        text.append(f"| {LABEL[k]} | {len(group)} | " + " | ".join(values) + " |")

    text += ["", "## Inference interventions", "",
             "Thirty preselected episodes for seed 1741. Masked inputs are zeroed. Corruption flips specified directional fields "
             "and perturbs clearances. Incorrect association rotates which movable body supplies radius and span to the new evaluator. "
             "The existing V6 observations, rollout, scorer and fixed-axis enforcement are preserved. For J, masking environmental "
             "outputs retains the intact procedural outputs, so the test isolates the direct environmental channels. These comparisons "
             "measure sensitivity to inference-time interventions. Same-state command changes use the same observed history "
             "and are measured before fixed-axis enforcement.", "",
             "| Controller | Intervention | Correct success | Intervened success | Same-state action MAE |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in csv_rows(out/"causal_effects.csv"):
        if row["subset"]!="all": continue
        text.append(f"| {LABEL[row['controller']]} | {row['intervention'].replace('_',' ')} | "
                    f"{pct(float(row['correct_success']))} | {pct(float(row['intervention_success']))} | {float(row['same_state_action_mae']):.3f} |")

    text += ["", "## Physical robustness and control latency", "",
             "| Controller | Unfamiliar dynamics | Impulses | Observation noise | Motor error | Extrapolated target | Median control time (ms) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    physics=("unfamiliar","disturbance","noise","motor_noise","extrapolate")
    for k in ("scaled_D","I","J","contact"):
        rates=" | ".join(pct(results(k,"robustness/"+item)) for item in physics)
        milliseconds=mean([r for r in latency if r["controller"]==k],"observation_to_command_ms")
        value="—" if milliseconds is None else f"{milliseconds:.3f}"
        text.append(f"| {LABEL[k]} | {rates} | {value} |")
    text += ["", "Control timing is the mean of the three batch-one CPU medians. It covers observation history, deterministic "
             "execution, neural inference and the enforced action. It uses the existing familiar placement fixture and a warm cache. "
             "The simulated control period is 80 ms.", "", "## Research conclusions", "",
             "1. **Missing physical knowledge.** The original interface supplied poses, shape, goals and sensitivities. The new fields "
             "make oriented surface gaps and normals, direction-dependent approach, projected motion, and per-object clearance explicit.",
             f"2. **Environmental formalization.** The paired change in held-out success from V6.1 is {difference('I','scaled_D','structural')}.",
             f"3. **Additional procedural knowledge.** Adding the preconditions and phase relations changes held-out success by "
             f"{difference('J','I','structural')}.",
             f"4. **Frozen edits.** On midpoint-to-weighted edits, environmental and procedural variants achieved "
             f"{pct(results('I','structural_edit'))} and {pct(results('J','structural_edit'))}. Their edited-phase-only success was "
             f"{pct(stats['I','structural_edit']['post_edit_success'])} and {pct(stats['J','structural_edit']['post_edit_success'])}.",
             "5. **Use of formal inputs.** The seed-1741 interventions above show which input changes alter the frozen controller’s "
             "rollout success. They apply to a small sample and can produce inputs outside the training distribution.",
             "6. **Capacity and data.** Both new designs keep width 132 and use the same 5,162 trajectories and 536,848 transitions. "
             "They add 3,960 input-projection weights to V6.1 and match each other at 491,354 parameters.",
             "7. **Language.** The existing behavior language already distinguishes the frozen expressions. The physical extension "
             "adds typed observable relations and a finite phase rule library. The experiment leaves the value of richer language constructs open.",
             "8. **Remaining failures.** The scene-matched audit distinguishes approach, contact and productive movement. "
             "The unchanged replay cannot identify a causal effect of data diversity. The midpoint and weighted-position compiler check "
             "found distinct evaluated records and sensitivities on all 24 tested states.",
             f"9. **Classical reference.** Its held-out result was {pct(results('contact','structural'))} and its frozen edit result was "
             f"{pct(results('contact','structural_edit'))}. It explicitly ranks objects, constructs an approach waypoint and switches to a push. "
             "Those expert decisions are absent from the learned inputs.",
             "10. **Neural execution.** The action head learns continuous commands from the original cloning target. The frozen V7 "
             "evaluations used zero candidate-planning steps. V7 supplies measurements and predicates while the existing executor "
             "enforces exact fixed-axis commands.", ""]
    if max(results("I","structural"),results("J","structural"))<.70:
        text.extend(("Both learned variants fell below the original 70% held-out competency threshold for a parameter-efficiency claim.",""))
    text += [f"Six fits ran serially on one H200 for **{cost['gpu_minutes']:.1f} GPU-minutes** in job {cost['job']}. Each fit stopped after "
             "10,000 optimizer updates. This study launched no follow-on fits.", "",
             "![Training and validation curves across the three seeds](plots/learning-curves.png)", "", "## Artifacts", "",
             "- [Classical controller audit](classical_controller_audit.md), [pre-training failure analysis](neural_failure_analysis.md), "
             "[information access](information_access_audit.md), and [compiler verification](compiler_verification.json)",
             "- [Environmental library](environmental_formalization_spec.md), [procedural library](procedural_formalization_spec.md), "
             "and [interface comparison](semantic_interface_comparison.md)",
             "- [Per seed](per_seed.csv), [paired effects](paired_differences.csv), [full episode ledger](physical_metrics.csv), "
             "[physical robustness](physics_robustness.csv), [stage diagnostics](failure_stages.csv), and [causal diagnostics](causal_effects.csv)",
             "- [Training metrics](training_metrics.csv), [latency](inference_latency.csv), [compute](compute_accounting.csv), "
             "[frozen checkpoints](checkpoint_manifest.json), and [reproduction](reproduce.md)",
             "- " + ", ".join(f"[{label.replace('-', ' ')}]({details['mp4']})" for label,details in media.items()),
             "- [Verified offline W&B archive](wandb/offline.tar.gz)", ""]
    (out/"REPORT.md").write_text("\n".join(text))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--out",type=Path,default=RESULT)
    args=parser.parse_args()
    torch.set_num_threads(2)
    start=time.perf_counter()
    pack=gather(args.out)
    aggregate,effects=metrics(args.out,pack)
    timing_rows=timing_and_curves(args.out,pack)
    cpu=time.perf_counter()-start
    media,render_time=render_comparisons(args.out,pack)
    receipt=compute(args.out,pack,render_time,cpu)
    make_report(args.out,pack,aggregate,effects,timing_rows,receipt,media)
    print(f"V7 results and {len(media)} actual simulator comparisons written.",flush=True)


if __name__=="__main__":
    main()
