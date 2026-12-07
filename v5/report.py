"""Report V5 using saved episodes, trained seed groups, and paired test tickets."""
import argparse
from collections import defaultdict
import csv
import json
import re
from pathlib import Path

import numpy as np

ARCH="ABCDEF"
NOTES={"A":"Observation only","B":"Numeric conditioning","C":"Formal scratch","D":"Interpreter pretraining",
       "E":"Qwen distillation","F":"Executed conditioning"}
STRUCTURAL={"T3","T4","T7","T10"}

def read(path):
    return json.loads(path.read_text())

def write_csv(out,rows):
    values=list(rows)
    names=list(dict.fromkeys(k for r in values for k in r))
    with out.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=names)
        if names: writer.writeheader(); writer.writerows(values)

def mean(rows,key):
    vals=[r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None

def fmt(v,digits=3):
    return f"{v:.{digits}f}" if v is not None else "—"

def select(rows,arch=None,test=None,variant=None,**other):
    return [r for r in rows if (arch is None or r["architecture"]==arch)
        and (test is None or r["test"]==test) and (variant is None or r["variant"]==variant)
        and all(r.get(k)==v for k,v in other.items())]

def load(out):
    models=[read(p) for p in sorted((out/"runs").glob("?-s*.json"))]
    reference=[read(p) for p in sorted((out/"runs").glob("reference-*.json"))]
    if not models: raise ValueError("No finished fits yet")
    return models,reference

def paired(rows,arch_a,arch_b,metric,filter):
    items=[r for r in rows if filter(r) and r.get(metric) is not None and r["seed"] is not None]
    key=lambda r:(r["seed"],r["test"],r["variant"],r["id"])
    a={key(r):r[metric] for r in items if r["architecture"]==arch_a}
    b={key(r):r[metric] for r in items if r["architecture"]==arch_b}
    d=defaultdict(dict)
    for k in sorted(a.keys()&b.keys()):
        d[k[0]][k[1:]]=a[k]-b[k]
    if not d: return None
    tickets=set.intersection(*(set(v) for v in d.values()))
    xs=np.asarray([[d[s][x] for x in sorted(tickets)] for s in sorted(d)])
    rng=np.random.default_rng(105911)
    n,m=xs.shape
    boot=xs[rng.integers(n,size=(10000,n,1)),rng.integers(m,size=(10000,1,m))].mean((1,2))
    return {"architecture":arch_a,"reference":arch_b,"metric":metric,"difference":float(xs.mean()),
            "lo":float(np.quantile(boot,.025)),"hi":float(np.quantile(boot,.975)),
            "training_seeds":n,"tickets":m,"per_seed":xs.mean(1).tolist()}

def classify(rows,relative=.05):
    if not rows: return None
    target=[]
    for r in rows:
        for axis in ("x","y"):
            value=r[f"target_{axis}"]
            err=r[f"steady_error_{axis}"]
            target.append(err<= (.10 if abs(value)<.10 else relative*abs(value)))
    return float(np.mean(target))

def analyze(out,models,refs):
    sem=[]
    rows=[]
    learning=[]
    ablation=[]
    compute=[]
    checkpoint=[]
    for item in models+refs:
        cfg=item.get("config",{})
        arch=cfg.get("architecture",item.get("architecture"))
        config={"seed":cfg.get("seed"),"architecture":arch,"parameters":item["parameters"]}
        rows.extend({**r,**config} for r in item["metrics"])
        if not cfg: continue
        for label,events in (("pre",item["semantic_pre"]),("post",item["semantic_post"])):
            sem.extend({"stage":label,**config,**row} for row in events)
        learning.extend({**config,**r} for r in item["epochs"])
        ablation.extend({**r,**config} for r in item["ablations"])
        compute.append({**cfg,**config,"physical_optimizer_steps":cfg["epochs"]*cfg["updates_per_epoch"],
            "physical_optimizer_draws":cfg["epochs"]*cfg["updates_per_epoch"]*cfg["batch"],
            "semantic_optimizer_draws":cfg["semantic_iterations"]*cfg["semantic_batch"],
            "physical_optimizer_seconds":sum(x["physics_optimizer_seconds"] for x in item["epochs"]),
            "validation_seconds":sum(x["validation_seconds"] for x in item["epochs"]),
            "semantic_seconds":item["semantic_wall_seconds"],"run_seconds":item["wall_seconds"],
            "estimated_gpu_hours_within_run":item["wall_seconds"]/3600,"peak_gpu_mib":item.get("gpu_peak_mib"),
            "training_device":item.get("device"),
            "heldout_batched_controller_sim_us_step":mean(item["metrics"],"infer_and_sim_us_step")})
        checkpoint.append({**config,"best_epoch":item["best_epoch"],"matched_training_protocol":cfg,
            "frozen_model_hash":item["weights_sha256_before_and_after"],"verified":item["freeze_verified"],
            "checkpoints":item["checkpoints"],"pretrained":item["pretrained_checkpoint"]})
    raw=[r for r in rows if not r["assignment_enforced"]]
    write_csv(out/"semantic_metrics.csv",sem)
    write_csv(out/"physical_metrics.csv",rows)
    write_csv(out/"training_progress"/"metrics.csv",learning)
    write_csv(out/"numerical_tracking.csv",[r for r in raw if r["test"] in ("T1","T2","T9")])
    write_csv(out/"structural_edits.csv",[r for r in raw if r["test"] in STRUCTURAL])
    write_csv(out/"dynamic_delegation.csv",[r for r in rows if r["test"]=="T5"])
    write_csv(out/"equivalence_tests.csv",[r for r in raw if r["test"]=="T6"])
    write_csv(out/"physics_robustness.csv",[r for r in raw if r["test"] in ("T8","T10")])
    write_csv(out/"conditioning_ablations.csv",ablation)
    write_csv(out/"compute_accounting.csv",compute)
    (out/"checkpoint_manifest.json").write_text(json.dumps(checkpoint,indent=2)+"\n")
    targets=[]
    filters={"familiar":lambda r:r["test"]=="T1","extrapolation":lambda r:r["test"]=="T2",
             "structural":lambda r:r["test"] in ("T3","T4","T7"),
             "unfamiliar":lambda r:r["test"]=="T8" and r["variant"]=="unfamiliar",
             "new_relationship":lambda r:r["test"]=="T10" and r["variant"]=="correct"}
    for a,b in (("D","C"),("E","C"),("E","D"),("D","B"),("D","F"),("E","B"),("E","F")):
        for name,condition in filters.items():
            for key in ("satisfaction","tracking_success","mae"):
                r=paired(raw,a,b,key,condition)
                if r: targets.append({"suite":name,**r})
    write_csv(out/"paired_statistics.csv",targets)
    seed_rows=[]
    for a in list(ARCH)+["expert","feedback","estimator"]:
        for seed in sorted({r["seed"] for r in raw if r["architecture"]==a},key=lambda x:x or 0):
            for suite,condition in filters.items():
                group=[r for r in raw if r["architecture"]==a and r["seed"]==seed and condition(r)]
                if group: seed_rows.append({"architecture":a,"seed":seed,"suite":suite,"episodes":len(group),
                     **{k:mean(group,k) for k in ("satisfaction","tracking_success","mae","rmse")}})
    write_csv(out/"per_seed_metrics.csv",seed_rows)
    return sem,raw,rows,ablation,compute,learning,targets,seed_rows

def last_sem(semantic,arch,split,phase):
    result=[]
    for seed in {r["seed"] for r in semantic if r["architecture"]==arch}:
        values=[r for r in semantic if r["architecture"]==arch and r["seed"]==seed and r["split"]==split
                and r["stage"]==phase and r["task"]=="all"]
        if values: result.append(max(values,key=lambda r:r["step"])["accuracy"])
    return float(np.mean(result)) if result else None

def report(out,models,refs,data):
    semantic,raw,rows,ablation,compute,learning,paired_rows,seed_rows=data
    seecount={a:len([r for r in models if r["config"]["architecture"]==a]) for a in ARCH}
    complete=all(n>=3 for n in seecount.values())
    d=read(out/"dataset_manifest.json")
    teacher=read(out/"expert_validation.json") if (out/"expert_validation.json").is_file() else {}
    teacher_metadata=out/"configs"/"qwen-7b.json"
    if not teacher_metadata.is_file():
        teacher_metadata=out/"configs"/"qwen.json"
    qwen=read(teacher_metadata) if teacher_metadata.is_file() else {}
    phy=lambda a,t,k="satisfaction",v=None:mean(select(raw,a,t,v),k)
    structur=lambda a:mean([r for r in raw if r["architecture"]==a and r["test"] in ("T3","T4","T7")],"tracking_success")
    significant=[r for r in paired_rows if r["suite"]=="structural" and r["metric"]=="tracking_success"
                 and r["training_seeds"]>=3 and r["lo"]>0 and r["reference"]=="C"]
    marks=[r for r in paired_rows if r["suite"]=="structural" and r["metric"]=="tracking_success"
                 and r["training_seeds"]>=3 and r["lo"]>0 and r["architecture"]=="E" and r["reference"]=="D"]
    slurm=out/"slurm_accounting.tsv"
    elapsed_gpu=0.
    if slurm.is_file():
        for line in slurm.read_text().splitlines():
            fields=line.split("\t")
            if len(fields)>5 and fields[4].isdigit():
                devices=re.search(r"(?:^|,)gres/gpu=(\d+)",fields[5])
                if devices:
                    elapsed_gpu+=float(fields[4])*int(devices.group(1))/3600.
    pre=lambda a:last_sem(semantic,a,"structural","pre")
    post=lambda a:last_sem(semantic,a,"structural","post")
    top=[
        "# V5 semantic blueprint execution",
        "",
        f"{len(models)} trained fits and {len(refs)} classical references were evaluated in the two-dimensional force-control simulator. "
        +("The primary matrix contains three independent training seeds for every variant." if complete else
          "The reported matrix is partial. Missing fits are excluded from comparisons."),
        "",
        f"D and E reached {fmt(pre('D'))} and {fmt(pre('E'))} held-out structural semantic accuracy before physical training. "
        f"Their frozen structural tracking-success rates were {fmt(structur('D'))} and {fmt(structur('E'))}, versus {fmt(structur('C'))} for C.",
        "",
        f"The models shared {d['physical_trajectory_count']:,} demonstrations with {d['physical_transitions']:,} transitions. D and E each had {d['semantic_examples']:,} semantic examples per fit. Accounted Slurm allocations totaled {elapsed_gpu:.3f} H200-hours, including the pilot, teacher runs and retries.",
        "",
        "## Measurements",
        "",
        "Rates are fractions. T1 and T2 score mandatory specification satisfaction after settling. Structural success averages T3, T4 and T7. The table uses raw neural actions.",
        "",
        "| Model | Seeds | Parameters | Semantic structure pre → post | T1 satisfaction | T2 satisfaction | Structural success |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for a in list(ARCH)+["expert","feedback","estimator"]:
        q=[r for r in raw if r["architecture"]==a]
        if not q: continue
        top.append(f"| {a} {NOTES.get(a,'')} | {seecount.get(a,'—')} | {q[0]['parameters']:,} | "
                   f"{fmt(pre(a))} → {fmt(post(a))} | {fmt(phy(a,'T1'))} | {fmt(phy(a,'T2'))} | {fmt(structur(a))} |")
    top.extend(["","## Numerical and frozen-edit targets","",
        "| Model | Familiar axes within 5% | Extrapolated axes within 10% | T10 correct | T10 absent | T10 wrong |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for a in "BCDEF":
        if not select(raw,a): continue
        top.append(f"| {a} | {fmt(classify(select(raw,a,'T1')))} | {fmt(classify(select(raw,a,'T2'),.10))} | "
                  + " | ".join(fmt(phy(a,'T10',v=v)) for v in ("correct","absent","incorrect"))+" |")
    top.extend(["", "## Predefined criteria", "",
        "A six-second episode uses 0.05 s control steps. Mandatory tracking tolerances are 0.13 m/s for most objectives. The composition suite uses 0.16 in declared expression units. Main steady-state statistics use ticks 50–119. Three-stage edits use the second half of each segment. A tracking success requires at least 95% mandatory satisfaction after settling. Fixed-assignment success also requires at least 95% of actions within 0.05 N of the assigned value.",
        "",
        f"The expert gate covered {teacher.get('teacher_episodes','—')} episodes. Failed case IDs are recorded in the gate file. Performance is measured with the held-out simulator state and truly executed bounded commands.",
        "",
        "## Research questions", "",
        f"1. **Unseen semantics.** D reached {fmt(pre('D'))} and E {fmt(pre('E'))} on held-out expression structures. The overall accuracy scores numeric outputs within 0.10 and Boolean outputs by exact class.",
        f"2. **Retention after behavioral cloning.** D ended at {fmt(post('D'))} and E at {fmt(post('E'))} on the same semantic benchmark. Semantic heads receive no rehearsal updates during action training.",
        f"3. **Value of Qwen.** {qwen.get('model','Qwen')} provided {qwen.get('verified','—')} verified answers from {qwen.get('attempted','—')} attempts. E replaced {max((r['config']['semantic_teacher_examples'] for r in models if r['config']['architecture']=='E'),default=0):,} interpreter rows per fit. D and E used the same total semantic examples and optimizer draws. " +("E improved paired structural success over D at the prespecified comparison." if marks else "A statistically reliable structural-success gain over D remains unestablished."),
        "4. **Transfer into physical execution.** "+("The paired interval supports a positive structural-success gain for "+", ".join(sorted({r["architecture"] for r in significant}))+" over C." if significant else "The paired comparison yielded no established structural-success gain over C."),
        f"5. **Quantitative attainment.** D and E familiar velocity MAE were {fmt(phy('D','T1','mae'))} and {fmt(phy('E','T1','mae'))} m/s. The numeric tracking CSV includes requested and achieved quantities, steady-state absolute/relative errors, and per-segment settling and overshoot.",
        f"6. **New definitions.** T3 tracking success was {fmt(phy('C','T3','tracking_success'))} for C, {fmt(phy('D','T3','tracking_success'))} for D, and {fmt(phy('E','T3','tracking_success'))} for E. T10 changes the relationship statement while holding physics fixed.",
        f"7. **Dynamic delegation.** E raw fixed-command MAE was {fmt(phy('E','T5','raw_fixed_mae'))} N. The deterministic assignment control scored E tracking satisfaction {fmt(mean(select(rows,'E','T5',assignment_enforced=True),'satisfaction'))}. Compare remaining-axis tracking and raw compliance separately.",
        f"8. **Equivalent programs.** E mean action discrepancy for equivalent mathematical rewrites was {fmt(phy('E','T6','equivalent_action_l2','rewrite'))} N per step. Canonical identifier renaming is implemented in the tokenizer.",
        "9. **Information use.** Blueprint and observation interventions retain common simulator initialization. For each intervention the report records both the initial same-state action delta and the closed-loop change.",
        f"10. **Hidden dynamics.** E unfamiliar-physics satisfaction was {fmt(phy('E','T8','satisfaction','unfamiliar'))}. The robustness tables also include observed, partially specified, hidden and disturbed variants.",
        f"11. **Conventional numeric controller.** Its familiar satisfaction was {fmt(phy('B','T1'))} and structural success was {fmt(structur('B'))}. The comparison has the same data and physical optimizer draws.",
        f"12. **Executed blueprint controller.** Its familiar satisfaction was {fmt(phy('F','T1'))} and structural success was {fmt(structur('F'))}. The audit documents its externally evaluated and nominal-physics information.",
        f"13. **Training compute.** Summed measured semantic pretraining time was {fmt(sum(r['semantic_seconds'] for r in compute),1)} seconds. Physical optimization and evaluation, Qwen generation, data generation and Slurm allocations have separate records.",
        "14. **Efficiency.** The primary study controls physical sample and optimizer budgets. Capacity or sample substitution would require a dedicated matched-performance sweep. Cached single-action CPU timing and one-time compilation costs are in inference_efficiency.csv.",
        "15. **Failure modes.** The preserved rollouts show tracking errors and failures at new objectives. The CSVs distinguish raw failure to honor an assigned force, residual error after an assignment, and transfer under unseen physics.",
        "16. **Hypothesis assessment.** The main evidence is the paired structural-success result in paired_statistics.csv. Interpret semantic exactness, physical success, and intervention behavior as separate outcomes.",
        "",
        "## Artifacts", "",
        "- [Recorded rollouts](media/) and [training progression](training_progress/)",
        "- [Study plots](plots/) and [per-seed metrics](per_seed_metrics.csv)",
        "- [Expanded-tree split audit](split_audit.json), [inference timing](inference_efficiency.csv), and [Slurm allocations](slurm_accounting.tsv)",
        "- [Dataset manifest](dataset_manifest.json) and [checkpoint manifest](checkpoint_manifest.json)",
        "- [Semantic metrics](semantic_metrics.csv), [paired results](paired_statistics.csv), and [compute accounting](compute_accounting.csv)",
        "- [Matched fixed-assignment counterfactuals](fixed_assignment_counterfactuals.csv) and [infeasible action-limit diagnostics](infeasible_diagnostics.csv)",
        "- [Architecture](architecture.md), [language](formal_language_spec.md), and [information access](information_access_audit.md)",
    ])
    if (out/"structural_conditioning_ablations.csv").exists():
        top.append("- [Frozen structural conditioning ablations](structural_conditioning_ablations.csv)")
    marker=out/"wandb"/"verified.json"
    if marker.exists(): top.append("- [Verified native W&B archive](wandb/offline.tar.gz)")
    (out/"REPORT.md").write_text("\n".join(top)+"\n")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--no-plots",action="store_true")
    parser.add_argument("--no-videos",action="store_true")
    args=parser.parse_args()
    out=args.out
    models,refs=load(out)
    data=analyze(out,models,refs)
    report(out,models,refs,data)
    if not args.no_plots:
        from .plots import plot
        plot(out,models,data)
    if not args.no_videos:
        from .plots import videos
        videos(out,models)
    print(f"Report generated for {len(models)} fits.")

if __name__=="__main__":
    main()
