"""Produce the paired V25 scientific report and reproducible figures."""

import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
from statistics import mean,stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


NAME={"A":"Frozen V24","B":"Additional raw sensors","C":"Raw + executable features","D":"Corrected features",
      "E":"Fully learned dynamics search","F":"Fixed-blueprint residual search","G":"Editable residual search",
      "P":"Analytical-only search"}
EDITS={"base":"Original","numeric":"Coefficient","improved":"Trend proposal","calibrated":"Calibrated equations",
       "removed":"Remove traction","structural":"New slope term","new_combo":"New module pairing",
       "unfamiliar":"New quantity (ignored)","wrong":"Wrong physics"}


def read(path):
    return json.loads(path.read_text())


def load(folder):
    return [read(path) for path in sorted(folder.glob("*.json"))]


def subset(runs,**fields):
    return [r for r in runs if all(r.get(k,r["variant"].get(k))==v for k,v in fields.items())]


def cases(runs,length=None,group=None):
    return [row for r in runs for row in r["rows"] if (length is None or row["skills"]==length)
            and (group is None or row["group"]==group)]


def fmt(rows):
    return f"{sum(r['success'] for r in rows)}/{len(rows)}" if rows else "—"


def rate(rows,key):
    return mean([float(r[key]) for r in rows]) if rows else float("nan")


def design(runs,length=None):
    return {(r["seed"],x["case_seed"],x["skills"],x["group"]):float(x["success"])
            for r in runs for x in r["rows"] if length is None or x["skills"]==length}


def paired(a,b,length=None):
    x,y=design(a,length),design(b,length)
    common=x.keys()&y.keys()
    shifts=defaultdict(list)
    for k in common:
        shifts[k[0]].append(x[k]-y[k])
    estimates=[mean(values) for values in shifts.values()]
    if not estimates:
        return "—"
    value=mean(estimates)
    if len(estimates)==3:
        margin=4.303*stdev(estimates)/3**.5
        return f"{100*value:+.1f} pp [{100*(value-margin):+.1f}, {100*(value+margin):+.1f}]"
    return f"{100*value:+.1f} pp"


def result_plots(root,core,edits,pred,sample,capacity,compact):
    plots=root/"plots"
    plots.mkdir(exist_ok=True)
    figure,axes=plt.subplots(1,2,sharey=True,figsize=(10,4))
    for ax,terrain in zip(axes,("flat","uneven")):
        for method in "ABCDEFG":
            runs=subset(core,method=method,terrain=terrain)
            if not runs:
                continue
            lengths=(1,4,10,20)
            ax.plot(lengths,[rate(cases(runs,k,"composition"),"success") for k in lengths],marker="o",label=method)
        ax.set(title="Flat" if terrain=="flat" else "Official rough terrain",
               xlabel="Skills per course",xticks=(1,4,10,20),ylim=(0.,1.04))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Task success rate")
    axes[1].legend(ncol=2,loc="lower left")
    figure.tight_layout()
    figure.savefig(plots/"course-length.png",dpi=180)
    plt.close(figure)
    rows=[("Analytical","P","base"),("Persistence","Persistence","none"),("Learned","E","base"),
          ("Fixed residual","F","base"),("Editable residual","G","base")]
    figure,ax=plt.subplots(figsize=(8.8,4))
    for i,(label,key,profile) in enumerate(rows):
        chosen=[r["groups"]["all"]["normalized_mae"] for r in pred
                if r["method"]==key and r["profile"]==profile and r.get("regime")=="mixed" and not r.get("update")]
        if chosen:
            for step in (0,1): ax.bar(i+(step-.5)*.30,mean(v[step] for v in chosen),width=.30,
                                      color=("#3a6e93","#ec9653")[step],label=("20 ms","60 ms")[step] if i==0 else None)
    ax.set(xticks=range(len(rows)),xticklabels=[r[0] for r in rows],ylabel="Mean absolute error (normalized)")
    ax.legend()
    figure.tight_layout()
    figure.savefig(plots/"prediction-errors.png",dpi=180)
    plt.close(figure)
    figure,ax=plt.subplots(figsize=(10.2,4.8))
    chosen=list(EDITS)
    for j,key in enumerate(("success","fall")):
        values=[]
        for label in chosen:
            rows=cases(subset(edits,method="G",profile=label),20)
            values.append((rate(rows,"success") if key=="success" else
                           mean(r["status"]=="fall" for r in rows)) if rows else 0.)
        ax.bar([i+(j-.5)*.34 for i in range(len(chosen))],values,width=.34,
               color=("#25827c","#c45d53")[j],label=("Complete","Fall")[j])
    ax.set(xticks=range(len(chosen)),xticklabels=[EDITS[k] for k in chosen],ylim=(0.,1.04),
           ylabel="Rate on rough 20-skill courses")
    ax.tick_params(axis="x",labelrotation=26)
    ax.legend()
    figure.tight_layout()
    figure.savefig(plots/"physics-edits.png",dpi=180)
    plt.close(figure)
    figure,(ax,bx)=plt.subplots(1,2,figsize=(10,4))
    early=[*sample,*subset(edits,method="G",profile="base",seed=17)]
    for mode in ("B","G"):
        points=[]
        for r in early:
            if r["variant"]["method"]!=mode or r["terrain"]!="uneven":
                continue
            n=int(r["variant"]["regime"].removeprefix("contexts")) if r["variant"]["regime"].startswith("contexts") else 3600
            points.append((n*21,rate(cases([r],20),"success")))
        if points:
            x,y=zip(*sorted(set(points)))
            ax.plot(x,y,marker="o",label=mode)
    widths=[*capacity,*subset(edits,method="G",profile="base",seed=17)]
    series=sorted({(r["parameters"],rate(cases([r],20),"success")) for r in widths if r["terrain"]=="uneven"})
    if series:
        x,y=zip(*series)
        bx.plot(x,y,marker="o",color="#25827c",label="Original motor (15 courses)")
    compact_rough=subset(compact,method="G",terrain="uneven")
    if compact_rough:
        bx.scatter([compact_rough[0]["parameters"]],[rate(cases(compact_rough,20),"success")],
                   color="#c45d53",marker="D",label="Compact motor (25 courses)")
    ax.set(xlabel="Branch label transitions",ylabel="Rough 20-skill success",ylim=(0.,1.04))
    bx.set(xlabel="Deployed neural parameters",ylabel="Rough 20-skill success",ylim=(0.,1.04))
    if ax.get_legend_handles_labels()[0]: ax.legend()
    if bx.get_legend_handles_labels()[0]: bx.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(plots/"efficiency.png",dpi=180)
    plt.close(figure)
    figure,ax=plt.subplots(figsize=(8.5,4))
    methods=list("ABCDEFG")
    for index,method in enumerate(methods):
        rough=cases(subset(core,method=method,terrain="uneven"))
        if rough:
            ax.bar(index-.17,mean(r["status"]=="fall" for r in rough),width=.34,color="#c45d53",
                   label="Fall rate" if index==0 else None)
            ax.bar(index+.17,mean(r["passed"]/r["skills"] for r in rough),width=.34,color="#25827c",
                   label="Mean fraction of skills passed" if index==0 else None)
    ax.set(xticks=range(len(methods)),xticklabels=methods,ylim=(0.,1.04),
           xlabel="Controller",ylabel="Fraction on rough terrain")
    ax.legend()
    ax.grid(axis="y",alpha=.18)
    figure.tight_layout()
    figure.savefig(plots/"rough-failures.png",dpi=180)
    plt.close(figure)


def report(root):
    core=load(root/"core")
    edits=load(root/"edits")+load(root/"calibrated")
    domains=load(root/"domain")
    shifts=load(root/"shifts")
    sample=load(root/"sample")
    capacity=load(root/"capacity")
    task_edits=load(root/"task-edit")
    compact=load(root/"compact")
    staged=load(root/"v24-staged")
    pred=read(root/"predictions.json")
    result_plots(root,core,edits,pred,sample,capacity,compact)
    all_runs=core+edits+domains+shifts+sample+capacity+task_edits+compact+staged
    rows=[row for r in core for row in r["rows"]]
    for run in all_runs:
        assert run["hash_before"]==run["hash_after"]
    lines=["# V25 · Editable executable physics for Unitree Go1","",
           "V25 retains V24's task runtime and 46,116-parameter Go1 motor. It introduces a separate dimension-checked "
           "mathematical program and a learned residual model. Candidate actions are generated from the same frozen motor "
           "and use the same bounded joint offsets. Training uses actual simulated branch outcomes. During evaluation the "
           "search evaluates mathematical and neural predictions while MuJoCo advances only the selected action.","",
           f"The primary comparison includes {len(rows):,} method–scene episodes, three independent training seeds and "
           f"{len(all_runs)} held-out benchmark records across the primary and secondary sweeps.","",
           "Executable physics with learned corrections reduced 60 ms physical prediction error. The editable "
           "action-search controller completed fewer rough courses than the original motor. The frozen Go1 "
           "edits provide evidence that equations can change predictions, with no reliable improvement in "
           "rough-course success. The narrower motor comparison is a single-seed pilot.","",
           "## Matched flat and rough benchmark","",
           "Each seed supplies 100 unseen courses per terrain, with 25 scenes for each of 1, 4, 10 and 20 skills, and "
           "25 additional familiar four-skill courses. The rough terrain comes from the official V24 model. A separate "
           "reference check reproduced V24's first 14 rough outcomes as 8/14 on 20-skill courses.","",
           "| Method | Neural params | Flat familiar | Flat unseen | Rough familiar | Rough unseen | Rough 20 skills | Paired difference vs A, rough 20 (95% CI) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    ref=subset(core,method="A",terrain="uneven")
    for method in "ABCDEFG":
        flat=subset(core,method=method,terrain="flat")
        rough=subset(core,method=method,terrain="uneven")
        if flat and rough:
            lines.append(f"| {method} · {NAME[method]} | {flat[0]['parameters']:,} | "
                         +" | ".join(fmt(t) for t in (cases(flat,group="familiar"),cases(flat,group="composition"),
                            cases(rough,group="familiar"),cases(rough,group="composition"),cases(rough,20)))
                         +f" | {paired(rough,ref,20)} |")
    lines.extend(["","Intervals are paired across the three training/evaluation seed groups. They describe seed-level "
                  "uncertainty for this experiment. The initial B/C/D sweep used logits directly. The primary comparison "
                  "converts logits to the training score scale and shares the switching margin with physics search. The "
                  "initial sweep remains in the artifact folder.","",
                  "## Independent physical prediction audit","",
                  "MAE summarizes all candidates at 2,940 independent contexts across seven terrains. "
                  "A learned predictive standard deviation is tested using empirical 90% interval coverage. Errors are "
                  "normalized per quantity, then averaged. Extra geometry inputs and training labels are shared.",
                  "",
                  "| Predictor | 20 ms normalized MAE | 60 ms normalized MAE | 60 ms vx MAE (m/s) | Coverage at 60 ms | Candidate regret |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key,profile in (("Persistence","none"),("P","base"),("P","calibrated"),("E","base"),("F","base"),("G","base"),("G","calibrated")):
        p=[r["groups"]["all"] for r in pred if r["method"]==key and r["profile"]==profile and r["regime"]=="mixed" and not r["update"]]
        if not p: continue
        cov="—" if p[0]["coverage_90"] is None else f"{mean(c[1] for r in p for c in r['coverage_90']):.1%}"
        lines.append(f"| {key} · {EDITS.get(profile,profile)} | {mean(r['normalized_mae'][0] for r in p):.3f} | "
                     f"{mean(r['normalized_mae'][1] for r in p):.3f} | {mean(r['mae'][0][1] for r in p):.3f} | "
                     f"{cov} | {mean(r['candidate_regret'] for r in p):.3f} |")
    lines.extend(["","## Physics edits with frozen neural weights","",
                  "| Edit | 60 ms normalized MAE | Change in predicted values | Predictive scale | Mean correction at 60 ms | Rough 20 skills | Rough 20 falls | Paired difference vs G original (95% CI) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    original=subset(edits,method="G",profile="base")
    for k,title in EDITS.items():
        p=[r for r in pred if r["method"]=="G" and r["profile"]==k and r["regime"]=="mixed" and not r["update"]]
        selected=subset(edits,method="G",profile=k)
        sample_rows=cases(selected,20)
        if p and selected:
            lines.append(f"| {title} | {mean(r['groups']['all']['normalized_mae'][1] for r in p):.3f} | "
                         f"{mean(r.get('change_from_unedited',0.) for r in p):.3f} | "
                         f"{mean(r['groups']['all']['normalized_sigma'] for r in p):.3f} | "
                         f"{mean(r['groups']['all']['correction'][1] for r in p):.3f} | {fmt(sample_rows)} | "
                         f"{sum(r['status']=='fall' for r in sample_rows)}/{len(sample_rows)} | {paired(selected,original,20)} |")
    lines.extend(["","## Matched action-search ablation","",
                  "These methods share the 45 rough 20-skill scenes and the original motor. The search variants "
                  "share seven candidates and the same cost. A executes the motor output directly.","",
                  "| Outcome model | Rough 20 successes |","|---|---:|"])
    shared=design(original,20)
    for key,group in (("A · Original motor",ref),("E · Fully learned",subset(core,method="E",terrain="uneven")),
                      ("P · Analytical only",subset(edits,method="P",profile="base")),
                      ("F · Fixed residual",subset(edits,method="F",profile="base")),
                      ("G · Editable residual",original)):
        picked=design(group,20)
        match=picked.keys()&shared.keys()
        if match:
            lines.append(f"| {key} | {int(sum(picked[k] for k in match))}/{len(match)} |")
    lines.extend(["","The numerical traction edit used 0.55. An independent seed-707 calibration found a low-slip "
                  "demand/load proxy near 0.54 at its 90th percentile. This is a measured proxy, with no hidden test "
                  "friction coefficient supplied to the controller. The calibrated equations are a separate file "
                  "selected on the same validation split. The reserved slope term projects standard gravity along a "
                  "ray-measured terrain angle and was absent from every training blueprint. The new output quantity "
                  "has no trained vocabulary slot and therefore leaves controller predictions unchanged.",""])
    if (root/"toy.json").exists():
        toy=read(root/"toy.json")
        lines.append("In the controlled drag example, the frozen residual's mean velocity MAE changed from "
                     + " to ".join(f"{mean(x['mae_mps'][k] for x in toy):.3g} m/s" for k in ("original","unseen_drag"))
                     + f" after adding the reserved term. An incorrect term gave {mean(x['mae_mps']['wrong_drag'] for x in toy):.4f} m/s.")
    lines.extend(["","## Additional physical settings","",
                  "| Terrain | A | B | E | G |","|---|---:|---:|---:|---:|"])
    for t,label in (("mild","6° slope"),("slope9","9° slope"),("steep","13° slope"),("low","Low friction"),
                    ("patches","Variable friction"),("combined","Combined slope and variable friction")):
        setting=subset(shifts,terrain=t)
        if setting:
            lines.append(f"| {label} | "+" | ".join(fmt(cases(subset(setting,method=m))) for m in ("A","B","E","G"))+" |")
    lines.extend(["","Each entry pools familiar four-skill courses and unseen 1-, 4- and 20-skill courses. "
                  "The 9° sweep yielded a few one-skill successes. All tested controllers failed every 13° "
                  "course. Raw records preserve task familiarity and course length for each terrain."])
    lines.extend(["","| Training regime on rough courses | A | B | E | G |","|---|---:|---:|---:|---:|"])
    for k in ("flat","mixed"):
        lines.append(f"| {k} | "+" | ".join(fmt(cases(subset(domains,terrain="uneven",method=m,regime=k),20))
                                           for m in ("A","B","E","G"))+" |")
    lines.extend(["","## Control cost and failures on rough terrain","",
                  "| Method | Falls | Mean skills passed | Tracking MAE (m/s) | Slip proxy (m/s) | Clearance (m) | Tilt | Yaw-rate MAE (rad/s) | Work proxy (J) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for m in "ABCDEFG":
        runs=subset(core,method=m,terrain="uneven")
        r=cases(runs)
        if not r: continue
        lines.append(f"| {m} | {sum(t['status']=='fall' for t in r)} | {mean(t['passed']/t['skills'] for t in r):.1%} | "
                     +" | ".join(f"{rate(r,k):.3f}" for k in ("velocity_mae","slip_proxy","clearance","tilt","yaw_rate_mae","work_proxy"))
                     +" |")
    lines.extend(["","| Method | Mean distance before failure (m) | Mean successful 20-skill time (s) | Contact pairs/tick | Math (µs) | Predictor (µs) | Score (µs) | Total CPU (µs) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for m in "ABCDEFG":
        runs=subset(core,method=m,terrain="uneven")
        r=cases(runs)
        if not r: continue
        failed=[x for x in r if not x["success"]]
        completed=[x for x in cases(runs,20) if x["success"]]
        times=[t for run in runs for t in run["timing"]]
        active=sum(t["active_ticks"] for t in times)
        timing={key:1e6*sum(t[key] for t in times)/max(active,1.) for key in
                ("sensing_seconds","interpreter_seconds","simulator_seconds","policy_seconds",
                 "math_seconds","predictor_seconds","score_seconds")}
        lines.append(f"| {m} | {rate(failed,'distance'):.2f} | {rate(completed,'seconds'):.2f} | "
                     f"{rate(r,'contact_pairs_per_tick'):.2f} | "
                     +" | ".join(f"{timing[k]:.1f}" for k in ("math_seconds","predictor_seconds","score_seconds"))
                     +f" | {sum(timing.values()):.1f} |")
    lines.extend(["","Timing is batch wall time per active 20 ms tick on the CPU. Searching occurs every third tick. "
                  "The unmodified V24 model uses the feet-only contact scene, so contact pairs are logged separately "
                  "from falls and cannot measure general body collisions. Work is integrated absolute actuator power.",
                  "","## Task blueprint edits","",
                  "| Variant | Terrain | Live task edits passed |","|---|---|---:|"])
    for m,k in (("A","base"),("G","base"),("G","structural")):
        for t in ("flat","uneven"):
            active=[r for r in cases(subset(task_edits,method=m,profile=k,terrain=t)) if r["group"].startswith("live") and r["edited_program"]]
            if active:
                lines.append(f"| {m} {k} | {t} | {sum(r['success'] and r['edit_applied'] for r in active)}/{len(active)} |")
    lines.extend(["","## Compute and artifacts","",
                  "The main fitting job trained the three seeds, a flat-only regime and width ablations on one H200. "
                  "The Slurm elapsed times were 3m23s for the main run, 53s for the data-budget runs and 25s for the compact heads. "
                  "GPU-vectorized MJX-Warp was checked separately. Core branch labels and frozen-rollout scoring use native "
                  "MuJoCo. Each primary mixed seed used 3,600 observed contexts and 75,600 branch transitions. "
                  "All primary methods keep the same V24 motor.",""])
    if compact:
        lines.extend(["The compact-motor pilot uses a separately distilled width-96 backbone. It passed 30/30 in each "
                      "nominal primitive and transition gate. Only seed 17 was run at this backbone size.","",
                      "| Compact architecture | Deployed parameters | Flat 20 skills | Rough 20 skills |",
                      "|---|---:|---:|---:|"])
        for m in ("A","B","G"):
            group=subset(compact,method=m)
            if group:
                lines.append(f"| {m} | {group[0]['parameters']:,} | {fmt(cases(subset(group,terrain='flat'),20))} | "
                             f"{fmt(cases(subset(group,terrain='uneven'),20))} |")
        lines.append("")
    if staged:
        lines.extend(["## V24 two-model reference","",
                      "The original V24 motor and PPO instructor were rerun in native MuJoCo on seed 17's matched "
                      "courses. They use the unchanged V24 controller and sensor interface.","",
                      "| Terrain | Deployed parameters | Familiar 4 skills | Unseen 20 skills |",
                      "|---|---:|---:|---:|"])
        for r in staged:
            groups=r["rows"]
            familiar=[x for x in groups if x["group"]=="familiar"]
            long_course=[x for x in groups if x["group"]=="composition" and len(x["expectations"])==20]
            lines.append(f"| {r['terrain']} | {r['motor_params']+r['instructor_params']:,} | "
                         f"{fmt(familiar)} | {fmt(long_course)} |")
        lines.append("")
    lines.extend(["## Artifacts",""])
    lines.extend([
                  "- [Reproduction and interface](../../v25/README.md)",
                  "- [Course-length plot](plots/course-length.png)","- [Prediction errors](plots/prediction-errors.png)",
                  "- [Frozen physics edits](plots/physics-edits.png)","- [Parameters and physical label budget](plots/efficiency.png)",
                  "- [Falls and partial completion](plots/rough-failures.png)",
                  "- [Original executable physics](physics/base.phys)",
                  "- [Physics with the held-out slope term](physics/structural.phys)",
                  "- [Calibrated physics](physics/calibrated.phys)",
                  "- [Prediction audit](predictions.json)","- [Slurm receipt](slurm.tsv)"])
    if (root/"rough-terrain-matched.mp4").exists():
        lines.append("- [Matched 20-skill rough-terrain replay](rough-terrain-matched.mp4)")
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    report(cli.parse_args().root)
