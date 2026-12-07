"""Reproducible plots and synchronized simulator trace videos."""
from collections import defaultdict
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .media import mp4
from .report import ARCH,NOTES,last_sem,mean,select

COLORS=dict(zip(ARCH,("#637084","#007bb5","#dd6a26","#168255","#9d3c87","#6755bf")))

def plot(out,models,data):
    root=out/"plots"
    root.mkdir(exist_ok=True)
    semantic,raw,rows,ablation,compute,learning,paired,per_seed=data
    available=sorted({r["config"]["architecture"] for r in models})
    fig,ax=plt.subplots(figsize=(8,4.7),layout="constrained")
    def finish(name,y=None,x=None):
        if y: ax.set_ylabel(y)
        if x: ax.set_xlabel(x)
        ax.grid(alpha=.22)
        handles,labels=ax.get_legend_handles_labels()
        if handles: ax.legend(frameon=False,fontsize=8,ncol=min(3,len(labels)))
        fig.savefig(root/(name+".png"),dpi=220)
        fig.savefig(root/(name+".pdf"))
        ax.clear()
    def line(label,xx,yy,sd=None):
        ax.errorbar(xx,yy,yerr=sd,marker="o",markersize=4,lw=1.3,capsize=3,
                     color=COLORS.get(label),label=label)
    def byseed(data,key):
        chunks=defaultdict(list)
        for r in data:
            if r.get(key) is not None: chunks[r.get("seed")].append(r[key])
        return list(float(np.mean(v)) for v in chunks.values())
    def campaign(name,cases,key,y):
        for a in available:
            data=[byseed(select(raw,a,t,v),key) for t,v in cases]
            line(a,range(len(cases)),[float(np.mean(x)) if x else np.nan for x in data],
                 [float(np.std(x,ddof=1)) if len(x)>1 else 0 for x in data])
        ax.set_xticks(range(len(cases)),[x[1] or x[0] for x in cases],rotation=20,ha="right")
        finish(name,y)
    for a in "DE":
        for split,style in (("familiar","-"),("structural","--")):
            group=[r for r in semantic if r["architecture"]==a and r["task"]=="all" and
                  r["split"]==split and r["stage"]=="pre"]
            steps=sorted({r["step"] for r in group})
            if steps:
                ax.plot(steps,[mean([r for r in group if r["step"]==s],"accuracy") for s in steps],
                        linestyle=style,color=COLORS[a],label=f"{a} {split}")
    finish("01-semantic-learning","Mean exact semantic accuracy","Pretraining step")
    for a in "CDE":
        yy=[last_sem(semantic,a,"structural",s) for s in ("pre","post")]
        if yy[0] is not None: line(a,[0,1],yy)
    ax.set_xticks([0,1],["Before physical training","After physical training"])
    finish("02-semantic-retention","Held-out semantic accuracy")
    for a in available:
        rr=[r for r in learning if r["architecture"]==a]
        xs=sorted({r["epoch"] for r in rr})
        ax.plot(xs,[mean([r for r in rr if r["epoch"]==e],"validation_loss") for e in xs],
                color=COLORS[a],label=a)
        ax.plot(xs[1:],[mean([r for r in rr if r["epoch"]==e],"loss") for e in xs[1:]],
                color=COLORS[a],alpha=.55,ls="--")
    ax.set_yscale("log")
    finish("03-physical-learning","Action MSE, solid validation and dashed train","Epoch")
    for a in available:
        rr=select(raw,a,"T1")+select(raw,a,"T2")
        targets=sorted({round(r["target_x"],2) for r in rr})
        line(a,targets,[mean([r for r in rr if round(r["target_x"],2)==x],"achieved_x") for x in targets])
    ax.plot([-2.7,2.7],[-2.7,2.7],color="#999999",ls="--")
    finish("04-requested-achieved-speed","Achieved horizontal velocity (m/s)","Requested horizontal velocity (m/s)")
    campaign("05-tracking-error",[("T1",None),("T2",None)],"mae","Velocity tracking MAE (m/s)")
    campaign("06-mandatory-satisfaction",[(i,None) for i in ("T1","T2","T3","T4","T5","T7","T9")],
             "satisfaction","Mandatory satisfaction")
    campaign("07-edit-complexity",[(i,None) for i in ("T3","T4","T7","T10")],
             "tracking_success","Structural tracking success")

    for name,col,xs in (("08-expression-depth","expr_depth",None),
                       ("09-blueprint-length","tokens",(0,50,75,110,160,256))):
        for a in available:
            simple=select(raw,a)
            groups=defaultdict(list)
            for r in simple:
                x=r[col] if xs is None else next((i for i in xs[1:] if r[col]<=i),xs[-1])
                groups[x].append(r)
            X=sorted(groups)
            line(a,X,[mean(groups[x],"tracking_success") for x in X])
        finish(name,"Tracking success",col.replace("_"," "))
    for i,a in enumerate(available):
        data=[mean(select(rows,a,"T5",assignment_enforced=enforce),"tracking_success") for enforce in (False,True)]
        if all(x is not None for x in data): line(a,[0,1],data)
    ax.set_xticks([0,1],["Raw action","Explicit assignment"])
    finish("10-dynamic-delegation","Tracking success on predicted axis objectives")
    campaign("11-equivalence",[("T6",v) for v in ("rename","rewrite","reorder")],"equivalent_action_l2",
             "Mean action discrepancy (N)")
    campaign("12-hidden-physics",[("T8",v) for v in ("full","partial","hidden","unfamiliar","disturbed")],
             "satisfaction","Mandatory satisfaction")
    for name,kinds in (("13-history-ablation",("no_history","shuffle_obs")),
          ("14-blueprint-ablation",("null","shuffle","swap_program","number","remove_definition","clause_mask","as_preference"))):
        for a in available:
            score=[mean([r for r in ablation if r["architecture"]==a and r["intervention"]==kind],"satisfaction")
                   for kind in kinds]
            if any(x is not None for x in score): line(a,range(len(kinds)),[np.nan if x is None else x for x in score])
        ax.set_xticks(range(len(kinds)),[x.replace("_"," ") for x in kinds],rotation=20,ha="right")
        finish(name,"Mandatory satisfaction after manipulation")
    for a in "DE":
        val=[r for r in per_seed if r["architecture"]==a and r["suite"]=="structural"]
        if val: ax.scatter([r["seed"] for r in val],[r["tracking_success"] for r in val],label=a,color=COLORS[a])
    finish("15-verified-distillation","Structural tracking success","Training seed")
    for a in available:
        rr=[r for r in compute if r["architecture"]==a]
        ax.scatter([r["semantic_seconds"]+r["physical_optimizer_seconds"] for r in rr],
                   [r["physical_transitions"] for r in rr],label=a,color=COLORS[a])
    finish("16-compute-and-samples","Available physical training transitions","Optimizer plus semantic-stage seconds")
    plt.close(fig)

def videos(out,models):
    root=out/"media"/"comparisons"
    root.mkdir(exist_ok=True)
    seed=min(r["config"]["seed"] for r in models)
    media=out/"media"
    def files(*pairs):
        return [media/a/f"s{seed}"/(v+".gif") for a,v in pairs]
    specifications={
        "01-numeric-vs-formal":files(("B","T1-base"),("D","T1-base")),
        "02-scratch-vs-semantic":files(("C","T3-base"),("D","T3-base")),
        "03-interpreter-vs-Qwen":files(("D","T3-base"),("E","T3-base")),
        "04-familiar-vs-unfamiliar":files(("D","T8-hidden"),("D","T8-unfamiliar")),
        "05-structural-definition-edit":files(("D","T10-absent"),("D","T10-correct")),
        "06-complete-vs-removed":files(("D","T1-base"),("D","removed-blueprint")),
        "07-frozen-mid-episode-edit":files(("D","T9-no-edit"),("D","T9-base")),
    }
    for r in models:
        a,s=r["config"]["architecture"],r["config"]["seed"]
        root_for_fit=out/"training_progress"/a/f"s{s}"
        epochs=list(dict.fromkeys((0,1,5,10,r["config"]["epochs"])))
        specifications[f"progress-{a}-s{s}"]=[root_for_fit/f"epoch_{i:03d}"/"T1.gif" for i in epochs]
    for name,paths in specifications.items():
        mp=root/(name+".mp4")
        if not mp.exists() and all(f.is_file() for f in paths):
            mp4(paths,mp)
    for p in sorted((out/"media").glob("*/s*/representative-failure.gif")):
        mp=root/f"failure-{p.parent.parent.name}-{p.parent.name}.mp4"
        if not mp.exists(): mp4([p],mp)
