"""Static scientific figures for the frozen physical comparison."""
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import LABELS, avg,read

COLORS={"A":"#526678","B":"#c87246","C":"#9a6ab0","D":"#127f7a","E":"#247cb1","F":"#355288",
        "expert":"#33333d","gradient":"#9c8248","v5_estimator":"#4d805c"}


def draw(out,results):
    scores,summary,by_seed,pairs,causal,runs,latency,_,eqs=results
    dest=out/"plots"; dest.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,4.75),layout="constrained")
    def finish(name,x="",y=""):
        if x: ax.set_xlabel(x)
        if y: ax.set_ylabel(y)
        labels=ax.get_legend_handles_labels()
        if labels[0]: ax.legend(frameon=False,ncol=min(4,len(labels[0])),fontsize=8)
        ax.grid(axis="y",alpha=.22,zorder=0)
        for ext in ("png","pdf"): fig.savefig(dest/f"{name}.{ext}",dpi=200)
        ax.clear()

    present=[a for a in "ABCDEF" if any(r["config"]["architecture"]==a for r in runs)]
    for a in present:
        lines=defaultdict(list)
        for r in runs:
            if r["config"]["architecture"]!=a: continue
            x=[v["step"] for v in r["history"]]
            y=[v["validation_mse_n2"] for v in r["history"]]
            ax.plot(x,y,alpha=.19,color=COLORS[a])
            for i,j in zip(x,y): lines[i].append(j)
        ax.plot(sorted(lines),[np.mean(lines[i]) for i in sorted(lines)],label=a,color=COLORS[a])
    ax.set_yscale("log")
    finish("01-validation-action-loss","Optimizer updates","Held-out demonstration MSE (N²)")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.75),layout="constrained")
    kinds=("familiar","v5_topology","novel_static","novel_mid_episode","axis_swap")
    order=[*present,"gradient"]
    width=.76/len(order)
    for i,a in enumerate(order):
        entries=[next((r for r in summary if r["architecture"]==a and r["suite"]==k),None) for k in kinds]
        centers=np.arange(len(kinds))-.38+width*(i+.5)
        ax.bar(centers,[v["success"] if v else 0 for v in entries],width=width*.96,color=COLORS[a],label=a,zorder=2)
        for k,v in zip(centers,entries):
            if v: ax.scatter([k]*len(v["per_seed"]),v["per_seed"],s=8,c="#202932",zorder=5)
    ax.set_xticks(range(len(kinds)),["Familiar","V5 topology","New expressions","Definition edit","Axis swap"])
    ax.set_ylim(0,1.08)
    finish("02-frozen-closed-loop-success",y="Success on expert-confirmed tasks")
    claimed=[p for p in pairs if p["contrast"] in ("D minus B","D minus C","E minus D","E minus C") and p["suite"]!="axis_swap"]
    for i,r in enumerate(claimed):
        v=r["difference"]
        ax.errorbar(i,v,yerr=[[max(0.,v-r["interval_low"])],[max(0.,r["interval_high"]-v)]],
                    fmt="o",color=COLORS[r["contrast"][0]],capsize=3)
    ax.axhline(0,color="#83898f",ls="--",lw=1)
    ax.set_xticks(range(len(claimed)),[r["contrast"]+"\n"+r["suite"].replace("_"," ") for r in claimed],rotation=43,ha="right",fontsize=8)
    finish("03-paired-comparisons",y="Success difference with 95% intervals")

    chosen=[r for r in causal if r["architecture"]=="D" and r["suite"]=="novel_mid_episode"]
    r0=next((r for r in summary if r["architecture"]=="D" and r["suite"]=="novel_mid_episode"),None)
    if r0 and chosen:
        chosen=[{"intervention":"correct","accuracy":r0["success"]},*chosen]
        ax.bar(range(len(chosen)),[r["accuracy"] for r in chosen],color=["#14827b",*["#bd8354"]*(len(chosen)-1)])
        ax.set_xticks(range(len(chosen)),[r["intervention"].replace("_"," ") for r in chosen],rotation=25,ha="right")
        ax.set_ylim(0,1.05)
        finish("04-intermediate-value-interventions",y="Frozen structural edit success")
    for a in present:
        files=sorted((out/"evaluation").glob(f"full-{a}-s1741*.json"))
        if not files: continue
        data=read(files[0])["traces"].get("novel_mid_episode")
        if data is None: continue
        y=[r["values"][0][0] for r in data["rows"]]
        t=np.arange(len(y))*.05
        ax.plot(t,y,color=COLORS[a],label=a,lw=1.4)
        target=[r["values"][0][8] for r in data["rows"]]
    if ax.lines:
        ax.plot(t,target,"--",color="#444d56",label="Target")
        ax.axvline(3,color="#9298a1",ls=":")
        finish("05-new-definition-edit-response","Simulated time (s)","Current exact expression value")
    x=[]; execution=[]; neural=[]
    for a in present:
        r=[v for v in latency if v["architecture"]==a]
        if r: x.append(a); execution.append(avg(r,"execution_us")/1000); neural.append(avg(r,"total_us")/1000-execution[-1])
    if x:
        ax.bar(x,execution,label="Deterministic execution",color="#9a7887")
        ax.bar(x,neural,bottom=execution,label="Neural, marshalling and assignment",color="#437c99")
        finish("06-single-control-step-latency",y="Median CPU latency (ms)")
    for a in present:
        r=[v["action_mae_newtons"] for v in eqs if v["model"].startswith(a+"-")]
        if r:
            ax.boxplot(r,positions=["ABCDEF".index(a)],widths=.55,showfliers=False,patch_artist=True,
                       boxprops={"facecolor":COLORS[a],"alpha":.64})
    ax.set_xticks(["ABCDEF".index(a) for a in present],present)
    finish("07-equivalent-program-action-drift",y="Paired force discrepancy (N)")
    for a in (*present,"gradient"):
        entries=[r for r in scores if r["suite"]=="robustness" and r["architecture"]==a and
                 r["intervention"]=="normal" and r["expert_confirmed_feasible"]]
        roles=("full","partial","hidden","unfamiliar","disturbed")
        if entries:
            ax.plot(roles,[avg([r for r in entries if r["variant"]==k],"success") for k in roles],
                    marker="o",color=COLORS[a],label=a)
    ax.set_ylim(0,1.04)
    finish("08-uncertain-physics",y="Frozen success")
    selected=[r for r in scores if r["architecture"]=="F" and r["suite"]=="novel_mid_episode"]
    if selected:
        variants=("initial","current_only","normal")
        for v in variants:
            rows=[r for r in selected if r["intervention"]==v]
            ax.scatter([r["actual_objective_improvement"] for r in rows],
                       [r["predicted_objective_improvement"] for r in rows],
                       s=16,alpha=.7,label=v.replace("_"," "))
        x=[r[k] for r in selected for k in ("actual_objective_improvement","predicted_objective_improvement")]
        ax.plot([min(x),max(x)],[min(x),max(x)],"--",lw=1,color="#59636c")
        finish("09-interleaved-objective-forecast","Measured one-step objective improvement",
               "Predicted one-step objective improvement")
    plt.close(fig)
