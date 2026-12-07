"""Render V2 comparisons and actual executable rollout traces."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image,ImageDraw

from .v2_report import LABELS,NOISE,avg
from .visualize import save_chart

COLORS={"A_compact":"#63758b","B_natural":"#7668a9","C_formal":"#285e94","D_action_kl":"#af6149",
        "G_constraints":"#36968e","H_process_constraints":"#136a51","I_process_action_kl":"#a266a6",
        "J_privileged_oracle":"#cd8d24"}
DETAIL=("C_formal","D_action_kl","G_constraints","H_process_constraints","I_process_action_kl","J_privileged_oracle")
SHORT={"C_formal":"Neural","D_action_kl":"Action KL","G_constraints":"Constraints",
       "H_process_constraints":"Process + constraints","I_process_action_kl":"KL + process",
       "J_privileged_oracle":"Oracle","F_goal":"Goal","H_process_only":"Process only",
       "uniform_learned_dynamics":"Uniform + learned","random_dynamics":"Random dynamics",
       "generic_reward":"Generic reward","numeric_rules":"Numeric rules","A_compact":"Compact","B_natural":"Language",
       "X_abstract_kl":"Abstract KL"}


def csvs(folder,name):
    with (folder/f"{name}.csv").open() as file:
        return list(csv.DictReader(file))


def f(row,key):
    return float(row[key]) if row.get(key) not in ("",None) else np.nan


def draw(axis,title,y,x=None):
    axis.set(title=title,ylabel=y)
    if x: axis.set_xlabel(x)
    axis.spines[["right","top"]].set_visible(False)
    axis.grid(axis="y",alpha=.24)
    axis.set_axisbelow(True)


def line_data(data,kind,split="composition"):
    return sorted([r for r in data if r["mode"]==kind and r["suite"]==split and r["physics"]=="seen_family"],
                  key=lambda r:f(r,"noise"))


def work(folder):
    raw=csvs(folder,"metrics")
    capability=csvs(folder,"capability_scaling")
    history=csvs(folder,"dynamics_calibration")
    edits=csvs(folder,"strategy_edit_results")
    diversity=csvs(folder,"diversity")
    per_seed=csvs(folder,"per_seed_metrics")
    unseen={r["mode"]:r for r in raw if r["suite"]=="composition" and r["physics"]=="unseen_family"}

    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    fig.suptitle("Uncertainty and execution")
    ax=axes[0,0]
    for k in DETAIL:
        rows=line_data(raw,k)
        ax.plot([100*f(r,"noise") for r in rows],[100*f(r,"success") for r in rows],marker="o",
                ms=4,color=COLORS[k],label=SHORT[k])
    draw(ax,"Compositional success by disturbance rate","Success (%)","Movement disturbance (%)")
    ax.legend(frameon=False,fontsize=7,ncols=2)
    ax=axes[0,1]
    for k in ("C_formal","G_constraints","H_process_constraints","J_privileged_oracle"):
        rows=line_data(raw,k,"iid")
        ax.plot([100*f(r,"noise") for r in rows],[100*f(r,"success") for r in rows],marker="o",
                ms=4,color=COLORS[k],label=SHORT[k])
    draw(ax,"Learned guidance and privileged oracle · IID","Success (%)","Movement disturbance (%)")
    ax.legend(frameon=False,fontsize=7)
    ax=axes[1,0]
    names=("A_compact","B_natural","C_formal","D_action_kl","X_abstract_kl","H_process_constraints","I_process_action_kl",
           "J_privileged_oracle")
    ax.bar(range(len(names)),[100*f(unseen[k],"success") for k in names],color=[COLORS.get(k,"#787f94") for k in names])
    ax.set_xticks(range(len(names)),[SHORT[k] for k in names],rotation=29,ha="right",fontsize=7)
    draw(ax,"Composition under unseen physics","Success (%)")
    ax=axes[1,1]
    for k in (*DETAIL,"A_compact","B_natural","X_abstract_kl"):
        r=unseen[k]
        ax.scatter(100*f(r,"violations"),100*f(r,"success"),color=COLORS.get(k,"#787f94"),
                   label=SHORT.get(k,k),s=34)
    draw(ax,"Task success and constraint violations","Success (%)","Violations (%)")
    ax.legend(frameon=False,fontsize=7,ncols=2)
    save_chart(fig,folder/"uncertainty_and_execution.png")
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    fig.suptitle("Guidance strength and learned capability")
    ax=axes[0,0]
    for key,color in (("sweep_C","#176f55"),("sweep_D","#ac644a")):
        rows=sorted([r for r in raw if r["mode"]==key],key=lambda r:f(r,"lambda_min"))
        xx=np.arange(len(rows))
        ax.plot(xx,[100*f(r,"success") for r in rows],marker="o",color=color,label=key[-1])
        ax.fill_between(xx,[100*f(r,"ci_lower") for r in rows],[100*f(r,"ci_upper") for r in rows],color=color,alpha=.13)
        ax.set_xticks(xx,[f"{f(r,'lambda_min'):g}" for r in rows])
    draw(ax,"Guidance coefficient on unseen physics","Compositional success (%)","λ")
    ax.legend(frameon=False)
    ax=axes[0,1]
    labels=("C_formal","F_goal","G_constraints","H_process_only","H_process_constraints")
    ax.bar(range(len(labels)),[100*f(unseen[k],"success") for k in labels],color="#277d73")
    ax.set_xticks(range(len(labels)),[SHORT[k] for k in labels],rotation=20,ha="right",fontsize=8)
    draw(ax,"Formal guideline complexity","Success (%)")
    for ax,key,title in ((axes[1,0],"success","Hybrid versus standalone capability"),
                         (axes[1,1],"relative_error_reduction","Relative error reduction")):
        for seed in sorted({row["seed"] for row in capability}):
            rows=[r for r in capability if r["seed"]==seed and r["mode"]=="H_process_constraints"]
            ax.plot([100*f(r,"standalone_success") for r in rows],[100*f(r,key) for r in rows],marker="o",label=seed)
        draw(ax,title,"Hybrid success (%)" if key=="success" else "Error reduction (%)","Standalone success (%)")
        ax.legend(frameon=False,fontsize=8)
    save_chart(fig,folder/"guidance_and_capability.png")
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    fig.suptitle("Dynamics and frozen edits")
    ax=axes[0,0]
    for key,name in (("ece10","Calibration error"),("violation_brier","Violation Brier")):
        yy=[avg(f(x,key) for x in history if x["split"]==f"seen_{n}" and x["history"]=="32" and x["horizon"]=="1")
            for n in NOISE]
        ax.plot([100*n for n in NOISE],yy,marker="o",label=name)
    draw(ax,"Calibration versus uncertainty","Error","Movement disturbance (%)")
    ax.legend(frameon=False)
    ax=axes[0,1]
    variants=("0","1","4","8","16","32","shuffled")
    for split,n in (("unseen_0.3","Unseen 30%"),("seen_0.3","Seen 30%")):
        ax.plot(range(len(variants)),[100*avg(f(r,"event_accuracy") for r in history
                                            if r["split"]==split and r["history"]==h and r["horizon"]=="1") for h in variants],
                marker="o",label=n)
    ax.set_xticks(range(len(variants)),variants)
    draw(ax,"History and next-event accuracy","Accuracy (%)","Retained history")
    ax.legend(frameon=False)
    ax=axes[1,0]
    for key in ("C_formal","G_constraints","H_process_constraints","I_process_action_kl","J_privileged_oracle"):
        rr=sorted([r for r in edits if r["mode"]==key and r["edit_type"]=="all"],key=lambda r:f(r,"noise"))
        ax.plot([100*f(r,"noise") for r in rr],[100*f(r,"edited_success") for r in rr],marker="o",
                color=COLORS[key],label=SHORT[key])
    ax.set_xticks((10,30),("10% · seen","30% · unseen"))
    draw(ax,"Paired frozen edits","Edited strategy success (%)")
    ax.legend(frameon=False,fontsize=7,ncols=2)
    ax=axes[1,1]
    for k in ("C_formal","D_action_kl","X_abstract_kl","G_constraints","H_process_constraints","I_process_action_kl"):
        rows=[r for r in diversity if r["mode"]==k]
        x=100*avg(f(r,"successful_trials")/f(r,"repeats") for r in rows)
        valid=[f(r,"unique_given_success") for r in rows if r["unique_given_success"]]
        y=100*avg(valid) if valid else np.nan
        ax.scatter(x,y,color=COLORS.get(k,"#72718a"),label=SHORT[k],s=30)
    draw(ax,"Path diversity at fixed sampling budget","Unique action sequences among successes (%)","Sampled success (%)")
    ax.legend(frameon=False,fontsize=7,ncols=2)
    save_chart(fig,folder/"dynamics_edits_and_diversity.png")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ax=axes[0]
    for k in ("C_formal","F_goal","H_process_constraints","I_process_action_kl","J_privileged_oracle",
              "random_dynamics","generic_reward","numeric_rules"):
        r=unseen[k]
        ax.scatter(f(r,"timing_us_per_action"),100*f(r,"success"),label=SHORT[k],color=COLORS.get(k))
    draw(ax,"Inference time and task success","Success (%)","Amortized µs / active decision")
    ax.legend(frameon=False,fontsize=7)
    ax=axes[1]
    data=[r for r in per_seed if r["suite"]=="composition" and r["physics"]=="unseen_family"
          and r["mode"] in ("C_formal","H_process_constraints","I_process_action_kl")]
    seeds=sorted({r["seed"] for r in data})
    for i,k in enumerate(("C_formal","H_process_constraints","I_process_action_kl")):
        list_r=sorted([r for r in data if r["mode"]==k],key=lambda r:r["seed"])
        y=np.array([100*f(r,"success") for r in list_r])
        low=np.maximum(0,y-np.array([100*f(r,"ci_lower") for r in list_r]))
        high=np.maximum(0,np.array([100*f(r,"ci_upper") for r in list_r])-y)
        ax.errorbar(np.arange(len(seeds))+.19*(i-1),y,yerr=np.stack((low,high)),fmt="o",capsize=3,
                    label=SHORT[k],color=COLORS[k])
    ax.set_xticks(range(len(seeds)),seeds)
    draw(ax,"Seed results with paired episode intervals","Success (%)","Training seed")
    ax.legend(frameon=False,fontsize=7)
    save_chart(fig,folder/"compute_and_seed_intervals.png")
    plt.close(fig)


def movie(record,path):
    tiles=record["size"]
    steps=record["actual_states"]
    indices=np.unique(np.linspace(0,len(steps)-1,min(len(steps),60)).round().astype(int))
    colors=("#ece9dd","#4f5660","#e39675","#8aaf83","#20252d")
    surface=("#e8c578","#90afb9","#c9a1b5","#a1b693","#343b49")
    objects=("#cf4c44","#429651","#486db6")
    frame_images=[]
    action=("Up","Down","Left","Right","Pick","Drop","Stay")
    for index in indices:
        image=Image.new("RGB",(208,260),"#ffffff")
        draw=ImageDraw.Draw(image)
        items,(agent,carrying,*counts)=steps[index]
        name=record["mode"].replace("_"," ")[:28]
        draw.text((8,6),f"{name} · {100*record['case']['noise']:.0f}%",fill="#233242")
        what="Start" if not index else action[record["chosen_actions"][index-1]]
        draw.text((8,21),f"Step {index} · {what}",fill="#233242")
        for i,(terrain,material) in enumerate(zip(record["terrain"],record["surface"])):
            r,c=divmod(i,tiles)
            x,y=8+c*24,39+r*24
            draw.rectangle((x,y,x+24,y+24),fill=colors[terrain],outline="#c0c3bf")
            if terrain!=1:
                draw.rectangle((x+1,y+1,x+5,y+5),fill=surface[material])
            if items[i]>0:
                draw.ellipse((x+7,y+7,x+17,y+17),fill=objects[(items[i]-1)%3],
                             outline="#1a2330" if items[i]>3 else None,width=2)
            if i==agent:
                draw.rectangle((x+2,y+2,x+22,y+22),outline="#222f48",width=3)
                if carrying:
                    draw.ellipse((x+7,y+7,x+17,y+17),fill=objects[carrying-1])
        draw.text((8,238),"Deposits RGB "+" / ".join(map(str,counts)),fill="#233242")
        frame_images.append(image)
    frame_images[0].save(path,save_all=True,append_images=frame_images[1:],
                         duration=[150]*(len(frame_images)-1)+[750],loop=0,optimize=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    folder=p.parse_args().directory
    work(folder)
    with gzip.open(folder/"representative_rollouts.json.gz","rt") as stream:
        examples=json.load(stream)
    for name,record in examples.items():
        movie(record,folder/f"{name}.gif")


if __name__=="__main__":
    main()
