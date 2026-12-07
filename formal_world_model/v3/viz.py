"""Render measured V3 plots and executable rollout GIFs."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from ..visualize import save_chart

COLORS={"A":"#566e85","B":"#b8793b","C":"#746399","D":"#147763","H":"#a06563",
        "N":"#459bb0","L":"#255577","F":"#2b3441"}
LAYOUT=("Compact","Tokens","AST","Executed")
DISTURBANCE=(0,.1,.2,.3,.4)
FIELDS=("approach","acquire","transport","release")


def csvs(folder,name):
    with (folder/f"{name}.csv").open() as fp:
        return list(csv.DictReader(fp))


def f(r,key):
    entry=r.get(key)
    return float(entry) if entry not in (None,"") else np.nan


def style(ax,title,y,x=None):
    ax.set_title(title,fontsize=10)
    ax.set_ylabel(y)
    if x: ax.set_xlabel(x)
    ax.grid(axis="y",alpha=.25)
    ax.set_axisbelow(True)
    ax.spines[["right","top"]].set_visible(False)


def line_capacity(ax,rows,split,title):
    for m,name in zip("ABCD",LAYOUT):
        xx=sorted([r for r in rows if r["suite"]==split and r["model"]==m],key=lambda r:f(r,"parameters"))
        p=np.asarray([f(r,"parameters") for r in xx])
        ax.plot(p,[100*f(r,"success") for r in xx],marker="o",label=name,color=COLORS[m])
        ax.fill_between(p,[100*f(r,"ci_lower") for r in xx],[100*f(r,"ci_upper") for r in xx],
                        alpha=.10,color=COLORS[m])
    ax.set_xscale("log")
    style(ax,title,"Success (%)","Neural parameters")
    ax.legend(frameon=False,fontsize=7)


def draw(folder):
    capacity=csvs(folder,"capacity_scaling")
    samples=csvs(folder,"sample_efficiency")
    eff=csvs(folder,"inference_efficiency")
    metrics=csvs(folder,"metrics")
    predict=csvs(folder,"action_prediction")
    edit=csvs(folder,"frozen_program_edits")
    factors=csvs(folder,"capacity_substitution")
    for suffix in ("capacity_and_training","conditions_and_generalization","execution_and_latency"):
        fig,axes=plt.subplots(2,3,figsize=(13,7.7),layout="constrained")
        if suffix=="capacity_and_training":
            fig.suptitle("Neural capacity and training requirements")
            line_capacity(axes[0,0],capacity,"iid","Familiar compositions")
            line_capacity(axes[0,1],capacity,"composition","Held-out compositions")
            ax=axes[0,2]
            for m in "AD":
                pool=[r for r in samples if r["model"]==m and r["suite"]=="composition" and r["phase"]!="primitive"]
                values=[]
                for n in sorted({f(r,"demos") for r in pool}):
                    values.append((n,mean(f(r,"success") for r in pool if f(r,"demos")==n)))
                ax.plot([x[0] for x in values],[100*x[1] for x in values],marker="o",color=COLORS[m],label=m)
            ax.set_xscale("log")
            ax.legend(frameon=False)
            style(ax,"Nested demonstration subsets","Composition success (%)","Unique demonstrations")
            ax=axes[1,0]
            for kind in "ABCD":
                rows=[r for r in metrics if r["model"]==kind and r["phase"]=="primary" and r["stage"]=="final"
                      and r["suite"]=="composition" and r["noise"]=="0.0" and r["intervention"]=="none"]
                for size in sorted({f(r,"size") for r in rows}):
                    found=[r for r in rows if f(r,"size")==size]
                    if found:
                        n=f(found[0],"flops_per_action_estimate")*3*f(found[0],"optimizer_steps")*f(found[0],"batch")
                        ax.scatter(n,100*mean(f(r,"success") for r in found),color=COLORS[kind],s=30)
            ax.set_xscale("log")
            style(ax,"Training arithmetic","Composition success (%)","Estimated training FLOPs")
            ax=axes[1,1]
            for split,marker in (("iid","o"),("composition","s")):
                entries=[r for r in factors if r["suite"]==split and np.isfinite(f(r,"factor"))]
                if entries:
                    ax.plot([100*f(r,"target") for r in entries],[f(r,"factor") for r in entries],
                            marker=marker,label=split)
            if ax.lines: ax.legend(frameon=False)
            else: ax.text(.5,.52,"No common measured threshold",ha="center",transform=ax.transAxes,fontsize=8)
            style(ax,"Measured capacity substitution","A / D parameters","Target success (%)")
            ax=axes[1,2]
            mid=[r for r in metrics if r["size"]=="500" and r["phase"] in ("primary","extra_features")
                 and r["suite"]=="composition" and r["noise"]=="0.0" and r["intervention"]=="none"]
            xx=[mean(f(r,"success") for r in mid if r["model"]==m) for m in "ABCDL"]
            ax.bar(range(5),100*np.asarray(xx),color=[COLORS[m] for m in "ABCDL"])
            ax.set_xticks(range(5),["Goal","Tokens","AST","Active","Active +\ngeometric"],fontsize=8)
            style(ax,"Program information at the 500K tier","Composition success (%)")
        elif suffix=="conditions_and_generalization":
            fig.suptitle("Physics robustness, frozen edits, and conditioning")
            ax=axes[0,0]
            for m in "ABCD":
                rows=[r for r in metrics if r["model"]==m and r["phase"]=="primary" and r["size"]=="500"
                      and r["suite"]=="composition" and r["intervention"]=="none" and r["held_physics"]=="False"
                      and r["independent_physics"]=="False"]
                values=[mean(f(r,"success") for r in rows if f(r,"noise")==n) for n in DISTURBANCE]
                ax.plot(np.array(DISTURBANCE)*100,np.array(values)*100,marker="o",color=COLORS[m],label=m)
            ax.legend(frameon=False)
            style(ax,"Increasing movement disturbance","Composition success (%)","Noise (%)")
            ax=axes[0,1]
            for i,m in enumerate("ABCD"):
                rows=[r for r in edit if r["model"]==m and r["phase"]=="primary" and r["edit_type"]=="all"]
                ax.bar([i-.17,i+.17],[100*mean(f(r,"edited_success") for r in rows if r["held_physics"]==tag)
                                      for tag in ("False","True")],width=.30,color=COLORS[m])
                ax.patches[-1].set_hatch("//")
            ax.set_xticks(range(4),list("ABCD"))
            style(ax,"Frozen program editing (hatched = unfamiliar)","Edited-task success (%)")
            ax=axes[0,2]
            controls=("none","null","shuffle","operation","argument","pc","equivalent")
            source=[r for r in metrics if r["model"]=="D" and r["phase"]=="primary" and r["size"]=="500"
                    and r["suite"]=="composition" and r["held_physics"]=="True"]
            ax.bar(range(len(controls)),[100*mean(f(r,"success") for r in source if r["intervention"]==x)
                                        for x in controls],color=COLORS["D"])
            ax.set_xticks(range(len(controls)),controls,rotation=28,ha="right",fontsize=8)
            style(ax,"Pre-forward condition interventions","Success (%)")
            ax=axes[1,0]
            for j,split in enumerate(("iid","composition_ood")):
                pred=[r for r in predict if r["phase"]=="primary" and r["size"]=="500" and r["split"]==split]
                ax.bar(np.arange(4)+(.18 if j else -.18),[mean(f(r,"entropy") for r in pred if r["model"]==m) for m in "ABCD"],
                       width=.31,label=split,color=("#397ba7","#a96a41")[j])
            ax.set_xticks(range(4),list("ABCD"))
            ax.legend(frameon=False,fontsize=7)
            style(ax,"Predictive entropy by condition","Nats")
            ax=axes[1,1]
            for m,p in (("A","primary"),("D","primary"),("H","learned_hierarchy"),("N","numeric"),("L","extra_features")):
                vals=[r for r in metrics if r["model"]==m and r["phase"]==p and r["size"]=="500" and r["suite"]=="composition"
                      and r["intervention"]=="none" and r["held_physics"]=="True"]
                ax.bar(m,100*mean(f(r,"success") for r in vals),color=COLORS[m])
            style(ax,"Subgoal and hierarchy controls","OOD composition success (%)")
            ax=axes[1,2]
            for m,s in (("A",500),("D",500)):
                subset=[r for r in capacity if r["model"]==m and f(r,"nominal_size")==s and r["suite"] in ("iid","composition","arguments")]
                ax.plot(range(len(subset)),[100*f(r,"success") for r in subset],marker="o",color=COLORS[m],label=m)
            ax.set_xticks(range(3),("Familiar","New programs","New arguments"),fontsize=8)
            style(ax,"Argument and control-flow generalization","Success (%)")
            ax.legend(frameon=False)
        else:
            fig.suptitle("Execution cost, operation completion, and replicates")
            ax=axes[0,0]
            for item in capacity:
                if item["suite"]!="iid": continue
                m=item["model"]
                r=[x for x in eff if x["model"]==m and x["size"]==item["nominal_size"] and x["batch"]=="1"]
                if r:
                    ax.scatter(mean(f(x,"end_to_end_us_per_action") for x in r),100*f(item,"success"),color=COLORS[m],
                               label=m if item["nominal_size"]=="100" else None)
            style(ax,"End-to-end decisions and success","IID success (%)","Batch-1 µs / action")
            ax.legend(frameon=False)
            ax=axes[0,1]
            rr=[r for r in eff if r["model"]=="D" and r["batch"]=="1"]
            sizes=sorted({f(r,"size") for r in rr})
            flat=[mean(f(r,"interpreter_us") for r in rr if f(r,"size")==size) for size in sizes]
            neural=[mean(f(r,"neural_us") for r in rr if f(r,"size")==size) for size in sizes]
            xx=np.arange(len(sizes))
            ax.bar(xx,flat,color="#ac6842",label="Interpreter")
            ax.bar(xx,neural,bottom=flat,color="#367ca6",label="Neural forward")
            ax.set_xticks(xx,[f"{n:g}K" for n in sizes])
            style(ax,"Interpreter and neural time","Batch-1 µs / action")
            ax.legend(frameon=False,fontsize=7)
            ax=axes[0,2]
            for i,m in enumerate("AD"):
                rows=[r for r in metrics if r["model"]==m and r["phase"]=="primary" and r["size"]=="500"
                      and r["suite"]=="composition" and r["noise"]=="0.0" and r["intervention"]=="none"]
                vals=[]
                for op in FIELDS:
                    a=sum(f(r,f"{op}_op_episodes") for r in rows)
                    b=sum(f(r,f"{op}_op_episodes_completed") for r in rows)
                    vals.append(100*(a-b)/max(a,1))
                ax.bar(np.arange(4)+(.17 if i else -.17),vals,width=.30,color=COLORS[m],label=m)
            ax.set_xticks(range(4),list(FIELDS),rotation=20)
            style(ax,"Operation-level failure","Attempted episodes with no completion (%)")
            ax.legend(frameon=False)
            ax=axes[1,0]
            for m in "ABCD":
                rows=[r for r in metrics if r["model"]==m and r["phase"]=="primary" and r["size"]=="500"
                      and r["suite"]=="composition" and r["noise"]=="0.0" and r["intervention"]=="none"]
                rows=sorted(rows,key=lambda r:r["seed"])
                ax.plot(range(len(rows)),[100*f(r,"success") for r in rows],marker="o",label=m,color=COLORS[m])
            ax.set_xticks(range(3),("1741","2647","3571"))
            style(ax,"Individual training seeds","Composition success (%)")
            ax.legend(frameon=False,ncols=2,fontsize=7)
            ax=axes[1,1]
            rows=[r for r in capacity if r["suite"]=="composition" and r["nominal_size"]=="500"]
            for i,m in enumerate("ABCD"):
                row=next(r for r in rows if r["model"]==m)
                y,low,high=[100*f(row,k) for k in ("success","ci_lower","ci_upper")]
                ax.errorbar(i,y,[[max(y-low,0)],[max(high-y,0)]],fmt="o",capsize=3,color=COLORS[m])
            ax.set_xticks(range(4),list("ABCD"))
            style(ax,"Paired episode-bootstrap intervals","Composition success (%)")
            ax=axes[1,2]
            for m in "AD":
                rows=[r for r in metrics if r["model"]==m and r["phase"]=="primary" and r["size"]=="500"
                      and r["suite"]=="composition" and r["intervention"]=="none" and r["held_physics"]=="False"
                      and r["independent_physics"]=="False"]
                ax.scatter([100*f(r,"violation") for r in rows],[100*f(r,"success") for r in rows],
                           color=COLORS[m],label=m,alpha=.65)
            style(ax,"Violations under true execution","Success (%)","Episodes with violations (%)")
            ax.legend(frameon=False)
        save_chart(fig,folder/f"{suffix}.png")
        plt.close(fig)


def movie(row,path):
    frames=[]
    count=len(row["actions"])
    marks=np.unique(np.linspace(0,count,min(72,count+1)).round().astype(int))
    palette=("#f7f4e8","#354351","#dfa077","#9cc5bb")
    colors=("#c54445","#399267","#396eaa")
    actions=("UP","DOWN","LEFT","RIGHT","PICK","DROP","STAY")
    ops=("NO CONDITION","APPROACH","ACQUIRE","TRANSPORT","RELEASE")
    source=row["source"]
    font=ImageFont.load_default()
    for t in marks:
        s=row["states"][t]
        image=Image.new("RGB",(424,290),"#fafbfd")
        d=ImageDraw.Draw(image)
        d.text((9,6),f"{row['key']}  |  {'success' if row['success'] else 'failure'}",font=font,fill="#223348")
        for i,line in enumerate(textwrap.wrap(source,70)[:4]):
            d.text((9,22+i*11),line,font=font,fill="#475569")
        top=78
        for i in range(64):
            a,b=divmod(i,8)
            x,y=9+b*24,top+a*24
            d.rectangle((x,y,x+24,y+24),fill=palette[s["terrain"][i]],outline="#d6dce2")
            if i in s["bins"]:
                d.text((x+2,y+2),"A" if i==s["bins"][0] else "B",font=font,fill="#294439")
            if s["objects"][i]>0:
                color=colors[(s["objects"][i]-1)%3]
                d.ellipse((x+7,y+7,x+17,y+17),fill=color,outline="#263041" if s["objects"][i]>3 else None)
            if i==s["agent"]:
                d.rectangle((x+3,y+3,x+21,y+21),outline="#1c2e48",width=3)
        x=210
        i=min(int(t),max(0,count-1))
        c=row["conditions"][i] if count else {"op":0,"target":64,"pc":0,"identity":0,"repairs":0}
        d.text((x,80),f"Step {t} of {count}",font=font,fill="#223348")
        d.text((x,99),f"Operation {ops[c['op']]} | PC {c['pc']}",font=font,fill="#223348")
        target=c["target"]
        if target<64:
            d.text((x,117),f"Marker {c['identity']} | target {target//8},{target%8}",font=font,fill="#223348")
        if count and t<count:
            d.text((x,135),f"Neural action {actions[row['actions'][i]]}",font=font,fill="#223348")
            d.text((x,151),f"Observed outcome code {row['events'][i]}",font=font,fill="#223348")
            for k,p in enumerate(row["probabilities"][i]):
                d.rectangle((x+k*26,202-28*p,x+16+k*26,202),fill="#397ba7")
                d.text((x+k*26,205),actions[k][0],font=font,fill="#223348")
        d.text((x,225),f"Recoveries {c['repairs']} | held {s['held']}",font=font,fill="#223348")
        d.text((x,241),"Deposits "+"/".join(map(str,s["counts"])),font=font,fill="#223348")
        frames.append(image)
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=[145]*(len(frames)-1)+[650],loop=0,optimize=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    draw(folder)
    with gzip.open(folder/"representative_rollouts.json.gz","rt") as fp:
        for name,row in json.load(fp).items():
            movie(row,folder/f"{name}.gif")


if __name__=="__main__":
    main()
