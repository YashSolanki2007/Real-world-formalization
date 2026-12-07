"""Scientific plots for matched frozen rollout measurements."""
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import mean,read

INK={"A":"#587180","B":"#ad7757","C":"#8b62a7","D":"#087e78","E":"#bad1a0",
     "F":"#24719f","G":"#9d5e77","H":"#556a90","Y":"#627134","Z":"#917b70","contact":"#ae732a",
     "expert":"#33374d","gradient":"#7e8d90","geometric":"#aaa0ac","analytical":"#ab6d67","random":"#c28e68"}


def figures(out,measured):
    rows,summary,seeds,paired,causal,runs,latency,cost,eqs,refinement=measured
    root=out/"plots";root.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8.9,4.7),layout="constrained")
    def done(name,x="",y=""):
        if x:ax.set_xlabel(x)
        if y:ax.set_ylabel(y)
        handles,labels=ax.get_legend_handles_labels()
        if handles:ax.legend(frameon=False,ncol=min(4,len(handles)),fontsize=8)
        ax.grid(axis="y",alpha=.18)
        for ext in ("png","pdf"):fig.savefig(root/f"{name}.{ext}",dpi=200)
        ax.clear()
    idx={(r["architecture"],r["suite"]):r for r in summary}
    for key in "ACDBEFH":
        pool=[r for r in runs if r["config"]["architecture"]==key]
        if not pool:continue
        points=defaultdict(list)
        for r in pool:
            for item in r["history"]:points[item["step"]].append(item["validation_mse"])
            ax.plot([x["step"] for x in r["history"]],[x["validation_mse"] for x in r["history"]],
                    color=INK[key],alpha=.2,lw=1)
        xs=sorted(points)
        ax.plot(xs,[np.mean(points[x]) for x in xs],label=key,color=INK[key])
    ax.set_yscale("log")
    done("01-controlled-training","Optimizer updates","Demonstration validation MSE")
    families=("familiar","structural","structural_edit","axis_feasible","novel_temporal")
    allowed=[a for a in ("A","B","C","D","E","F","G","H","contact","expert") if any((a,f) in idx for f in families)]
    span=.8/len(allowed)
    for k,a in enumerate(allowed):
        x=np.arange(len(families))-.4+span*(.5+k)
        subset=[idx.get((a,f)) for f in families]
        ax.bar(x,[r["mean_success"] if r else 0 for r in subset],width=span*.93,color=INK[a],label=a)
        for xp,r in zip(x,subset):
            if r:ax.scatter([xp]*len(r["per_seed"]),r["per_seed"],s=10,color="#1c3241",zorder=4)
    ax.set(ylim=(0,1.06),xticks=range(len(families)),
           xticklabels=("Familiar","New expressions","Structural edits","Feasible axis swap","Novel temporal"))
    done("02-primary-frozen-success",y="Episode success")
    cohort=[r for r in paired if r["contrast"] in ("D minus A","D minus C","D minus E") and r["suite"] in families]
    for i,r in enumerate(cohort):
        v=r["paired_difference"]
        ax.errorbar(i,v,yerr=[[max(0,v-r["lower_95"])],[max(0,r["upper_95"]-v)]],fmt="o",capsize=3,color="#127f7b")
    ax.axhline(0,ls="--",lw=1,color="#81888d")
    ax.set_xticks(range(len(cohort)),[f"{p['contrast']}\n{p['suite'].replace('_',' ')}" for p in cohort],rotation=34,ha="right",fontsize=8)
    done("03-paired-primary-differences",y="Paired scene-cluster difference with 95% interval")
    subset=[r for r in causal if r["architecture"]=="D" and r["suite"]=="structural"]
    if subset and ("D","structural") in idx:
        labels=["correct",*[z["intervention"].replace("_"," ") for z in subset]]
        val=[idx["D","structural"]["mean_success"],*[z["success"] for z in subset]]
        ax.bar(range(len(labels)),val,color=["#087e78",*["#bb8869"]*(len(labels)-1)])
        ax.set_xticks(range(len(labels)),labels,rotation=44,ha="right",fontsize=8)
        ax.set_ylim(0,1)
        done("04-blueprint-and-physical-ablation",y="Held-out expression success")
    for a in ("A","C","D","E","F","contact"):
        paths=sorted((out/"evaluation").glob(f"full-{a}-s1741*.json")) if a!="contact" else [out/"evaluation"/"full-contact.json"]
        if not paths or not paths[0].exists():continue
        view=read(paths[0])["traces"].get("structural_edit/midpoint/familiar/normal")
        if view:
            t=np.arange(len(view["records"]))*view["dt"]
            z=[r[0][0] for r in view["records"]]
            ax.plot(t,z,label=a,color=INK[a])
            target=[r[0][1] for r in view["records"]]
    if ax.lines:
        ax.plot(t,target,label="Threshold",ls="--",color="#444d58")
        ax.axvline(4.16,ls=":",color="#7f8591")
        done("05-frozen-definition-edit","Simulation time (s)","Active expression value (m)")
    for a in "ACD":
        variants=("familiar","unfamiliar","disturbance","noise","motor_noise")
        val=[mean([r for r in rows if r["architecture"]==a and r["mode"]=="normal" and
                   r["suite"]=="robustness" and r["physics"]==k and r["family"]=="place_a"],"success") for k in variants]
        ax.plot(range(len(val)),val,label=a,color=INK[a],marker="o")
    ax.set_xticks(range(5),["Familiar","Unfamiliar","Disturbance","Observation noise","Motor noise"])
    ax.set_ylim(0,1.05)
    done("06-robustness",y="Frozen success")
    x=[]; exact=[]; nn=[]
    for a in "ACDBEFH":
        q=[r for r in latency if r["architecture"]==a]
        if not q:continue
        x.append(a);exact.append(mean(q,"execution_ms"));nn.append(mean(q,"neural_marshalling_ms"))
    if x:
        ax.bar(x,exact,label="Dynamic formal evaluation",color="#786481")
        ax.bar(x,nn,bottom=exact,label="Neural and marshalling",color="#36738c")
        done("07-end-to-end-latency",y="Median single-observation CPU time (ms)")
    if refinement:
        kind=("initial","current","physical_only","normal","shuffled_forecast")
        for i,k in enumerate(kind):
            q=[r for r in refinement if r["mode"]==k and r["suite"]=="structural_edit"]
            if q:ax.bar(i,q[0]["success"],color=INK["F"] if k=="normal" else "#a47962")
        ax.set_xticks(range(len(kind)),[k.replace("_"," ") for k in kind])
        ax.set_ylim(0,1.05)
        done("08-symbolic-lookahead-interventions",y="Mid-episode structural success")
    if eqs:
        q={}
        for a in "ACDBEF":
            vals=[r["same_state_action_mae"] for r in eqs if r["architecture"]==a and r["same_state_action_mae"] is not None]
            if vals:q[a]=vals
        if q:
            ax.boxplot(q.values(),patch_artist=True,tick_labels=list(q),showfliers=False,
                       boxprops={"facecolor":"#82a7b1","alpha":.62})
            done("09-equivalent-program-actions",y="Same-state command discrepancy")
    plt.close(fig)
