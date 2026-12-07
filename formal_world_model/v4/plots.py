"""Scientific figures for the completed V4 study."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import EDIT,LABEL,LEVEL,PHYSICS,QUANT,average,choices,paired,read,summarize

INK={"A":"#006ba4","B":"#a45b1e","C":"#a2347a","D":"#257c56","F":"#6556a5",
     "E":"#565656","G":"#846136","PD":"#818181","CPG":"#6f7731"}
MEASURES={"velocity":"Mean forward velocity (m/s)","return":"Episode return",
          "tracking_mae":"Target-speed MAE (m/s)","stability":"Stable timestep fraction",
          "energy_proxy":"Mean squared command","joint_rmse":"Joint reference RMSE (rad)"}


def start():
    return plt.subplots(figsize=(7.4,4.5),layout="constrained")


def save(fig,dest,name):
    fig.savefig(dest/f"{name}.png",dpi=220)
    fig.savefig(dest/f"{name}.pdf")
    plt.close(fig)


def series(ax,x,ys,arch,err=None,marker="o"):
    ax.errorbar(x,ys,yerr=err,marker=marker,markersize=4,lw=1.35,capsize=3,
                color=INK.get(arch),label=LABEL.get(arch,arch))


def polish(ax,xlabel,ylabel,log=False):
    ax.set(xlabel=xlabel,ylabel=ylabel)
    if log:
        ax.set_xscale("log")
    ax.grid(True,color="#e1e5ec",lw=.6)
    legend,labels=ax.get_legend_handles_labels()
    if legend:
        ax.legend(frameon=False,fontsize=8)


def sweep(rows,x,measure,arch):
    groups=defaultdict(list)
    for r in rows:
        if r["architecture"]==arch and r.get(measure) is not None:
            groups[r[x]].append(r[measure])
    xx=sorted(groups)
    return xx,[np.mean(groups[t]) for t in xx],[np.std(groups[t],ddof=1) if len(groups[t])>1 else 0 for t in xx]


def do_sweep(root,rows,name,x,xlabel,y,cond,ylabel=None):
    fig,ax=start()
    for a in "ACD":
        vals=sweep([r for r in rows if r["condition"]==cond],x,y,a)
        if vals[0]:
            series(ax,vals[0],vals[1],a,vals[2])
    polish(ax,xlabel,ylabel or MEASURES[y],log=True)
    save(fig,root,name)


def build(out,records,rows,compute,timing,intervention,progress):
    dest=out/"plots"
    dest.mkdir(exist_ok=True)
    primary=[r for r in rows if r["regime"]=="primary"]
    focus=[r for r in primary if r["width"]==64]
    capacity=[r for r in primary if r["architecture"] in "ACD"]
    sample=[r for r in rows if r["regime"]=="sample"]+[r for r in focus if r["architecture"] in "AC"]
    totals={r["id"]:r for r in compute}
    sample=[{**r,**{k:totals[r["id"]][k] for k in ("teacher_search_plus_used_demo_steps",
              "estimated_linear_training_flops","optimizer_updates","optimizer_seconds")}} for r in sample]

    for name,metric,case,ylabel in (
        ("01-velocity-by-capacity","velocity","nominal",None),
        ("02-standard-return-by-capacity","return","standard_return","50 s episode return"),
        ("03-tracking-error-by-capacity","tracking_mae","nominal",None)):
        do_sweep(dest,capacity,name,"parameters","Trainable parameters",metric,case,ylabel)
    do_sweep(dest,sample,"04-velocity-by-samples","training_transitions","Available training transitions","velocity","nominal")
    do_sweep(dest,sample,"05-velocity-by-interactions","teacher_search_plus_used_demo_steps",
             "Teacher search plus used demonstration transitions","velocity","nominal")
    do_sweep(dest,sample,"06-velocity-by-training-arithmetic","estimated_linear_training_flops",
             "Estimated linear-layer training FLOPs","velocity","nominal")
    do_sweep(dest,sample,"06b-velocity-by-optimizer-runtime","optimizer_seconds",
             "Optimizer wall time (s)","velocity","nominal")

    fig,ax=start()
    six=[(level,[r for r in rows if r["architecture"]==a and r["width"]==64 and r["condition"]=="nominal"
            and r["regime"] in ("primary","completeness")]) for a,level in sorted(LEVEL.items(),key=lambda kv:kv[1])]
    ax.errorbar([i for i,_ in six],[average(q,"velocity") for _,q in six],
                yerr=[np.std([r["velocity"] for r in q],ddof=1) for _,q in six],
                marker="o",color=INK["C"],capsize=4)
    ax.set_xticks(range(6),[f"{i}\n{q[0]['parameters']:,} params" for i,q in six])
    polish(ax,"Formalization level and neural capacity",MEASURES["velocity"])
    save(fig,dest,"07-formalization-completeness")

    fig,ax=start()
    req=[1.15,2.15,3.15]
    for a in "ACDF":
        model=choices(records,a)
        points=[summarize(model,c,"velocity") for c in ("slow","nominal","fast")]
        series(ax,req,[v for v,_ in points],a,[sd for _,sd in points])
    ax.plot(req,req,color="#9c9c9c",ls="--",lw=.9,label="Target")
    polish(ax,"Requested velocity (m/s)","Actual mean velocity (m/s)")
    save(fig,dest,"08-requested-and-measured-speed")

    def conditions(plot,name,cases,arches,key,ylabel):
        fig,ax=start()
        x=np.arange(len(cases))
        for a in arches:
            m=choices(records,a)
            points=[summarize(m,c,key) for c in cases]
            series(ax,x,[v for v,_ in points],a,[sd for _,sd in points])
        ax.set_xticks(x,[i.replace("_"," ") for i in cases],rotation=23,ha="right")
        polish(ax,"",ylabel)
        save(fig,dest,name)

    conditions(9,"09-frozen-edits",EDIT,"ACDF","velocity",MEASURES["velocity"])
    conditions(10,"10-physics-robustness",PHYSICS,"ACDF","velocity",MEASURES["velocity"])
    conditions(10,"10b-physics-tracking-error",PHYSICS,"ACDF","tracking_mae",MEASURES["tracking_mae"])

    traces={}
    for path in (out/"media").glob("*-final-*.json"):
        traces[path.stem]=read(path)["trace"]
    fig,ax=start()
    for a in "ACD":
        trace=traces.get(f"{a}-final-push")
        if trace:
            series(ax,[r["time"] for r in trace],[r["velocity"] for r in trace],a,marker=None)
    ax.axvline(3.6,color="#8e4f2f",ls="--",label="Impulse")
    polish(ax,"Simulated seconds","Forward velocity (m/s)")
    save(fig,dest,"11-perturbation-recovery")

    fig,ax=start()
    for a in "ABCDF":
        r=[r for r in primary if r["architecture"]==a and r["condition"]=="nominal"]
        ax.scatter([m["velocity"] for m in r],[m["energy_proxy"] for m in r],s=23,alpha=.75,
                   color=INK[a],label=LABEL[a])
    polish(ax,MEASURES["velocity"],MEASURES["energy_proxy"])
    save(fig,dest,"12-control-energy-by-velocity")

    trace=traces["C-final-nominal"]
    t=[r["time"] for r in trace]
    fig,axes=plt.subplots(3,2,figsize=(9,6),layout="constrained",sharex=True)
    titles=("Rear hip","Rear knee","Rear ankle","Front hip","Front knee","Front ankle")
    for j,ax in enumerate(axes.flat):
        ax.plot(t,[r["reference"][j] for r in trace],lw=1,color="#8a8a8a",label="Reference")
        ax.plot(t,[r["joints"][j] for r in trace],lw=1,color=INK["C"],label="Actual")
        ax.set(title=titles[j],ylabel="Radians")
        ax.grid(alpha=.25)
    axes[0,0].legend(frameon=False)
    axes[2,0].set_xlabel("Simulated seconds")
    axes[2,1].set_xlabel("Simulated seconds")
    save(fig,dest,"13-joint-trajectories")

    fig,ax=start()
    for c in ("nominal","push","edited"):
        trace=traces.get(f"D-final-{c}")
        if trace:
            ax.plot([r["time"] for r in trace],[r["residual"] for r in trace],lw=1.1,label=c)
    polish(ax,"Simulated seconds","Learned residual L2 magnitude")
    save(fig,dest,"14-learned-residual")

    for scope,metric,suffix in (("fixed_observation","mean_action_l2","actions"),
                                ("closed_loop","velocity","rollouts")):
        fig,ax=start()
        entries=[r for r in intervention if r["scope"]==scope]
        kinds=sorted({r["intervention"] for r in entries})
        x=np.arange(len(kinds))
        for a in "CD":
            series(ax,x,[average([r for r in entries if r["intervention"]==k and r["architecture"]==a],metric)
                        for k in kinds],a)
        ax.set_xticks(x,[k.replace("_"," ") for k in kinds],rotation=27,ha="right")
        polish(ax,"", "Change in action L2 norm" if suffix=="actions" else MEASURES["velocity"])
        save(fig,dest,"15-interventions-"+suffix)

    nom={r["id"]:r for r in primary if r["condition"]=="nominal"}
    for device in ("cpu","gpu-single","gpu-batch"):
        fig,ax=start()
        for a in "ABCDF":
            these=[r for r in timing if r["architecture"]==a and r["device"]==device]
            ax.scatter([r["us_per_action"] for r in these],[nom[r["id"]]["velocity"] for r in these],
                       s=18,c=INK[a],label=LABEL[a],alpha=.75)
        polish(ax,"Controller latency (µs/action)",MEASURES["velocity"],True)
        save(fig,dest,"16-latency-"+device)
    fig,ax=start()
    comparisons=[(a,paired(choices(records,"A"),choices(records,a),"nominal","velocity")) for a in "BCDF"]
    for i,(a,result) in enumerate(comparisons):
        ax.hlines(i,result["lo"],result["hi"],color=INK[a],lw=2)
        ax.scatter(result["by_seed"],[i]*len(result["by_seed"]),color=INK[a],s=26,alpha=.66)
        ax.scatter(result["mean"],i,marker="D",color=INK[a],s=35)
    ax.axvline(0,color="#999999",ls="--",lw=1)
    ax.set_yticks(range(len(comparisons)),[LABEL[a] for a,_ in comparisons])
    polish(ax,"Paired difference vs compact A (m/s)","")
    save(fig,dest,"17-paired-differences-and-seeds")

    fig,ax=start()
    for a in "ACD":
        trace=traces.get(f"{a}-final-edited")
        if trace:
            ax.plot([r["time"] for r in trace],[r["velocity"] for r in trace],color=INK[a],lw=1,label=LABEL[a])
    trace=traces["C-final-edited"]
    ax.plot([r["time"] for r in trace],[r["target"] for r in trace],color="#333333",ls="--",label="Target")
    polish(ax,"Simulated seconds","Forward velocity (m/s)")
    save(fig,dest,"18-continuous-frozen-program-switches")

    progress=[r for r in progress if r["regime"]=="primary" and r["width"]==64]
    for name in ("nominal","unfamiliar","edited"):
        fig,axes=plt.subplots(3,2,figsize=(11,8),layout="constrained",sharex=True)
        for y,ax in zip(QUANT,axes.flat):
            for a in "ABCDF":
                xx,mean,sd=sweep([r for r in progress if r["condition"]==name],"epoch",y,a)
                ax.plot(xx,mean,c=INK[a],lw=1.55,label=LABEL[a] if y==QUANT[0] else None)
                ax.fill_between(xx,np.array(mean)-sd,np.array(mean)+sd,color=INK[a],alpha=.09)
            ax.set_ylabel(MEASURES[y])
            ax.grid(alpha=.22)
        axes[0,0].legend(frameon=False,ncol=2,fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("Training epoch")
        save(fig,dest,"training-progress-"+name)

    by_id=defaultdict(list)
    for observation in progress:
        by_id[observation["id"]].append(observation)
    for run in records:
        history=run["run"]
        if history and history["media_root"] and run["id"] not in by_id:
            for event in history["epochs"]:
                for case,metrics in event["conditions"].items():
                    by_id[run["id"]].append({"epoch":event["epoch"],"condition":case,**metrics})
    for run in records:
        history=run["run"]
        if not history or not history["media_root"]:
            continue
        path=out/history["media_root"]
        figures=by_id[run["id"]]
        fig,axes=plt.subplots(3,2,figsize=(10.8,7.4),layout="constrained",sharex=True)
        for y,ax in zip(QUANT,axes.flat):
            for name,color in zip(("nominal","unfamiliar","edited"),("#006ba4","#cb6027","#257c56")):
                measured=[m for m in figures if m["condition"]==name]
                ax.plot([m["epoch"] for m in measured],[m[y] for m in measured],color=color,lw=1.45,label=name)
            ax.axvline(history["best"]["epoch"],color="#777777",ls="--",lw=.9,
                       label="Best validation")
            ax.grid(alpha=.25)
            ax.set_ylabel(MEASURES[y])
        for ax in axes[-1]:
            ax.set_xlabel("Epoch")
        axes[0,0].legend(ncol=2,fontsize=7,frameon=False)
        fig.suptitle(f"{LABEL[run['config']['arch']]} · {run['parameters']:,} parameters · seed {run['config']['seed']}")
        save(fig,path,"progress-metrics")

    for name,x,regimes,axis in (
        ("07b-completeness-by-capacity","parameters",("primary","completeness","completeness_capacity"),"Neural parameters"),
        ("07c-completeness-by-samples","training_transitions",("primary","sample","completeness","completeness_sample"),"Training transitions")):
        fig,ax=start()
        for a,level in sorted(LEVEL.items(),key=lambda kv:kv[1]):
            measurements=[r for r in rows if r["regime"] in regimes and r["architecture"]==a and r["condition"]=="nominal"
                          and (x!="training_transitions" or r["width"]==64)]
            xx,mean,sd=sweep(measurements,x,"velocity",a)
            ax.errorbar(xx,mean,yerr=sd,marker="o",markersize=4,lw=1.2,capsize=3,label=f"Level {level}")
        polish(ax,axis,MEASURES["velocity"],True)
        save(fig,dest,name)
