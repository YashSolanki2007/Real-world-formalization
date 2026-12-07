"""Scientific figures for the V5.1 reasoning benchmarks and editable programs."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import TASKS
from .language import STRUCTURE,compile_program
from .report import LABELS,avg,benchmark,read

INK={"A":"#546777","B":"#0075b8","C":"#577ac1","D":"#726440","E":"#00654a","F":"#568a6a",
     "G":"#8d3d5e","H":"#b93355","I":"#745aa4","J":"#846c9f","R":"#a55616",
     "S":"#dd8740","T":"#a38244","U":"#9b367e","V":"#84503d","W":"#1d9a67"}

def mean_seed(data,key):
    groups=defaultdict(list)
    for x in data:
        if x.get(key) is not None: groups[x["seed"]].append(x[key])
    return [float(np.mean(g)) for g in groups.values()]

def figures(root,runs,info):
    groups,summary,curve,tasks,rows,edits,trace,comparisons,cost,matched,teacher=info
    path=root/"plots"; path.mkdir(exist_ok=True)
    models=sorted({q["config"]["model"] for q in runs})
    common=("A","B","E","F","H","R","S","U","V","W")
    have=[a for a in common if a in models]
    f,ax=plt.subplots(figsize=(8.8,4.9),layout="constrained")
    def finish(name,x=None,y=None):
        if x: ax.set_xlabel(x)
        if y: ax.set_ylabel(y)
        ax.grid(alpha=.24,zorder=0)
        handles,labels=ax.get_legend_handles_labels()
        if handles: ax.legend(frameon=False,ncol=min(4,len(handles)),fontsize=8)
        f.savefig(path/f"{name}.png",dpi=210)
        f.savefig(path/f"{name}.pdf")
        ax.clear()
    def line(label,x,ys,sd=None,tag=None):
        ax.errorbar(x,ys,yerr=sd,fmt="-o",ms=3.5,lw=1.25,capsize=2.4,
                    color=INK.get(label),label=tag or label)
    small=[r for r in curve if r["size"]=="small" and r["numerics"]=="hybrid"]
    for name,key,label in (
        ("01-accuracy-updates","update","Optimizer updates"),
        ("02-accuracy-unique-training","distinct_examples_seen","Distinct training examples seen"),
        ("03-accuracy-gpu-time","train_seconds","Measured GPU optimizer time (s)")):
        for a in have:
            points=defaultdict(list)
            for r in small:
                if r["model"]==a: points[r["update"]].append(r)
            xx=sorted(points)
            if not xx: continue
            xs=[avg(points[k],key) for k in xx]
            ys=[avg(points[k],"validation_accuracy") for k in xx]
            sd=[np.std([r["validation_accuracy"] for r in points[k]],ddof=1) if len(points[k])>1 else 0 for k in xx]
            line(a,xs,ys,sd)
        finish(name,label,"IID validation exact accuracy")
    for a in have:
        t=[r for r in tasks if r["model"]==a and r["size"]=="small" and r["numerics"]=="hybrid"
           and r["split"] in ("operations","trees","composition","depth","bindings","condition","counterfactual","equivalence")]
        line(a,range(len(TASKS)),[avg([r for r in t if r["task"]==k],"accuracy") for k in TASKS])
    ax.set_xticks(range(len(TASKS)),TASKS,rotation=34,ha="right")
    finish("04-semantic-task-families",y="Structural task-family exact accuracy")

    common_raw=[r for r in rows if r["size"]=="small" and r["numerics"]=="hybrid"]
    for name,key,bins,axis in (
        ("05-expression-depth","depth",None,"Maximum compiled graph depth"),
        ("06-program-length","length",(0,24,38,56,74,100,256),"Program length bins (upper token bound)"),
        ("07-function-composition-depth","composition_depth",None,"Function-call nesting")):
        for a in have:
            rr=defaultdict(list)
            for r in common_raw:
                if r["model"]!=a: continue
                raw=r[key]
                group=raw if bins is None else next(n for n in bins[1:] if raw<=n)
                rr[group].append(r)
            xx=sorted(rr)
            ys=[avg(rr[k],"correct") for k in xx]
            line(a,xx,ys)
        finish(name,axis,"Held-out exact accuracy")

    def selected_bar(plot,items,title):
        for x,a in enumerate(items):
            g=groups.get(f"{a}-small-hybrid",[])
            if not g: continue
            v=[benchmark(q,"structural") for q in g]
            ax.bar(x,np.mean(v),color=INK[a],width=.63,alpha=.75)
            ax.scatter([x]*len(v),v,color="#17212b",s=13,zorder=3)
        ax.set_xticks(range(len(items)),[f"{a} {LABELS[a]}" for a in items],rotation=24,ha="right")
        finish(plot,y=title)

    selected_bar("08-flat-vs-ast",("A","D","B","E"),"Held-out structural exact accuracy")
    selected_bar("09-ast-vs-recursive",("E","H","R"),"Held-out structural exact accuracy")
    selected_bar("10-answer-vs-trace",("A","B","D","E","V","R","U","W"),"Held-out structural exact accuracy")
    selected_bar("11-curriculum-vs-mixed",("B","C","E","F","H","G","R","S"),"Held-out structural exact accuracy")
    for a in models:
        v=defaultdict(list)
        for r in runs:
            if r["config"]["model"]==a and r["config"]["numerics"]=="hybrid":
                v[r["config"]["parameters"]].append(benchmark(r,"structural"))
        if not v: continue
        xx=sorted(v)
        line(a,xx,[float(np.mean(v[k])) for k in xx])
    ax.set_xscale("log")
    finish("12-semantic-capacity","Trainable parameters","Held-out structural exact accuracy")

    for a in have:
        r=[p["abs_error"] for p in common_raw if p["model"]==a and p["split"]=="numerical" and not p["bool_query"]]
        xx=np.geomspace(.001,65,71)
        if len(r): ax.plot(xx,[float(np.mean(np.array(r)<=v)) for v in xx],lw=1.35,color=INK[a],label=a)
    ax.axvline(.10,color="#8d9398",ls="--",lw=1)
    ax.set_xscale("log")
    finish("13-numerical-error-distribution","Absolute prediction error (log scale)","Cumulative share")
    for a in have:
        r=[p["first_wrong_value"] for p in trace if p["model"]==a and p["size"]=="small"
           and p["numerics"]=="hybrid" and p["split"] in ("depth","composition") and p["first_wrong_value"]>=0]
        if r:
            xs=range(0,min(50,max(r))+1)
            ax.step(xs,[float(np.mean(np.array(r)<=v)) for v in xs],where="post",label=a,color=INK[a])
    finish("14-first-incorrect-execution-step","First failed chronological value event","Share of failed traces")
    for i,a in enumerate(have):
        r=[p for p in edits if p["model"]==a and p["size"]=="small" and p["numerics"]=="hybrid"
           and p["edit_type"]=="equivalence"]
        if r:
            ax.bar(i-.17,avg(r,"edit_response_correct"),width=.34,color="#6483a0",
                   label="Predictions within 0.10" if i==0 else None)
            ax.bar(i+.17,avg(r,"both_correct"),width=.34,color="#169480",
                   label="Both correct" if i==0 else None)
    ax.set_xticks(range(len(have)),have)
    finish("15-equivalent-predictions",y="Share of equivalent program pairs")
    types=("numerical","new_definition","dependency_change","delegation","equivalence","locality")
    for a in have:
        points=[avg([p for p in edits if p["model"]==a and p["size"]=="small" and p["numerics"]=="hybrid" and
                      p["edit_type"]==kind],"both_correct") for kind in types]
        line(a,range(len(types)),points)
    ax.set_xticks(range(len(types)),[v.replace("_"," ") for v in types],rotation=26,ha="right")
    finish("16-frozen-counterfactual-edit","Edit type","Both before and after answers correct")
    if teacher:
        for i,t in enumerate(("answer","trace")):
            scr=[avg([r for r in teacher if r["sample"]==t and r["fewshot"]==x],"correct") for x in (False,True)]
            ax.bar(np.arange(2)+.31*i,scr,width=.31,label=t,color=("#147199","#a8477e")[i])
        ax.set_xticks(np.arange(2)+.155,["Specification only","Worked examples"])
        finish("17-qwen-teacher",y="Verified constrained-choice accuracy")
        for target in ("answer","trace"):
            for few,style in ((False,"--"),(True,"-")):
                pool=[r for r in teacher if r["sample"]==target and r["fewshot"]==few]
                local=defaultdict(list)
                for p in pool:
                    upper=next(c for c in (5,9,13,17,23,43) if p["depth"]<=c)
                    local[upper].append(p["correct"])
                depth=sorted(local)
                ax.plot(depth,[np.mean(local[k]) for k in depth],ls=style,marker="o",ms=3.5,
                        lw=1.25,label=f"{target}, {'examples' if few else 'grammar'}")
        finish("17b-qwen-by-depth","Depth bin upper bound","Verified choice accuracy")

    for a in have:
        r=[p for p in common_raw if p["model"]==a and p.get("structure_expected")]
        if not r: continue
        true=np.asarray([p["structure_expected"] for p in r],bool)
        pred=np.asarray([p["structure_predicted"] for p in r],bool)
        acc=[]
        for j in range(true.shape[1]):
            cases=[np.mean(pred[true[:,j]==side,j]==side) for side in (False,True) if (true[:,j]==side).any()]
            acc.append(np.mean(cases))
        line(a,range(12),acc)
    ax.set_xticks(range(12),[v.replace("_"," ") for v in STRUCTURE],rotation=32,ha="right")
    finish("18-structural-dependency-prediction",y="Mean class recall")
    for a in ("C","F","G","S"):
        r=defaultdict(list)
        for t in small:
            if t["model"]==a: r[t["update"]].append(t["available_curriculum_level"])
        if r:
            x=sorted(r)
            ax.step(x,[np.mean(r[j]) for j in x],where="post",color=INK[a],label=a)
    finish("19-curriculum-progression","Optimizer updates","Highest unlocked curriculum level")
    for style in ("token","continuous","sign","normalized","hybrid"):
        v=[r for r in runs if r["config"]["model"]=="B" and r["config"]["numerics"]==style
                and r["config"]["size"]=="small"]
        if v:
            ax.scatter([style]*len(v),[benchmark(r,"numerical") for r in v],s=26,label=style)
    finish("20-numeric-embedding-ablation",y="Numerical extrapolation exact accuracy")
    for style in ("token","continuous","sign","normalized","hybrid"):
        errors=[r["abs_error"] for r in rows if r["model"]=="B" and r["size"]=="small" and r["seed"]==1741
                and r["numerics"]==style and r["split"]=="numerical" and not r["bool_query"]]
        if errors:
            thresholds=np.geomspace(.005,125,100)
            ax.plot(thresholds,[np.mean(np.asarray(errors)<=n) for n in thresholds],lw=1.2,label=style)
    ax.set_xscale("log")
    finish("20b-numeric-embedding-error","Absolute prediction error (log scale)","Share of numeric queries")
    diversity=root/"syntax_diversity_scores.csv"
    if diversity.is_file():
        with diversity.open() as stream:
            variants=list(csv.DictReader(stream))
        suites=("iid","structural","strict_novel","composition","depth","length")
        for i,name in enumerate(("template syntax","varied syntax")):
            fit=[r for r in variants if r["training_data"]==name]
            color=("#7a8495","#007c7a")[i]
            x=np.arange(len(suites))+.29*i
            values=np.array([[float(r[s]) for s in suites] for r in fit])
            ax.bar(x,values.mean(axis=0),width=.29,color=color,alpha=.78,label=name)
            for seed in values: ax.scatter(x,seed,s=15,color="#1a252a",zorder=3)
        ax.set_xticks(np.arange(len(suites))+.145,("IID","Structural","Strict novel","Composition","Depth","Length"))
        finish("21-training-syntax-diversity",y="Frozen exact accuracy")
    plt.close(f)
    annotated(root,runs)

def edit_figure(path,run):
    record=next(r for r in run["edits"] if r["edit_type"]=="locality" and "before_source" in r)
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained",sharey=True)
    colors=("#246870","#c24d58")
    values=record["target_before"]+record["target_after"]+record["prediction_before"]+record["prediction_after"]
    lower=min(0,min(values))
    upper=max(0,max(values))
    axes[0].set_ylim(lower-.04*(upper-lower),upper+.52*(upper-lower))
    for ax,key in zip(axes,("before","after")):
        x=np.arange(2)
        ax.bar(x-.17,record[f"target_{key}"],width=.34,color=colors[0],label="Exact interpreter")
        ax.bar(x+.17,record[f"prediction_{key}"],width=.34,color=colors[1],label="Frozen model")
        ax.set_xticks(x,["Depends on edit","Independent output"])
        ax.set_title(key.capitalize())
        ax.grid(axis="y",alpha=.23)
        ax.legend(frameon=False,fontsize=8,loc="upper right")
        ax.text(.02,.82,record[f"{key}_source"],ha="left",va="top",transform=ax.transAxes,
                fontfamily="monospace",fontsize=7.5,
                bbox=dict(facecolor="white",alpha=.85,linewidth=0))
    axes[0].set_ylabel("Program output")
    fig.suptitle(f"One frozen locality edit · {run['config']['id']}",fontsize=12)
    for ext in ("png","pdf"): fig.savefig(path/f"edit-before-and-after.{ext}",dpi=210)
    plt.close(fig)

def annotated(out,runs):
    path=out/"trace_examples"
    chosen=sorted([r for r in runs if r["config"]["trace_supervision"]],
                   key=lambda r:benchmark(r,"structural"),reverse=True)
    if not chosen: return
    run=chosen[0]
    edit_figure(path,run)
    label=run["config"]["id"]
    f0=path/f"{label}-composition.json"
    if not f0.is_file(): return
    items=read(f0)
    for status,item in items.items():
        program=item["program"]
        rows=item["trace"]
        f,axes=plt.subplots(2,1,figsize=(9,7),layout="constrained",
                         gridspec_kw={"height_ratios":[2,1]})
        ax,lower=axes
        xs=[r["step"] for r in rows]
        ax.plot(xs,[r["expected"] for r in rows],"-o",lw=1.1,ms=3,label="Interpreter value")
        ax.plot(xs,[r["predicted"] for r in rows],"-x",lw=1.1,color="#c84b52",label="Neural trace")
        ax.set(xlabel="Chronological event",ylabel="Value",title=f"Frozen {status} example · {label}")
        ax.legend(frameon=False,fontsize=8); ax.grid(alpha=.25)
        lower.axis("off")
        lower.text(.01,.98,program,va="top",ha="left",fontfamily="monospace",fontsize=8,wrap=True)
        for ext in ("png","pdf"): f.savefig(path/f"trace-{status}.{ext}",dpi=210)
        plt.close(f)
        if run["config"]["architecture"]=="flat": continue
        _,graph=compile_program(program)
        byid={r["node"]:r for r in rows}
        positions={}
        bins=defaultdict(list)
        for n,node in enumerate(graph.nodes):
            if n in byid: bins[node.depth].append(n)
        for depth,ids in bins.items():
            for j,n in enumerate(ids): positions[n]=(j-(len(ids)-1)/2,-depth)
        f,ax=plt.subplots(figsize=(max(8,2.2*max(map(len,bins.values()))),
                                      min(16,3+.85*len(bins))),layout="constrained")
        for n,(x,y) in positions.items():
            for child in graph.nodes[n].args:
                if child in positions:
                    ax.annotate("",xy=(x,y+.13),xytext=positions[child],
                                arrowprops=dict(arrowstyle="-",color="#929ca6",lw=.6))
        for n,(x,y) in positions.items():
            event=byid[n]
            ax.text(x,y,f"{event['operation']}\n{event['expected']:.2f} → {event['predicted']:.2f}",
                    ha="center",va="center",fontsize=6.5,
                    bbox=dict(boxstyle="round,pad=.26",facecolor="#d6efdc" if event["correct"] else "#f4c4c1",
                              edgecolor="#677682",linewidth=.35))
        ax.set(xlim=(-max(map(len,bins.values()))/2-1,max(map(len,bins.values()))/2+1),
               ylim=(-max(bins)-1,1),title=f"{status.capitalize()} trace graph. Oracle → neural")
        ax.axis("off")
        for ext in ("png","pdf"): f.savefig(path/f"expression-tree-{status}.{ext}",dpi=210)
        plt.close(f)
