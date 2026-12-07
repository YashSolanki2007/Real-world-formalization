"""Make the ten ablation plots and render verified rollout animations."""
import argparse
import gzip
import json
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image, ImageSequence

from .followup_report import EXPECTED, SPLITS, aggregate, episode_vector, intervals, load_results, selector, sweep_grid, write
from .visualize import gif, save_chart

PALETTE = {"U":"#986035","R":"#74708f","D":"#147463"}
TITLES = {"U":"Uniform", "R":"Random neural", "D":"Model D"}
SPLIT_LABELS = ("IID","Composition","Strategy edit")
HATCHES = ("", "///", "...")


def setup(axis, title, ylabel, xlabel=None):
    axis.set(title=title, ylabel=ylabel)
    if xlabel:
        axis.set_xlabel(xlabel)
    axis.spines[["right","top"]].set_visible(False)
    axis.grid(axis="y", alpha=.25)
    axis.set_axisbelow(True)


def plot(folder, runs):
    sweep = sweep_grid(runs)
    x = np.arange(len(EXPECTED))
    models = [k for k in ("U","R","D") if sweep[k,1]]
    fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    fig.suptitle("Guidance-strength sweep")
    for axis, split, title in zip(axes.flat, (*SPLITS,"iid"),
                                  ("IID success", "Compositional success", "Edited-task success", "IID constraint violations")):
        violation = "violations" in title
        metric = "hard_violation" if violation else "success"
        for k in models:
            rows = [aggregate(sweep[k,l],split) for l in EXPECTED]
            axis.plot(x, [100*r[metric] for r in rows], marker="o", ms=3, color=PALETTE[k], label=TITLES[k])
            if not violation:
                axis.fill_between(x,[100*r["success_ci_low"] for r in rows],
                                  [100*r["success_ci_high"] for r in rows], color=PALETTE[k], alpha=.10)
            if violation:
                axis.plot(x, [100*aggregate(sweep[k,l],"composition")[metric] for l in EXPECTED],
                          linestyle="--", color=PALETTE[k], alpha=.65)
        setup(axis,title,"Episodes (%)","Guidance coefficient λ")
        axis.set_xticks(x,[f"{l:g}" for l in EXPECTED])
        axis.set_ylim(-3,103)
    axes[0,0].legend(frameon=False)
    axes[1,1].text(.99,.94,"Dashed lines show composition",transform=axes[1,1].transAxes,
                   ha="right",va="top",fontsize=8)
    save_chart(fig,folder/"guidance_sweep.png")
    plt.close(fig)

    fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    fig.suptitle("Ablating the neural policy and symbolic scorer")
    axis = axes[0,0]
    labels = ("D only","Symbolic only","D + symbolic")
    conditions = [sweep["D",0],sweep["U",1],sweep["D",1]]
    for i,(split, name) in enumerate(zip(SPLITS,SPLIT_LABELS)):
        vals = [aggregate(rows,split)["success"] for rows in conditions]
        axis.bar(np.arange(3)+.23*(i-1), np.array(vals)*100, .21, label=name,
                 color=("#397ba7","#b65b34","#136f58")[i], hatch=HATCHES[i])
    axis.set_xticks(range(3),labels)
    setup(axis,"Neural, symbolic, and hybrid","Success (%)")
    axis.legend(frameon=False,fontsize=8)

    axis = axes[0,1]
    for kind in ("U","D"):
        levels = [selector(runs,kind,level,int(level != 0),"random" if kind=="U" and level==0 else "greedy")
                  for level in range(4)]
        for split,style in (("composition","-"),("edit","--")):
            axis.plot(range(4),[100*aggregate(rows,split)["success"] for rows in levels],
                      style, marker="o", color=PALETTE[kind], label=f"{TITLES[kind]} · {split}")
    axis.set_xticks(range(4),("None","Constraints","Progress","Full/BFS"))
    setup(axis,"Symbolic capability level","Success (%)")
    axis.legend(frameon=False,fontsize=8)

    axis = axes[1,0]
    for kind in ("D","R"):
        diff = [np.mean([episode_vector(r,"composition") for r in sweep[kind,l]],axis=0)
                - episode_vector(sweep["U",l][0],"composition") for l in EXPECTED]
        rows = np.array([intervals(v,"composition") for v in diff])*100
        axis.plot(x,rows[:,0],marker="o",ms=3,label=TITLES[kind],color=PALETTE[kind])
        axis.fill_between(x,rows[:,1],rows[:,2],color=PALETTE[kind],alpha=.14)
    axis.axhline(0,color="#222222",linewidth=.7)
    axis.set_xticks(x,[f"{l:g}" for l in EXPECTED])
    setup(axis,"Neural contribution on composition","Paired success difference (pp)","Guidance coefficient λ")
    axis.legend(frameon=False,fontsize=8)

    axis = axes[1,1]
    items = [sweep["U",1][0], *sweep["R",1], *sweep["D",1]]
    for i,r in enumerate(items):
        point, low, high = r["metrics"]["composition"]["success_ci"]
        axis.errorbar(i,100*point,yerr=[[100*(point-low)],[100*(high-point)]],fmt="o",capsize=3,
                      color=PALETTE[r["model"]])
    axis.set_xticks(range(len(items)),["Symbolic" if r["model"]=="U" else
                                    f"{r['model']} {r['seed']}" for r in items],rotation=15)
    setup(axis,"Per-seed compositional success at λ = 1","Success (%) with 95% episode CI")
    save_chart(fig,folder/"contribution_and_capability.png")
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    for axis, key, title in zip(axes, ("inference_us_per_action","action_entropy"),
                                ("Amortized latency and task success","Action entropy and task success")):
        for kind in models:
            rows = [r["metrics"]["composition"] for r in runs.values() if r["model"]==kind]
            axis.scatter([r[key] for r in rows],[100*r["success"] for r in rows],
                         color=PALETTE[kind], s=20, alpha=.66, label=TITLES[kind])
        setup(axis,title,"Compositional success (%)","μs per active decision" if key.startswith("inference") else "Nats")
        axis.legend(frameon=False,fontsize=8)
    save_chart(fig,folder/"latency_and_entropy.png")
    plt.close(fig)


def compact_gif(trace, path):
    source = BytesIO()
    source.name = path.name
    gif(trace,source)
    if source.tell() < 78*1024:
        write(path,source.getvalue())
        return
    source.seek(0)
    colors = ("#ffffff","#fafbfc","#3b4654","#fce5b1","#b9d8ec","#d8dce2",
              "#ca4f49","#40815f","#497bbd","#253344","#4c566a","#1c324b")
    rgb = [int(color[i:i+2],16) for color in colors for i in (1,3,5)]
    palette = Image.new("P",(1,1))
    palette.putpalette(rgb + [255]*(768-len(rgb)))
    with Image.open(source) as image:
        frames = [frame.convert("RGB").quantize(palette=palette,dither=Image.Dither.NONE)
                  for frame in ImageSequence.Iterator(image)]
    for limit in (48,32,24,16):
        selected = np.unique(np.linspace(0,len(frames)-1,min(limit,len(frames))).round().astype(int))
        images = [frames[i] for i in selected]
        encoded = BytesIO()
        images[0].save(encoded,format="GIF",save_all=True,append_images=images[1:],
                       duration=[200]*(len(images)-1)+[800],loop=0,optimize=True)
        if encoded.tell() < 78*1024:
            write(path,encoded.getvalue())
            return
    raise ValueError(f"Animated rollout exceeds the GPFS shard target for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    _, runs = load_results(folder)
    chart_paths = [folder / name for name in ("guidance_sweep.png","contribution_and_capability.png","latency_and_entropy.png")]
    try:
        for path in chart_paths:
            with Image.open(path) as image:
                image.verify()
    except OSError:
        plot(folder,runs)
    with gzip.open(folder/"representative_rollouts.json.gz","rt") as handle:
        records = json.load(handle)
    for trace in records:
        label = trace["type"]
        variant = "U" if label.startswith("symbolic") else "D"
        compact_gif({**trace,"variant":variant},folder/f"{label}.gif")


if __name__ == "__main__":
    main()
