"""Generate the V30 result charts from the scored replay and coefficient-shift experiment."""
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from .world import ROOT

ink="#162f43"; gray="#4D6375"; orange="#be4d26"; teal="#03796b"; blue="#355c9b"; grid="#d5e1e6"
plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","axes.edgecolor":"none",
    "text.color":ink,"axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray,
    "xtick.major.size":0,"ytick.major.size":0,"axes.titleweight":"bold"})

def table(name):
    with (ROOT/(name+".csv")).open() as f: return list(csv.DictReader(f))

def first():
    entries=[r for r in table("groups") if r["method"]=="K" and r["field"]=="block"]
    scores=[r for r in table("calibration") if r["method"]=="K"]
    fig=plt.figure(figsize=(13,6.35),facecolor="white")
    fig.text(.055,.922,"V30    /    FROZEN MOTOR     •     SIMULATED CART",color=teal,fontweight="bold")
    fig.text(.055,.838,"The stored equations helped until the coefficients changed",fontsize=21,fontweight="bold")
    fig.text(.055,.777,"The hybrid system could update its blueprint twice per episode. Each round provided 24 noisy calibration measurements.",color=gray)
    ax=fig.add_axes([.09,.252,.404,.404])
    ax.set_title("First try and recovery across six visits",loc="left",pad=16,fontsize=13)
    ax.axvspan(3.5,6.35,color="#fdf1e9")
    ax.axvline(3.5,color="#c5704b",ls="--",lw=1)
    ax.text(3.63,.105,"New coefficients",color=orange,fontsize=10)
    ax.set_axisbelow(True);ax.grid(axis="y",color=grid)
    for k,col,offs in (("final",teal,10),("first",orange,-17)):
        counts=[int(r[k]) for r in entries]
        ax.plot(range(1,7),np.array(counts)/36,"o-",c=col,lw=2.6,ms=7,markeredgecolor="white")
        for i,v in enumerate(counts):
            if k=="first" and v==int(entries[i]["final"]):continue
            ax.annotate(f"{v}",(i+1,v/36),xytext=(0,offs),textcoords="offset points",ha="center",color=col,fontweight="bold")
    ax.set_xlim(.7,6.35);ax.set_ylim(-.06,1.08);ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_xticks(range(1,7))
    ax.set_xlabel("Visit to each device  ·  36 trials per visit",labelpad=9)
    ax=fig.add_axes([.59,.252,.36,.404])
    ax.set_title("Fresh starts after the library was locked",loc="left",pad=16,fontsize=13)
    ax.grid(axis="y",color=grid);ax.set_axisbelow(True)
    ax.set_ylim(0,1.08);ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    labels=["Last setting","Original setting","New setting"]
    for n,color,offset in [(0,blue,-.17),(4,teal,.17)]:
        vals=[int(next(r["success"] for r in scores if r["phase"]==p and int(r["ticks"])==n))/288 for p in ("retained","old","drift")]
        bars=ax.bar(np.arange(3)+offset,vals,.3,color=color)
        ax.bar_label(bars,labels=[f"{v:.0%}" for v in vals],color=color,fontweight="bold",padding=3)
    ax.set_xticks(range(3),labels)
    ax.set_xlabel("288 tests per setting  ·  both LMs disabled",labelpad=9)
    for x,txt,c in [(.088,"First try",orange),(.23,"After up to two rounds",teal),(.587,"Frozen values",blue),(.762,"100 ms local refit",teal)]:
        fig.text(x,.122,"●  "+txt,color=c,fontweight="bold",fontsize=10.5)
    fig.text(.055,.044,"Left: markers show passes out of 36. Right: one scale is refitted from four transitions of the same trial. This uses physical feedback.",color=gray,fontsize=10)
    fig.savefig(ROOT/"adaptation.png",dpi=155);plt.close(fig)

def compare():
    selected={r["method"]:r for r in table("summary")}
    names=["Fixed basis + refitting","4B and 27B writing laws","Numerical search","Numerical search, then 27B","4B, search, then 27B"]
    fig=plt.figure(figsize=(11.8,5.6))
    fig.text(.05,.905,"V30    /    UNSEEN PAIRS",color=teal,fontweight="bold")
    fig.text(.05,.8,"What transferred with both language models off?",fontsize=21,fontweight="bold")
    fig.text(.05,.73,"Six unfamiliar device pairs, 144 fresh starts. The controller receives component labels and reuses previously fitted values.",color=gray,fontsize=10.5)
    ax=fig.add_axes([.32,.205,.57,.45])
    vals=[int(selected[k]["mixture"]) for k in "BFGJK"]
    bars=ax.barh(range(5),vals,color=[gray,blue,teal,teal,teal],height=.6)
    ax.set_ylim(-.5,4.5);ax.invert_yaxis();ax.set_xlim(0,144)
    ax.set_yticks(range(5),names);ax.tick_params(axis="y",pad=11)
    ax.set_xticks([0,36,72,108,144]);ax.grid(axis="x",color=grid);ax.set_axisbelow(True)
    ax.bar_label(bars,labels=[f"{v}/144" for v in vals],padding=6,fontweight="bold")
    fig.text(.05,.065,"The two best systems both missed 25 trials. Eighteen involved the squeeze-film damper paired with the spring with slack.",color=gray,fontsize=10)
    fig.savefig(ROOT/"transfer.png",dpi=155);plt.close(fig)
if __name__=="__main__":
    first(); compare()
