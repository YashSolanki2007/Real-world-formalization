"""Summary of replayed interventions and observed local execution."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from .metrics import load,rows,ROOT
from .design import SEEDS

INK="#142b40"; GRAY="#486078"; GREEN="#087d72"; RED="#bc542d"; BLUE="#355db6"; LINE="#d7e0e9"
plt.rcParams.update({"font.size":11,"axes.labelcolor":GRAY,"axes.edgecolor":"none","text.color":INK,
                     "xtick.color":GRAY,"ytick.color":GRAY,"font.family":"DejaVu Sans",
                     "axes.spines.top":False,"axes.spines.right":False,"xtick.major.size":0,"ytick.major.size":0})

def learning():
    fig=plt.figure(figsize=(13,7.6),facecolor="white")
    fig.text(.055,.932,"V29    /    SELECTIVE TEACHING",color=GREEN,fontweight="bold",fontsize=11)
    fig.text(.055,.864,"Most teacher calls happened in the first ten episodes",fontsize=22,fontweight="bold")
    fig.text(.055,.81,"Qwen 0.5B selecting from six fitted laws, with Qwen3.8-27B available on rejection. Each run starts with an empty library.",color=GRAY)
    a=list(r for r in rows("choice-large-0.5B") if r["phase"]=="stream")
    x=np.arange(1,501)
    def samples(m,k):
        y=np.array([[r[k] for r in a if r["method"]==m and r["seed"]==s] for s in SEEDS])
        return y.astype(float)
    colors=[GREEN,BLUE,RED]
    for i,(title,key) in enumerate([("Task success","success"),("Teacher calls per episode","teacher"),("Library entries per run","library")]):
        ax=fig.add_axes([.057+.32*i,.415,.267,.29])
        ax.set_title(title,loc="left",fontsize=13,pad=12,fontweight="bold")
        ax.grid(axis="y",color=LINE); ax.set_axisbelow(True)
        for name,color in zip(["E","K","J"],[RED,BLUE,GREEN]):
            if key=="library" and name=="E" or key=="teacher" and name=="K": continue
            y=samples(name,key)
            if key=="library": yy=y.mean(axis=0)
            else: yy=np.cumsum(y.mean(axis=0))/x
            ax.plot(x,yy,lw=2.5,c=color)
        ax.set_xscale("log")
        ax.set_xlim(1,500); ax.set_xticks([1,5,20,100,500],labels=["1","5","20","100","500"])
        ax.set_xticks([],minor=True)
        ax.set_ylim((0,11) if key=="library" else (0,1.04))
        if key!="library": ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_xlabel("Episode  ·  log scale",labelpad=8)
    for loc,color,label in [(.059,GREEN,"Teacher + library"),(.354,BLUE,"Library without teacher"),(.66,RED,"Teacher without library")]:
        fig.text(loc,.277,"━",color=color,fontsize=20)
        fig.text(loc+.04,.28,label,fontsize=11,fontweight="bold")
    fig.add_artist(plt.Line2D([.055,.948],[.235,.235],transform=fig.transFigure,c=LINE))
    fig.text(.055,.17,"1,490 / 1,500 passed",fontsize=16,fontweight="bold",color=GREEN)
    fig.text(.375,.17,"24 routed teacher calls",fontsize=16,fontweight="bold",color=GREEN)
    fig.text(.69,.17,"216 / 360 new mixtures",fontsize=16,fontweight="bold",color=GREEN)
    fig.text(.055,.105,"Success and call rates are cumulative across three shuffled runs. Library size is the mean after each episode.",color=GRAY)
    fig.text(.055,.065,"Each scenario supplied 24 calibration probes. Teacher calls were replayed from matched batches. New mixtures were tested with the teacher disabled.",color=GRAY,fontsize=10)
    fig.savefig(ROOT/"learning.png",dpi=150)
    plt.close(fig)

def composition():
    fig=plt.figure(figsize=(12,6.2),facecolor="white")
    fig.text(.045,.915,"V29    /    UNSEEN COMBINATIONS",color=GREEN,fontweight="bold",fontsize=11)
    fig.text(.045,.829,"Which part of the system limits transfer?",fontsize=22,fontweight="bold")
    fig.text(.045,.77,"Same 360 mixtures, tested with different retrieval and search procedures. Each method has access to 24 probes.",color=GRAY)
    ax=fig.add_axes([.39,.225,.51,.49])
    def get(s): return load(s+"-3B-summary.json")["summary"]["J"]["offline"]["success"]
    y=[get("open"),get("large"),get("choice"),sum(r["success"] for r in load("subsets-choice.json")),
       sum(r["success"] for r in load("subsets-all.json"))]
    labels=["3B + 7B   /   write expressions","3B + 27B   /   write expressions","3B + 7B   /   select fitted laws","Same selected library   /   subset search","All 80 terms   /   subset search, no LM"]
    bars=ax.barh(np.arange(5),y,color=[RED,RED,BLUE,BLUE,GREEN],height=.62)
    ax.set_yticks(range(5),labels=labels); ax.tick_params(axis="y",pad=12)
    ax.set_xlim(0,365); ax.set_xticks([0,90,180,270,360]); ax.grid(axis="x",color=LINE); ax.set_axisbelow(True)
    ax.invert_yaxis()
    for bar,count in zip(bars,y):
        ax.text(count+5,bar.get_y()+bar.get_height()*.5,str(count),va="center",fontweight="bold",fontsize=12)
    fig.text(.045,.095,"The first three rows use greedy combination. The last two search up to three terms jointly. Neither search uses test outcomes.",color=GRAY,fontsize=10)
    fig.text(.045,.055,"The full dictionary contains the generating laws by construction. This is a control for a known family of equations.",color=GRAY,fontsize=10)
    fig.savefig(ROOT/"transfer.png",dpi=150);plt.close(fig)
if __name__=="__main__":
    learning();composition()
