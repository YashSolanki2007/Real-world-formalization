"""Two matched comparisons with distinct denominators."""
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from .diagnose import ROOT

def read(file):
    with (ROOT/file).open() as f:return list(csv.DictReader(f))

def main():
    teal="#00766c"; navy="#18384c"; gray="#475f73"; blue="#4261a0"; orange="#b34822"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":navy,
                      "axes.labelcolor":gray,"axes.edgecolor":"none","xtick.color":gray,"ytick.color":gray,
                      "xtick.major.size":0,"ytick.major.size":0})
    fig=plt.figure(figsize=(13.5,6.6),facecolor="white")
    fig.text(.055,.925,"V32    /    CART SIMULATION     •     FROZEN MOTOR",weight="bold",color=teal)
    fig.text(.055,.84,"Predicting the load helped when feedback arrived late",fontsize=22,weight="bold")
    fig.text(.055,.775,"Left, the same 168 cart trials at each delay. Right, an exploratory test on 180 new trials after the libraries were frozen.",color=gray)
    ax=fig.add_axes([.085,.258,.38,.39])
    ax.set_title("Extra delay in the force estimate",loc="left",pad=16,fontsize=14,weight="bold")
    ax.set_xlim(-5,195)
    ax.set_ylim(.15,1.07)
    ax.set_yticks([.25,.5,.75,1.])
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis="y",color="#d5dfe5")
    ax.set_axisbelow(True)
    ax.set_xticks([0,25,75,175])
    ax.set_xlabel("Delay in milliseconds",labelpad=9)
    for name,color,delta in (("model_mpc",teal,.017),("nominal_mpc",blue,-.012),("observer",orange,0.)):
        group=[r for r in read("latency.csv") if r["method"]==name and r["channel"]=="force"]
        y=[int(r["passed"])/168 for r in group]
        ax.plot([int(r["ms"]) for r in group],y,c=color,lw=2.6,marker="o",mec="white",ms=8)
        ax.text(179,y[-1]+delta,f"{y[-1]:.0%}",va="center",color=color,weight="bold")
    for x,label,col in [(.057,"Observer",orange),(.17,"Nominal MPC",blue),(.31,"Fitted physics + MPC",teal)]:
        fig.text(x,.122,"●  "+label,fontsize=10.5,color=col,weight="bold")
    a=fig.add_axes([.685,.258,.237,.39])
    a.set_title("Transfer with Qwen off",loc="left",pad=16,fontsize=14,weight="bold")
    vals=[sum(int(r["passed"]) for r in read("reuse.csv") if r["mode"]==m) for m in ("local","reuse","shared","generic")]
    bars=a.barh(range(4),vals,color=[gray,blue,teal,navy],height=.56)
    a.set_xlim(0,187)
    a.set_ylim(3.6,-.6)
    a.set_yticks(range(4),["Original search","Own discoveries","Shared discoveries","Expanded local search"])
    a.set_xticks([0,60,120,180])
    a.set_xlabel("Successful trials out of 180",labelpad=9)
    a.bar_label(bars,labels=[str(v) for v in vals],padding=4,weight="bold")
    fig.text(.56,.122,"All four methods used 2.4 seconds of calibration.",color=gray,fontsize=10.5)
    fig.text(.055,.045,"MPC evaluates six future ticks. The expanded search added common functions after inspecting the missed mechanisms. No physical robot was tested.",color=gray,fontsize=10)
    fig.savefig(ROOT/"v32.png",dpi=160)
if __name__=="__main__":main()
