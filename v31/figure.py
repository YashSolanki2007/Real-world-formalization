"""Compact chart of the matched retention and feedback follow-ups."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from .world import ROOT

def read(name):
    with (ROOT/f"{name}.csv").open() as f:return list(csv.DictReader(f))
def main():
    teal="#007b72";ink="#193446";gray="#496478";gold="#b44f25";blue="#395ca4"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
         "axes.edgecolor":"none","axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray,
         "xtick.major.size":0,"ytick.major.size":0})
    fig=plt.figure(figsize=(13.1,6.4))
    fig.text(.06,.91,"V31    /    SIMULATED CART     •     NO DEVICE LABELS",color=teal,weight="bold")
    fig.text(.06,.825,"Memory helped on revisits. Fast feedback handled new pairs.",weight="bold",fontsize=20)
    fig.text(.06,.762,"Both follow-ups used frozen model weights. No language model ran during the tests shown below.",color=gray)
    ax=fig.add_axes([.09,.25,.38,.38])
    ax2=fig.add_axes([.585,.25,.365,.38])
    for a in (ax,ax2):
        a.set_ylim(-.05,1.08)
        a.yaxis.set_major_formatter(PercentFormatter(1,0))
        a.set_yticks([0,.25,.5,.75,1])
        a.grid(axis="y",color="#d2dfe3")
        a.set_axisbelow(True)
    ax.set_title("Same 30 revisits and 30 unseen pairs",pad=14,loc="left",fontsize=13,weight="bold")
    for name,color,metric in (("singles",teal,"refit"),("pairs",blue,"refit"),("pairs",gold,"blind")):
        data=[r for r in read("retention") if r["group"]==name]
        x=[int(r["after"]) for r in data]
        y=[int(r[metric])/30 for r in data]
        ax.plot(x,y,"o-",c=color,lw=2.5)
        ax.text(83,y[-1],f"{y[-1]:.0%}",color=color,weight="bold",va="center")
    ax.set_xlim(-3,95);ax.set_xticks(x)
    ax.set_xlabel("Deployments accumulated in the archive",labelpad=10)
    ax2.set_title("Local observer on 168 fresh trials",loc="left",fontsize=13,weight="bold",pad=14)
    vals=[int(r["passed"])/168 for r in read("sensitivity") if r["accel_sigma"]=="0.025"]
    bars=ax2.bar(["0","25","75","175"],vals,color=[teal,teal,blue,gold],width=.63)
    ax2.bar_label(bars,labels=[f"{v:.1%}" for v in vals],padding=4,weight="bold")
    ax2.set_xlabel("Additional observation delay (ms)",labelpad=10)
    for x,label,col in [(.061,"Revisits, refit",teal),(.208,"Pairs, refit",blue),(.333,"Pairs, no refit or selection",gold)]:
        fig.text(x,.117,"●  "+label,color=col,fontsize=10,weight="bold")
    fig.text(.585,.117,"The observer estimates the load after every tick.",color=gray,fontsize=10)
    fig.text(.06,.045,"Refitting uses 2.4 seconds of motion. The no-selection policy averages stored programs. Each point or bar uses the same cases as its neighbors.",fontsize=10,color=gray)
    fig.savefig(ROOT/"v31.png",dpi=150)
if __name__=="__main__":main()
