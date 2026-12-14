"""Paired outcome analysis for the V27 information and model-size comparisons."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v27.plant import FAMILIES
from v27.study import ALL, read, write

SIZES=("0.5B","1.5B","3B","7B")
METHOD={"A":"Raw + environment","B":"Symbolic equations","C":"Evaluated numbers","D":"Typed physical representation",
        "E":"Typed + pre/post physics","F":"Pre/post + discrepancy memory","G":"Deterministic inverse",
        "H":"Frozen nominal motor","I":"Pre/post without abstract context","J":"Pre/post with wrong physics",
        "K":"Raw + calculator products","L":"Pre/post with a missing relationship",
        "N":"Pre/post with a coefficient edit","Gm":"Deterministic inverse + memory"}


def avg(items,key):
    return mean(x[key] for x in items) if items else float("nan")


class Scores:
    def __init__(self,rows):
        self.groups=defaultdict(list)
        for row in rows:
            self.groups[row["model"],row["method"],row["system"]].append(row)

    def select(self,size,mode,family=None):
        return self.groups[size,mode,family] if family else [
            x for f in FAMILIES for x in self.groups[size,mode,f]]

    def normalized(self,size,mode,key,families=FAMILIES):
        return mean(avg(self.select(size,mode,f),key)/avg(self.select(size,"H",f),key) for f in families)

    def compare(self,left,right,key="first_error",repeats=2200):
        rng=np.random.default_rng(27091)
        estimates=[]
        for f in FAMILIES:
            source={r["id"]:r for r in self.select(*right,f)}
            pairs=sorted(self.select(*left,f),key=lambda r:r["id"])
            center=avg(self.select(left[0],"H",f),key)
            deltas=np.array([(x[key]-source[x["id"]][key])/center for x in pairs])
            blocks=np.array([deltas[[i for i,x in enumerate(pairs) if x["seed"]==s]] for s in (17,29,43)])
            observations=rng.integers(0,blocks.shape[1],size=(repeats,3,blocks.shape[1]))
            groups=rng.integers(0,3,size=(repeats,3,1))
            estimates.append(blocks[groups,observations].mean((1,2)))
        central=self.normalized(*left,key)-self.normalized(*right,key)
        lo,hi=np.quantile(np.mean(estimates,axis=0),(.025,.975))
        return [float(central),float(lo),float(hi)]


def gate(scores):
    if not scores.select("3B","E"):
        return None
    imp={}
    for family in FAMILIES:
        a=avg(scores.select("3B","A",family),"first_error")
        h=avg(scores.select("3B","H",family),"first_error")
        e=avg(scores.select("3B","E",family),"first_error")
        imp[family]={"vs_a":1-e/a,"vs_h":1-e/h}
    achieved=sum(value["vs_a"]>=.15 and value["vs_h"]>=.15 for value in imp.values())
    closed=1.-scores.normalized("3B","E","closed_error",tuple(f for f in FAMILIES if f!="impact"))
    valid=avg(scores.select("3B","E"),"valid")
    return dict(passed=achieved>=3 and imp["arm"]["vs_h"]>=.10 and closed>=.10 and valid>=.80,
                per_family=imp,success_families=achieved,closed_improvement=closed,validity=valid)


def followup_data(root,present):
    raw=[]
    aliases={"nominal":"H","raw_choice":"A","grounded_choice":"E"}
    models=[]
    for size in present:
        file=root/f"{size}-followup-scores.json"
        if file.exists():
            models.append(size)
            for row in read(file)["rows"]:
                raw.append(dict(row,method=aliases.get(row["method"],row["method"])))
    return Scores(raw),models


def numeric_copies(root,scores):
    f=root/"3B-first.json"
    post=root/"3B-post-requests.json"
    if not f.exists() or not post.exists():
        return None
    actual={x["id"]:x for x in scores.select("3B","G")}
    requests={item["key"]:json.loads(item["messages"][1]["content"]) for item in read(post)}
    rows=scores.select("3B","E")
    valid=[x for x in rows if x["changed"]]
    copies=[]
    for x in valid:
        key=x["id"]
        p=requests[key+"/E"]
        possible=[p["COMMANDED"]["local_objective"]["value"],p["EVALUATED_PHYSICS"]["predicted"]["value"],
                  p["POST_CORRECTION_EVALUATION"]["estimated_outcome"]]
        if min(abs(x["action"]-value) for value in possible)<.001 and abs(x["action"]-actual[key]["action"])>.1:
            copies.append(x)
    return valid,copies


def followup_fig(root,results,pilots):
    x=np.arange(len(pilots))
    f,ax=plt.subplots(figsize=(9.4,4.7))
    styles=(("A","Raw command selection","#9e664d"),("E","Grounded selection","#09827a"),
            ("wrong_choice","Wrong physics","#bd5d46"),("explicit_scalar","Explicit scalar command","#687fab"),
            ("math_choice","Deterministic selection","#263e39"),
            ("math_memory_choice","Deterministic with memory","#65407b"))
    for m,label,color in styles:
        ax.plot(x,[results.normalized(k,m,"first_error") for k in pilots],marker="o",label=label,
                color=color,ls="--" if m.startswith("math") else "-")
    ax.axhline(1.,color="#757575",ls=":",lw=1)
    ax.set(xticks=x,xticklabels=pilots,ylabel="First-step MAE ÷ frozen motor MAE",xlabel="Qwen2.5-Instruct size")
    ax.legend(ncol=2,fontsize=9)
    ax.grid(alpha=.18)
    f.tight_layout()
    f.savefig(root/"plots/command-interfaces.png",dpi=170)
    plt.close(f)


def fig(root,scores,present,go1):
    folder=root/"plots"
    folder.mkdir(exist_ok=True)
    x=np.arange(len(present))
    f,axes=plt.subplots(1,2,figsize=(11,4.7),sharex=True)
    for axis,key,title in zip(axes,("first_error","closed_error"),("First-step control","Short feedback rollout")):
        for method,col in (("A","#9e664d"),("C","#274859"),("D","#6476ad"),("E","#09827a"),("F","#6b358b"),("G","#343634")):
            axis.plot(x,[scores.normalized(s,method,key) for s in present],marker="o",label=method,
                      color=col,ls="--" if method=="G" else "-")
        axis.axhline(1.,color="#777777",lw=1,ls=":")
        axis.set(title=title,xticks=x,xticklabels=present,ylabel="MAE ÷ frozen motor MAE")
        axis.grid(alpha=.16)
    axes[1].legend(ncol=2)
    f.tight_layout()
    f.savefig(folder/"model-size.png",dpi=170)
    plt.close(f)
    if "3B" in present:
        f,axes=plt.subplots(1,2,figsize=(11,4.7))
        rows=np.arange(len(FAMILIES))
        for i,(m,label,color) in enumerate((("A","Raw","#9e664d"),("E","Grounded","#09827a"),("F","With memory","#6b358b"),
                                            ("G","Math inverse","#343634"))):
            ys=[avg(scores.select("3B",m,k),"first_error")/avg(scores.select("3B","H",k),"first_error") for k in FAMILIES]
            axes[0].bar(rows+(i-1.5)*.18,ys,.18,label=label,color=color)
        axes[0].axhline(1.,color="#777",lw=1,ls=":")
        axes[0].set(xticks=rows,xticklabels=FAMILIES,title="3B by physical system",ylabel="First-step normalized MAE")
        axes[0].legend()
        modes=("E","I","J","L","N","K")
        axes[1].bar(range(len(modes)),[scores.normalized("3B",m,"first_error") for m in modes],
                    color=["#09827a","#648ba0","#bd5d46","#a88a51","#687fab","#6c7182"])
        axes[1].axhline(1.,color="#777",lw=1,ls=":")
        axes[1].set(xticks=range(len(modes)),xticklabels=modes,title="Context and physics interventions",
                    ylabel="First-step normalized MAE")
        f.tight_layout()
        f.savefig(folder/"systems-and-edits.png",dpi=170)
        plt.close(f)
    if go1:
        methods=tuple(m for m in ("H","A","D","E","G","random") if any(x["method"]==m for x in go1["rows"]))
        f,axes=plt.subplots(1,2,figsize=(10,4))
        for index,m in enumerate(methods):
            pick=[x for x in go1["rows"] if x["method"]==m]
            axes[0].bar(index,1000*avg(pick,"clearance_deficit"),color="#09827a")
            axes[1].bar(index,sum(x["horizons"]["500"]["fall"] for x in pick),color="#bd5d46")
        for ax,key in zip(axes,("Mean toe deficit (mm)","Falls within 500 ms")):
            ax.set(xticks=range(len(methods)),xticklabels=methods,ylabel=key)
        f.tight_layout()
        f.savefig(folder/"go1-pilot.png",dpi=170)
        plt.close(f)


def report(root,only_gate=False):
    all_rows=[]
    present=[]
    for size in SIZES:
        source=root/f"{size}-scores.json"
        if source.exists():
            present.append(size)
            all_rows.extend(read(source)["rows"])
    if not present:
        raise ValueError("No complete V27 result set.")
    s=Scores(all_rows)
    verdict=gate(s)
    if verdict:
        write(root/"go1-gate.json",verdict)
    follow,pilots=followup_data(root,present)
    follow_verdict=gate(follow)
    if follow_verdict:
        write(root/"go1-choice-gate.json",follow_verdict)
    if only_gate:
        print(json.dumps({"scalar":verdict,"choice":follow_verdict},indent=2))
        return
    go_path=root/"go1-scores.json"
    go1=read(go_path) if go_path.exists() else None
    fig(root,s,present,go1)
    if pilots and all(follow.select(k,"math_choice") for k in pilots):
        followup_fig(root,follow,pilots)
    n=len(s.select(present[0],"E"))
    lines=["# V27 · Physics-grounded representations for frozen small language models","",
           f"The matched study used {n} held-out states, five physical systems and three scenario seed groups. "
           "Each model saw the same underlying observations. The motor for each system was trained once by "
           "supervised nominal imitation and then frozen. There was no policy optimization during evaluation. "
           "The report and raw files use one-step acceleration error for block, incline and spring, post-impact "
           "cart speed error for impact, and shoulder angular acceleration error for the articulated arm.","",
           "The comparison divides each method's MAE by the frozen motor MAE within each family, then averages "
           "families equally. Lower is better. The 200 ms experiment executes a frozen state-feedback motor "
           "with the selected first-tick command difference held as a bounded force or torque offset. Impact "
           "evaluates one collision event. The deterministic inverse recomputes its correction each tick.","",
           "## Model size and input representation","","| Method | "+" | ".join(present)+" |",
           "|---|"+"---:|"*len(present)]
    for method in ALL:
        lines.append(f"| {method} · {METHOD[method]} | "+" | ".join(
            f"{s.normalized(size,method,'first_error'):.3f}" for size in present)+" |")
    lines.extend(["","| Method | "+" | ".join(present)+" |","|---|"+"---:|"*len(present)])
    for method in ("A","C","D","E","F","G","H","Gm"):
        lines.append(f"| 200 ms error · {method} | "+" | ".join(
            f"{s.normalized(size,method,'closed_error'):.3f}" for size in present)+" |")
    if "7B" in present:
        lines.extend(["","## Matched model-size gaps","",
                      "The reported intervals resample paired scenarios and seed groups within each family. "
                      "A negative gap favors the smaller model's grounded input. The operational proximity "
                      "margin is 0.10 units on the normalized scale. This is a descriptive margin.","",
                      "| Comparison | Error gap | Paired 95% interval |","|---|---:|---:|"])
        for size in present[:-1]:
            for other in ("A","E"):
                center,lo,hi=s.compare((size,"E"),("7B",other))
                lines.append(f"| {size} grounded vs 7B {METHOD[other]} | {center:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    if "3B" in present:
        lines.extend(["","## Qwen 3B physical outcomes","",
                      "| System | Unit | H original | A raw | C evaluated | D typed | E pre/post | F memory | G math | G + memory |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for f in FAMILIES:
            unit={"arm":"rad/s²","impact":"m/s"}.get(f,"m/s²")
            lines.append(f"| {f} | {unit} | "+" | ".join(f"{avg(s.select('3B',m,f),'first_error'):.3f}"
                         for m in ("H","A","C","D","E","F","G","Gm"))+" |")
        lines.extend(["","Physical command changes establish behavioral sensitivity. In the table below each "
                      "comparison uses the same measured inputs and initial state. The wrong-physics edit "
                      "changes force signs or restitution inside the model. It never changes the simulated plant.","",
                      "| Intervention | Changed commands vs E | Normalized first-step MAE |",
                      "|---|---:|---:|"])
        e={r["id"]:r for r in s.select("3B","E")}
        for m in ("D","F","I","J","L","N"):
            rows=s.select("3B",m)
            changes=sum(abs(x["action"]-e[x["id"]]["action"])>.05 for x in rows)
            lines.append(f"| {METHOD[m]} | {changes}/{len(rows)} | {s.normalized('3B',m,'first_error'):.3f} |")
        lines.extend(["","A change is counted when it exceeds 0.05 in the physical command's own units. "
                      "A reported equation dependency is provenance for the executable computation. The "
                      "LLM's decision may use that evidence to a different degree. The motor applies valid "
                      "bounded corrections. Preservation, abstention and invalid responses retain or restore "
                      "the original command as documented in the raw records."])
        copies=numeric_copies(root,s)
        if copies is not None:
            edited,flagged=copies
            lines.extend(["",f"In {len(flagged)}/{len(edited)} changed 3B pre/post decisions, the command matched "
                          "a supplied target or predicted outcome number within 0.001 while differing from the "
                          "inverse command by more than 0.1 in actuator units. The count identifies numerical "
                          "matches consistent with mixing command and outcome quantities."])
    lines.extend(["","## Structured validity, action changes, and prediction","",
                  "| Model | E valid | E changed | First-step E world-model prediction MAE (normalized) |",
                  "|---|---:|---:|---:|"])
    for size in present:
        x=s.select(size,"E")
        value=mean(avg(s.select(size,"E",f),"estimate_error")/avg(s.select(size,"H",f),"first_error") for f in FAMILIES)
        lines.append(f"| {size} | {sum(y['valid'] for y in x)}/{len(x)} | {sum(y['changed'] for y in x)}/{len(x)} | {value:.3f} |")
    lines.extend(["","## Computation","","| Size | Parameters | Batch decode p50 (s) | Peak allocated (GiB) |",
                  "|---|---:|---:|---:|"])
    for size in present:
        trace=[read(root/f"{size}-{phase}.json") for phase in ("first","post") if (root/f"{size}-{phase}.json").exists()]
        if trace:
            duration=[r["latency_s"] for run in trace for r in run["answers"].values()]
            peak=max(t["peak_gpu_bytes"] for t in trace)/1024**3
            lines.append(f"| {size} | {trace[0]['config']['parameters']:,} | {median(duration):.2f} | {peak:.2f} |")
    if verdict:
        lines.extend(["","## Go1 escalation","",
                      f"The predefined simpler-system gate {'passed' if verdict['passed'] else 'fell short'}. "
                      f"{verdict['success_families']}/5 families cleared both first-step improvement thresholds. "
                      f"The arm improved {verdict['per_family']['arm']['vs_h']:+.1%} versus the nominal motor. "
                      f"The four continuous systems improved {verdict['closed_improvement']:+.1%} jointly over short "
                      f"feedback rollouts. The 3B matched structured validity was {verdict['validity']:.1%}."])
    if pilots:
        lines.extend(["","## Fresh command-interface follow-up","",
                      "These 60 new scenarios use the same frozen motors. Raw and grounded selectors receive "
                      "identical commands with randomized labels. The grounded selector also sees evaluated "
                      "outcomes and goal errors. The wrong-physics selector receives the same commands and "
                      "different predicted outcomes. The outcome-aware oracle selects only from the shared "
                      "candidate set and uses post-execution ground truth offline.","",
                      "| Interface | "+" | ".join(pilots)+" |",
                      "|---|"+"---:|"*len(pilots)])
        for label,m in (("Raw command selection","A"),("Grounded command selection","E"),
                        ("Wrong-physics command selection","wrong_choice"),
                        ("Grounded with observable discrepancy","grounded_memory_choice"),
                        ("Free scalar with explicit unit and command key","explicit_scalar"),
                        ("Deterministic minimum predicted goal error","math_choice"),
                        ("Deterministic selection with observed discrepancy","math_memory_choice"),
                        ("Offline oracle within candidates","choice_oracle"),("Original motor","H")):
            cells=[f"{follow.normalized(size,m,'first_error'):.3f}" if follow.select(size,m) else "—" for size in pilots]
            lines.append(f"| {label} | "+" | ".join(cells)+" |")
        lines.extend(["","| Input | Wrong physics changed choices | Grounding changed choices vs raw |",
                      "|---|---:|---:|"])
        for size in pilots:
            base={x["id"]:x["action"] for x in follow.select(size,"E")}
            lab={"wrong":follow.select(size,"wrong_choice"),"raw":follow.select(size,"A")}
            cells=[f"{sum(abs(x['action']-base[x['id']])>.05 for x in lab[tag])}/{len(base)}" for tag in ("wrong","raw")]
            lines.append(f"| {size} | "+" | ".join(cells)+" |")
        if "7B" in pilots:
            lines.extend(["","| Grounded choice compared with 7B grounded choice | Gap | Paired 95% interval |",
                          "|---|---:|---:|"])
            for size in [k for k in pilots if k!="7B"]:
                center,lo,hi=follow.compare((size,"E"),("7B","E"))
                lines.append(f"| {size} | {center:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        if follow_verdict:
            lines.append(f"\nThe secondary choice interface {'cleared' if follow_verdict['passed'] else 'fell short of'} "
                         f"the same control gate on fresh states. It achieved {follow_verdict['success_families']}/5 "
                         f"threshold wins, {follow_verdict['per_family']['arm']['vs_h']:+.1%} arm improvement, "
                         f"and {follow_verdict['closed_improvement']:+.1%} short feedback-rollout improvement.")
    if go1:
        lines.extend(["","The saved-state pilot uses a damped one-leg inverse Jacobian to translate a commanded "
                      "vertical toe displacement into bounded edits of three joint targets. The other legs "
                      "retain their original commands. Each simulator branch restores the identical initial pose "
                      "and velocity and applies a single corrected tick. The original V24 policy controls the "
                      "remaining 500 ms horizon.","",
                      "| Go1 variant | Modified | Mean toe deficit (mm) | Falls at 500 ms |",
                      "|---|---:|---:|---:|"])
        for m in ("H","A","D","E","G","random"):
            rows=[x for x in go1["rows"] if x["method"]==m]
            if rows:
                lines.append(f"| {m} | {sum(x['changed'] for x in rows)}/{len(rows)} | "
                             f"{1000*avg(rows,'clearance_deficit'):.2f} | {sum(x['horizons']['500']['fall'] for x in rows)} |")
        fmt_path=root/"go1-response-format.json"
        if fmt_path.exists():
            formats=read(fmt_path)
            lines.append(f"\nQwen returned a single exact option letter in {sum(v['literal_enum'] for v in formats.values())} "
                         "responses. The JSON-only score preserved all commands. The main Go1 table accepts "
                         "an exact bare enum letter and retains the original model text and strict score.")
        base=[x for x in go1["rows"] if x["method"]=="H"]
        evaluated=[x for x in go1["rows"] if x["method"]=="E"]
        control=[x for x in go1["rows"] if x["method"]=="A"]
        baseline_error=avg(base,"clearance_deficit")
        achieved=avg(evaluated,"clearance_deficit")
        mm=1000*(baseline_error-achieved)
        fraction=1.-achieved/baseline_error if baseline_error else 0.
        falls=lambda xs:sum(x["horizons"]["500"]["fall"] for x in xs)
        passed=mm>=1 and fraction>=.05 and falls(evaluated)<=falls(base)
        write(root/"go1-course-gate.json",{"passed":passed,"toe_deficit_improvement_mm":mm,
                                         "toe_deficit_improvement_fraction":fraction,
                                         "falls_baseline":falls(base),"falls_edited":falls(evaluated)})
        lines.append(f"\nGrounding improved the observed deficit by {mm:.2f} mm ({fraction:.1%}) versus V24 "
                     f"and by {1000*(avg(control,'clearance_deficit')-achieved):.2f} mm versus raw option "
                     f"selection. The result {'cleared' if passed else 'fell short of'} the 1 mm and 5% full-course gate.")
    if (root/"go1-escalation.md").exists():
        lines.extend(["",(root/"go1-escalation.md").read_text().strip()])
    links={"Reproduction":"../../v27/README.md","Model-size comparison":"plots/model-size.png",
           "Command-interface follow-up":"plots/command-interfaces.png","Verified model versions":"verified-models.json",
           "Per-system and physics-edit plots":"plots/systems-and-edits.png","Go1 pilot plot":"plots/go1-pilot.png",
           "Go1 pilot records":"go1-scores.json","Preregistered gate":"protocol.json",
           "Example executable blueprint":"blueprints/block-base.phys","Slurm receipt":"slurm.tsv",
           "Nominal policy gates":"nominal-fit.json"}
    lines.extend(["","## Artifacts","",*(f"- [{name}]({path})" for name,path in links.items() if (root/path).exists())])
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gate-only",action="store_true")
    args=p.parse_args()
    report(args.root,args.gate_only)
