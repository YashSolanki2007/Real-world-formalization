"""Paired inference and deployment evaluation for V28."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
from statistics import mean,median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v28.plant import FAMILIES,SEEDS
from v28.study import GRAMMAR,read,write

LABELS={"A":"Original frozen motor","B":"Raw abstract description","C":"Symbolic equations",
        "D":"Evaluated physics with numeric output","R":"Raw with typed grammar","E":"Updated executable program",
        "F":"Updated program + verification","G":"Incomplete physics + observed feedback",
        "H":"Deterministic inverse","I":"Physics choice, V27 style","J":"Wrong equation structure",
        "K":"Stale nominal physics","L":"No nominal description","P":"One missing effect","Q":"Multiple missing effects",
        "W":"Wrong coefficients","Hm":"Deterministic incomplete inverse + feedback"}
SIZES=("0.5B","1.5B","3B","7B")


def avg(rows,fn):
    return mean(fn(r) for r in rows) if rows else float("nan")


def pick(rows,method=None,system=None):
    return [r for r in rows if (method is None or r["method"]==method) and
            (system is None or r["system"]==system)]


def paired(left,right,key="tracking_mae",repeats=2500,return_samples=False):
    r={x["id"]:x for x in right}
    pairs=[x for x in left if x["id"] in r]
    if not pairs:
        return (float("nan"),)*3
    groups={seed:[row[key]-r[row["id"]][key] for row in pairs if row["seed"]==seed] for seed in SEEDS}
    groups=[np.array(x) for x in groups.values() if x]
    rng=np.random.default_rng(28157)
    samples=np.zeros(repeats)
    schedule=rng.integers(0,len(groups),(repeats,len(groups)))
    alternatives=np.stack([rng.choice(group,(repeats,len(group)),replace=True).mean(1) for group in groups],axis=1)
    for i in range(len(groups)):
        samples+=np.take_along_axis(alternatives,schedule[:,i:i+1],axis=1)[:,0]/len(groups)
    center=float(mean(x[key]-r[x["id"]][key] for x in pairs))
    if return_samples:
        return center,samples
    lo,hi=np.quantile(samples,(.025,.975))
    return center,float(lo),float(hi)


def normalized(data,method,systems,key="tracking_mae"):
    return float(mean(avg(pick(data,method,s),lambda r:r[key])/avg(pick(data,"A",s),lambda r:r[key])
                      for s in systems if pick(data,method,s)))


def collect(root):
    rows=[v for f in sorted(root.glob("core-score-*.json")) for v in read(f)["rows"]]
    nom=read(root/"core-nominal.json")["rows"] if (root/"core-nominal.json").exists() else []
    update=root/"core-arm-nominal-refined.json"
    if update.exists():
        nom=[r for r in nom if r["system"]!="arm"]+read(update)["rows"]
    ids={r["id"] for r in read(root/"size-cases.json")} if (root/"size-cases.json").exists() else set()
    models={k:(read(root/f"size-score-{k}.json")["rows"] if (root/f"size-score-{k}.json").exists() else [])
            for k in SIZES}
    models["3B"]=[r for r in rows if r["id"] in ids]
    return rows,nom,{k:v for k,v in models.items() if v}


def gate(root,rows,oracle,systems):
    if set(systems)!=set(FAMILIES):
        return None
    result={}
    for system in ("arm","coupled"):
        x={k:pick(rows,k,system) for k in ("A","F","K")}
        summary={k:avg(z,lambda r:r["tracking_mae"]) for k,z in x.items()}
        result[system]={"vs_original":1-summary["F"]/summary["A"],"vs_stale":1-summary["F"]/summary["K"],
                        "grammar_valid":avg(x["F"],lambda r:r["generation_syntax"])}
    saved=avg(oracle,lambda r:int(r["original"]["state"]["fall"])-int(r["oracle"]["state"]["fall"])) if oracle else 0.
    result["oracle_fall_reduction"]=saved
    result["passed"]=all(q["vs_original"]>=.20 and q["vs_stale"]>=.20 and q["grammar_valid"]>=.95
                         for q in (result["arm"],result["coupled"])) and saved>=.15
    write(root/"go1-gate.json",result)
    return result


def figures(root,rows,nom,models,live,systems):
    dst=root/"plots"
    dst.mkdir(exist_ok=True)
    selected=("A","R","E","F","K","H")
    f,axes=plt.subplots(1,2,figsize=(11,4.3))
    xs=np.arange(len(systems))
    for i,m in enumerate(selected):
        values=[normalized(rows,m,[s]) if pick(rows,m,s) else float("nan") for s in systems]
        axes[0].bar(xs+(i-2.5)*.13,values,.13,label=m)
    axes[0].axhline(1.,ls=":",color="#777777")
    axes[0].set(xticks=xs,xticklabels=systems,ylabel="Tracking MAE ÷ original shifted MAE",title="Adaptation by physical system")
    axes[0].legend(ncol=3)
    if models:
        x=np.arange(len(models))
        for m in ("B","D","R","F","K","H"):
            ys=[normalized(model,m,systems) for model in models.values()]
            axes[1].plot(x,ys,marker="o",label=m)
        axes[1].set(xticks=x,xticklabels=list(models),ylabel="Mean normalized tracking MAE",title="Matched cases by Qwen size")
        axes[1].legend(ncol=3)
    f.tight_layout()
    f.savefig(dst/"systems-and-scale.png",dpi=170)
    plt.close(f)
    f,axis=plt.subplots(figsize=(9.2,4.3))
    keys=sorted({r["shift"] for r in pick(rows,"A","block")})
    ps=np.arange(len(keys))
    for i,m in enumerate(("A","F","K","H")):
        vs=[avg([r for r in pick(rows,m,"block") if r["shift"]==k],lambda r:r["tracking_mae"]) for k in keys]
        axis.bar(ps+(i-1.5)*.2,vs,.2,label=m)
    axis.set(xticks=ps,xticklabels=keys,title="Sliding block, unseen single and composed changes",ylabel="Velocity tracking MAE (m/s)")
    axis.tick_params(axis="x",labelrotation=25)
    axis.legend()
    f.tight_layout()
    f.savefig(dst/"block-composition.png",dpi=170)
    plt.close(f)
    f,axes=plt.subplots(1,2,figsize=(10,4))
    methods=[m for m in ("B","C","D","R","E","F","G","J","K","P","Q") if pick(rows,m)]
    axis=axes[0]
    ps=np.arange(len(methods))
    axis.bar(ps-.16,[avg(pick(rows,m),lambda r:r["generation_syntax"]) for m in methods],.32,label="Initial parse and type check")
    axis.bar(ps+.16,[avg(pick(rows,m),lambda r:r["executed"]) for m in methods],.32,label="Deployed")
    axis.set(xticks=ps,xticklabels=methods,ylim=(0,1.04),ylabel="Fraction of contexts",title="Validity and verifier fallback")
    axis.legend(fontsize=8)
    axis=axes[1]
    for i,m in enumerate(methods):
        vals=[r["runtime_s"]/max(1,r["ticks"])*1e6 for r in pick(rows,m)]
        if vals: axis.scatter(i,median(vals),color="#166a83")
    axis.set(xticks=ps,xticklabels=methods,title="Local actuator computation",ylabel="Median µs per tick")
    f.tight_layout()
    f.savefig(dst/"validity-and-overhead.png",dpi=170)
    plt.close(f)
    ready=[]
    generation=[]
    for size in SIZES:
        stem="core" if size=="3B" else "size"
        paths=[root/f"{stem}-{size}-{phase}.json" for phase in ("first","post")]
        batches=[a["latency_s"] for p in paths if p.exists() for a in read(p)["answers"].values()]
        if batches:
            ready.append(size)
            generation.append(batches)
    if generation:
        f,ax=plt.subplots(figsize=(7.8,4.1))
        ax.boxplot(generation,tick_labels=ready,showfliers=False)
        ax.set(ylabel="H200 batch inference time (s)",xlabel="Frozen Qwen checkpoint",
               title="Program generation and verification revisions")
        ax.grid(axis="y",alpha=.18)
        f.tight_layout()
        f.savefig(dst/"inference-latency.png",dpi=170)
        plt.close(f)
    if live:
        f,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,k in zip(axes,("first","second")):
            modes=[m for m in ("A","K","F","G","G_previous","G_related","H") if any(m in row[k] for row in live)]
            for j,m in enumerate(modes):
                out=[x[k][m] for x in live if m in x[k]]
                ax.bar(j,avg(out,lambda q:q["tracking_mae"]))
            ax.set(xticks=range(len(modes)),xticklabels=modes,ylabel="Tracking MAE (m/s)",
                   title="First live slope change" if k=="first" else "Second live change and feedback")
            ax.tick_params(axis="x",labelrotation=28)
        f.tight_layout()
        f.savefig(dst/"live-transitions.png",dpi=170)
        plt.close(f)


def report(root):
    data,nom,models=collect(root)
    if not data:
        raise ValueError("Primary scoring artifacts have not arrived.")
    oracle=read(root/"go1-oracle.json")["rows"] if (root/"go1-oracle.json").exists() else []
    live=read(root/"live-scores.json")["rows"] if (root/"live-scores.json").exists() else []
    strong=[row for f in sorted(root.glob("stable-score-*.json")) for row in read(f)["rows"]]
    strong_nominal=read(root/"stable-cohort-nominal.json")["rows"] if (root/"stable-cohort-nominal.json").exists() else []
    if (root/"stable-arm-nominal-refined.json").exists():
        strong_nominal=[r for r in strong_nominal if r["system"]!="arm"]+read(root/"stable-arm-nominal-refined.json")["rows"]
    systems=[s for s in FAMILIES if pick(data,"A",s)]
    gates=gate(root,strong if len(strong)>=3240 else data,oracle,systems)
    figures(root,data,nom,models,live,systems)
    n=len(pick(data,"A"))
    lines=["# V28 · Zero-shot physical adaptation through executable blueprints","",
           f"The broad matched evaluation covers {n} held-out physical contexts in {len(systems)} systems. "
           "Three independently fitted nominal motor banks stay frozen. The task target, physical initial "
           "state, and actual simulator are held fixed within each paired stale-versus-updated comparison. "
           "The H200 runs frozen Qwen. Numerical control executes compiled programs each 25 ms tick in simulation.","",
           "The nominal motor receives ordinary state and target velocity. Its training uses one physical "
           "configuration per system. Unfamiliar dynamics are reserved for test. All control errors refer to "
           "observed velocities. The first tick uses acceleration error for continuous systems and post-contact "
           "velocity error for impact. The cart collision is a discrete event. The cubic spring uses a "
           "common one-second horizon, which keeps the ideal reference inside the shared actuator limits. "
           "Other continuous reset trials use two seconds. The arm uses internal RK4 integration at shorter "
           "physical substeps while the actuator still updates every 25 ms. All arm conditions, including the "
           "nominal baselines, were scored with that integrator after the first scoring pass exposed numerical "
           "instability under high torque. The earlier feedback snapshot uses a single coarse tick.","",
           "## Updated versus stale blueprint, original motor bank","",
           "| System | Nominal MAE | Changed plant, original A | Stale K | Updated F | Deterministic H | Recovered fraction | F − K, paired 95% interval |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in systems:
        key="tracking_mae"
        nominal=avg(pick(nom,"A",s),lambda x:x[key])
        a,k,f,h=[avg(pick(data,m,s),lambda x:x[key]) for m in ("A","K","F","H")]
        gain=(a-f)/(a-nominal) if math.isfinite(nominal) and a-nominal>max(.05,.15*nominal) else None
        recovered=f"{gain:.1%}" if gain is not None else "—"
        est,lo,hi=paired(pick(data,"F",s),pick(data,"K",s))
        lines.append(f"| {s} | {nominal:.3f} | {a:.3f} | {k:.3f} | {f:.3f} | {h:.3f} | {recovered} | {est:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    if strong:
        lines.extend(["","## Confirmation with nominally competent motors","",
                      "The initial supervised motor bank tracked poorly on the nominal arm, and its nominal "
                      "block and coupled-cart success rates were uneven. A separately trained frozen bank "
                      "uses periodic joint coordinates and generic observation features. It was verified on "
                      "nominal rollouts before correction inference. This confirmation uses fresh held-out "
                      "states. Neural weights are fixed across all rows within each comparison.","",
                      "| System | Nominal success | Nominal MAE | Shifted A | Stale K | Updated F | Math H | Recovered | F − K, paired 95% interval |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for s in systems:
            keys=[pick(strong,m,s) for m in ("A","K","F","H")]
            if not all(keys):
                continue
            base=pick(strong_nominal,"A",s)
            nominal=avg(base,lambda x:x["tracking_mae"])
            a,k,f,h=[avg(x,lambda z:z["tracking_mae"]) for x in keys]
            recovered=f"{(a-f)/(a-nominal):.1%}" if a-nominal>max(.05,.15*nominal) else "—"
            diff,lo,hi=paired(keys[2],keys[1])
            lines.append(f"| {s} | {sum(x['success'] for x in base)}/{len(base)} | {nominal:.3f} | {a:.3f} | "
                         f"{k:.3f} | {f:.3f} | {h:.3f} | {recovered} | {diff:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        largest=max(r["parameter_count"] for r in read(root/"stable-nominal-fit.json"))
        lines.append(f"\nThe largest motor in this separately fitted bank has {largest:,} parameters. It was "
                     "evaluated with the same frozen 3B language checkpoint.")
        lines.append("")
    lines.extend(["","Negative paired differences favor the updated blueprint. Intervals resample paired "
                  "scenes and the three independent seed groups. A recovered fraction describes only tasks "
                  "with observed degradation exceeding both 0.05 and 15% of nominal MAE. The arm error is in rad/s. "
                  "Other units are m/s.","",
                  "## Controls, validity, and runtime","",
                  "| Mechanism | Mean normalized MAE | Successes | Initial valid | Executed | Fallback | Mean modified ticks | Median numerical µs/tick |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for m in LABELS:
        x=pick(data,m)
        if not x:
            continue
        total=len(x)
        a=median([1e6*v["runtime_s"]/max(1,v["ticks"]) for v in x])
        lines.append(f"| {m} · {LABELS[m]} | {normalized(data,m,systems):.3f} | {sum(v['success'] for v in x)}/{total} | "
                     f"{sum(v['generation_syntax'] for v in x)}/{total} | {sum(v['executed'] for v in x)}/{total} | "
                     f"{sum(v['fallback'] is not None for v in x)} | {avg(x,lambda r:r['modified']/r['ticks']):.1%} | {a:.1f} |")
    lines.extend(["","A verifier scores the predicted result of the generated correction before deployment. "
                  "It can request one revision. Clear modeled regressions may preserve the original motor. "
                  "The deterministic inverse is a separate control. Relative to the original motor, the "
                  "normalized metric weights each physical family equally.","",
                  "| Generated program | Mean change magnitude | Mean program characters | Revision requests | Clipped ticks | Invalid runtime ticks |",
                  "|---|---:|---:|---:|---:|---:|"])
    for method in ("R","E","F","G","J","K","L","P","Q","W"):
        xs=pick(data,method)
        if not xs:
            continue
        lines.append(f"| {method} | {avg(xs,lambda r:r['correction']):.3f} | "
                     f"{avg(xs,lambda r:len(r['generated_program'] or '')):.1f} | "
                     f"{sum(x['revised'] for x in xs)}/{len(xs)} | "
                     f"{sum(x['bounds'] for x in xs)} | {sum(x['runtime_invalid'] for x in xs)} |")
    source=root/"core-first-requests.json"
    result=root/"core-3B-first.json"
    if source.exists() and result.exists():
        answers=read(result)["answers"]
        check=[(q,answers[q["key"]]) for q in read(source) if q["key"].split("/")[-1] in GRAMMAR
               and q["key"] in answers]
        failed=[(q,a) for q,a in check if re.fullmatch(q["grammar"],a["raw"].strip()) is None]
        cutoff=sum(a["output_tokens"]>=80 for q,a in failed)
        lines.extend(["",f"The token grammar completed {len(check)-len(failed)}/{len(check)} initial typed "
                      f"programs. {cutoff}/{len(failed)} incomplete outputs reached the decoding token cap. "
                      "The dimensional compiler also validates the emitted program before execution."])
    lines.extend(["","Magnitude is the Euclidean norm in the system's own actuator units. It is logged per "
                  "system in the raw output; pooled values describe actuator changes and are not physical "
                  "comparisons between force and torque.","",
                  "## Composition and correction outcomes","",
                  "| System | Composed contexts | Original MAE | Stale MAE | Updated MAE | F helps / harms vs A | New physics dependencies |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for s in systems:
        select=lambda m:[r for r in pick(data,m,s) if "composition" in r["shift"]]
        a,f,k=select("A"),select("F"),select("K")
        ref={r["id"]:r for r in a}
        comparisons=[r["tracking_mae"]-ref[r["id"]]["tracking_mae"] for r in f]
        dynamic={"grade_force","drag_force","modeled_load0","modeled_load1","spring_force","disturbance_force",
                 "transfer_impulse","predicted0","predicted1","coupling_force","m00","m01","m11","gravity0"}
        lines.append(f"| {s} | {len(a)} | {avg(a,lambda r:r['tracking_mae']):.3f} | {avg(k,lambda r:r['tracking_mae']):.3f} | "
                     f"{avg(f,lambda r:r['tracking_mae']):.3f} | {sum(y<-.03 for y in comparisons)} / {sum(y>.03 for y in comparisons)} | "
                     f"{sum(bool(dynamic & set(r['dependencies'])) for r in f)}/{len(f)} |")
    lines.extend(["","The last column counts compiled references to evaluated dynamics, including predicted "
                  "motion. Independent stale, inaccurate, and omitted-relationship interventions establish "
                  "whether changing those computations changes actual behavior.","",
                  "## First-action prediction and nominal competence","",
                  "| System | Nominal success | Original first error | Updated first error | Updated prediction error |",
                  "|---|---:|---:|---:|---:|"])
    for s in systems:
        a,f=pick(data,"A",s),pick(data,"F",s)
        b=pick(nom,"A",s)
        lines.append(f"| {s} | {sum(x['success'] for x in b)}/{len(b)} | {avg(a,lambda x:x['first']['actual']):.3f} | "
                     f"{avg(f,lambda x:x['first']['actual']):.3f} | {avg(f,lambda x:x['first']['model']):.3f} |")
    if models:
        lines.extend(["","## Matched model-size comparison","","| Qwen checkpoint | Shared episodes | Raw B | Raw grammar R | Evaluated numeric D | Updated F | Stale K |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for key,rs in models.items():
            values=[normalized(rs,m,systems) for m in ("B","R","D","F","K")]
            lines.append(f"| {key} | {len(pick(rs,'A'))} | "+" | ".join(f"{n:.3f}" for n in values)+" |")
        if "7B" in models and len(models)>1:
            denominators={s:avg(pick(models["7B"],"A",s),lambda x:x["tracking_mae"]) for s in systems}
            scale=lambda rows:[dict(x,relative_error=x["tracking_mae"]/denominators[x["system"]]) for x in rows]
            lines.extend(["","| Paired contrast on the same cases | Normalized MAE gap | 95% interval |",
                          "|---|---:|---:|"])
            for size in [m for m in models if m!="7B"]:
                for rival in ("B","F"):
                    a=scale(pick(models[size],"F"))
                    b=scale(pick(models["7B"],rival))
                    # Equal family weighting even though the shared block set is larger.
                    centers,samples=zip(*(paired(pick(a,system=s),pick(b,system=s),key="relative_error",
                                                 return_samples=True) for s in systems))
                    lo,hi=np.quantile(np.stack(samples).mean(0),(.025,.975))
                    lines.append(f"| {size} F vs 7B {rival} | {mean(centers):+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        lines.extend(["","| Size | Frozen LLM parameters | Largest motor parameters | Combined deployed parameters | Median H200 batch decode (s) | Peak allocated GiB | Mean generated tokens |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        maxmotor=max(x["parameter_count"] for x in read(root/"nominal-fit.json"))
        for size in models:
            prefix="core" if size=="3B" else "size"
            inputs=[root/f"{prefix}-{size}-{phase}.json" for phase in ("first","post")]
            runs=[read(x) for x in inputs if x.exists()]
            if runs:
                items=[x for r in runs for x in r["answers"].values()]
                neural=runs[0]["config"]["parameters"]
                lines.append(f"| {size} | {neural:,} | {maxmotor:,} | {neural+maxmotor:,} | "
                             f"{median(x['latency_s'] for x in items):.2f} | "
                             f"{max(r['config']['gpu_peak_bytes'] for r in runs)/1024**3:.2f} | "
                             f"{avg(items,lambda x:x['output_tokens']):.1f} |")
    if live:
        lines.extend(["","## Repeated live environment changes","",
                      "All runs start with nominal operation. The first transition changes the incline. At "
                      "the second event, mass, friction, and drag change on the same incline. The second "
                      "comparison branches from the same end state of the updated first-event trace, after "
                      "one shared observed tick. The controller retains its original action path while "
                      "measured language generation delay is replayed. This is simulated latency replay.","",
                      "| Event | Method | Episodes | Tracking MAE (m/s) | Final 0.5 s MAE (m/s) | Median decode (s) |"
                      " Mean modified ticks |","|---|---|---:|---:|---:|---:|---:|"])
        for event in ("first","second"):
            for m in ("A","K","F","G","G_previous","G_related","H"):
                x=[r[event][m] for r in live if m in r[event]]
                if x:
                    lines.append(f"| {event} | {m} | {len(x)} | {avg(x,lambda r:r['tracking_mae']):.3f} | "
                                 f"{avg(x,lambda r:r['final_mae']):.3f} | {median(r['measured_decode_s'] for r in x):.2f} | "
                                 f"{avg(x,lambda r:r['changed']):.1f} |")
        filmed=[row for row in live if row["second"]["F"]["frames"]]
        if filmed:
            chosen=max(filmed,key=lambda x:sum(x[phase]["A"]["tracking_mae"]-x[phase]["F"]["tracking_mae"]
                                              for phase in ("first","second")))
            old={frame["t"]:frame for frame in chosen["first"]["A"]["frames"]}
            fresh=[frame for frame in chosen["first"]["F"]["frames"] if frame.get("program_active")]
            if fresh:
                one=fresh[min(36,len(fresh)-1)]
                rival=old[one["t"]]
                lines.extend(["","The replay selects an illustrative trajectory with a visible adaptation. At "
                              f"{one['t']:.2f} s the local target was {chosen['first']['F']['goal'][0]:.2f} m/s. "
                              f"The original motor reached {rival['v'][0]:.2f} m/s while the updated branch "
                              f"reached {one['v'][0]:.2f} m/s under the generated program "
                              f"`{one['program']}`. The paired table includes the entire cohort."])
    if oracle:
        first=sum(x["original"]["state"]["fall"] for x in oracle)
        best=sum(x["oracle"]["state"]["fall"] for x in oracle)
        lines.extend(["","## Offline Go1 correction authority","",
                      f"The coordinated-action oracle tested {len(oracle[0]['all'])} bounded joint-target candidates per "
                      f"saved state and resumed the original motor after one tick. Over {len(oracle)} states, "
                      f"falls changed from {first} to {best} within 500 ms. The oracle reads actual future outcomes "
                      "during its offline search. It estimates what the action interface could achieve.",""])
        if gates:
            lines.append(f"The full-course gate {'passed' if gates['passed'] else 'fell short'}. The paired "
                         "oracle and the two coupled simpler systems are all required under the stated protocol.")
    swap=root/"same-program-physics-swap.json"
    if swap.exists():
        pairs=read(swap)["rows"]
        lines.extend(["","## Swap the blueprint while holding the generated program fixed","",
                      "This block intervention runs the same authored F program twice. Only the referenced "
                      "values and dynamics inside its executable environment graph change. For verified "
                      "fallbacks both runs preserve the motor.","",
                      f"The stale blueprint changed the first issued command by at least 0.05 N in "
                      f"{sum(x['first_changed'] for x in pairs)}/{len(pairs)} matched cases. "
                      f"Mean tracking MAE was {avg(pairs,lambda x:x['updated']):.3f} m/s with the current "
                      f"blueprint and {avg(pairs,lambda x:x['stale']):.3f} m/s with the stale blueprint."])
    links={"Protocol":"protocol.json","Reproduction":"../../v28/README.md","System and model-size plots":"plots/systems-and-scale.png",
           "Held-out effects":"plots/block-composition.png","Grammar and runtime":"plots/validity-and-overhead.png",
           "H200 latency plot":"plots/inference-latency.png",
           "Live transition plot":"plots/live-transitions.png","Simulation recording":"transitions.mp4",
           "Incorrect physics replay":"incorrect-physics.mp4","Example executable blueprint":"blueprints/block-complete.phys",
           "Go1 oracle records":"go1-oracle.json","Slurm receipt":"slurm.tsv","Motor fitting receipts":"nominal-fit.json",
           "Competent motor-bank receipts":"stable-nominal-fit.json"}
    lines.extend(["","## Artifacts","",*(f"- [{k}]({v})" for k,v in links.items() if (root/v).is_file())])
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    report(args.root)
