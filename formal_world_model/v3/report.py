"""Build V3 statistics and deliverables from saved measured runs."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean,stdev

import numpy as np

MODELS={"A":"Compact goals","B":"Complete tokens","C":"Compiled AST","D":"Executed programme",
        "N":"Numeric subgoals","H":"Learned hierarchy","L":"Execution + geometric features","F":"Privileged oracle"}
KINDS=("iid","composition","arguments")
MARGIN=.02
MID=500


def load(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as fp: return json.load(fp)
    return json.loads(path.read_text())


def read(folder):
    index=load(folder/"checkpoint_manifest.json")["runs"]
    train={r["name"]:load(folder/f"run-{r['name']}.json") for r in index}
    test={r["name"]:load(folder/f"eval-{r['name']}.json.gz") for r in index}
    return train,test


def export(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as fp:
        csvout=csv.DictWriter(fp,fieldnames=fields,lineterminator="\n")
        csvout.writeheader()
        csvout.writerows({k:round(v,10) if isinstance(v,float) else v for k,v in row.items()} for row in rows)


def aligned(rows,key="success"):
    hashes=[c["hash"] for c in rows[0]["cases"]]
    if any([c["hash"] for c in r["cases"]]!=hashes for r in rows):
        raise ValueError("Episode sets are not paired")
    return np.asarray([[c[key] for c in r["cases"]] for r in rows],dtype=float)


def ci(data,seed=6859):
    x=np.mean(np.asarray(data,dtype=float),axis=0)
    indices=np.random.default_rng(seed).integers(0,len(x),(4000,len(x)))
    low,high=np.quantile(x[indices].mean(1),(.025,.975))
    return float(x.mean()),float(low),float(high)


def stats(rows,metric="success"):
    items=aligned(rows,metric)
    avg,lower,upper=ci(items)
    return {"success":avg,"ci_lower":lower,"ci_upper":upper,"n_layouts":items.shape[1],
            "n_seeds":items.shape[0],"seed_sd":stdev(items.mean(1)) if len(items)>1 else None}


def difference(a,b,metric="success"):
    if len(a)!=len(b) or [c["hash"] for c in a[0]["cases"]]!=[c["hash"] for c in b[0]["cases"]]:
        raise ValueError("Conditions used different paired layouts or seeds")
    return ci(aligned(a,metric)-aligned(b,metric))


def one(test,*,model,phase="primary",size=MID,suite="composition",noise=0,held=False,
        independent=False,intervention="none",demos=20000):
    rows=[]
    for record in sorted(test.values(),key=lambda x:x["configuration"]["seed"]):
        c=record["configuration"]
        if (c["model"],c["phase"],c["size"],c["demos"])!=(model,phase,size,demos): continue
        for r in record["rows"]:
            if (r["suite"],r["noise"],r["held_physics"],r["independent_physics"],r["intervention"])==(
                    suite,noise,held,independent,intervention):
                rows.append(r)
    return rows


def percent(x): return "—" if x is None else f"{100*x:.1f}%"
def pp(x): return "—" if x is None else f"{100*x:+.1f} pp"
def band(x): return f"{pp(x[0])} [{pp(x[1])}, {pp(x[2])}]"


def md(cols,rows):
    return "\n".join(["| "+" | ".join(cols)+" |","| "+" | ".join(["---"]*len(cols))+" |",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def flatten(train,test,oracle):
    results=[]
    for key,r in test.items():
        t=train[key]
        c=r["configuration"]
        for row in r["rows"]+r["intermediate"]:
            values={k:v for k,v in row["metrics"].items() if not isinstance(v,list)}
            for i,name in enumerate(("approach","acquire","transport","release")):
                for metric in ("op_episodes","op_episodes_completed","operation_attempts","operation_completions"):
                    values[f"{name}_{metric}"]=row["metrics"][metric][i]
            timing=row["timing"]
            success=sum(x["success"] for x in row["cases"])
            results.append({"run":key,**c,"parameters":r["parameters"],"suite":row["suite"],
                            "noise":row["noise"],"held_physics":row["held_physics"],
                            "independent_physics":row["independent_physics"],
                            "intervention":row["intervention"],"stage":row["stage"],
                            **values,**timing,"optimizer_steps":c["steps"],"seconds_per_success":timing["seconds"]/success if success else None,
                            "forward_batches_per_success":timing["forward_batches"]/success if success else None,
                            "flops_per_action_estimate":t["flops_per_action_estimate"]})
    for row in oracle:
        results.append({"model":"F","phase":"oracle","suite":row["suite"],"noise":row["noise"],
                        "held_physics":row["held_physics"],"independent_physics":row["independent_physics"],
                        "intervention":"none","stage":"oracle",**{k:v for k,v in row["metrics"].items()
                                                                   if not isinstance(v,list)},**row["timing"]})
    return results


def sample_rows(train,test):
    result=[]
    for name,r in test.items():
        c=r["configuration"]
        if c["model"] not in "AD" or c["size"]!=MID or c["phase"] not in ("data","primary","primitive"):
            continue
        for row in r["rows"]:
            if row["suite"] not in KINDS[:2] or row["noise"]!=0 or row["intervention"]!="none":
                continue
            result.append({"run":name,**c,"suite":row["suite"],"parameters":r["parameters"],**row["metrics"],"optimizer_steps":c["steps"],
                           **{k:train[name][k] for k in ("seen_training_transitions","primitive_pool_transitions",
                            "optimizer_draws","training_seconds","training_flop_estimate")}})
    return result


def summarize_capacity(test):
    architecture="ABCD"
    sizes=sorted({item["configuration"]["size"] for item in test.values() if item["configuration"]["phase"]=="primary"})
    mapping={}
    output=[]
    for suite in KINDS:
        for model in architecture:
            for size in sizes:
                rows=one(test,model=model,size=size,suite=suite)
                if not rows: continue
                parameters=next(r["parameters"] for r in test.values() if
                                r["configuration"]["phase"]=="primary" and r["configuration"]["model"]==model and
                                r["configuration"]["size"]==size)
                mapping[(suite,model,size)]=(parameters,rows)
                output.append({"suite":suite,"model":model,"nominal_size":size,"parameters":parameters,**stats(rows)})
    return output,mapping


def thresholds(matrix,mapping,train,test):
    cap=[]
    for suite in KINDS[:2]:
        for target in (.2,.3,.4,.5,.6,.7):
            left=sorted((r for r in matrix if r["suite"]==suite and r["model"]=="A" and r["success"]>=target),
                        key=lambda r:r["parameters"])
            right=sorted((r for r in matrix if r["suite"]==suite and r["model"]=="D" and r["success"]>=target),
                         key=lambda r:r["parameters"])
            row={"suite":suite,"target":target,"a_parameters":left[0]["parameters"] if left else None,
                 "d_parameters":right[0]["parameters"] if right else None,"factor":None,"noninferior":None}
            if left and right:
                a,d=left[0],right[0]
                gain=difference(mapping[suite,"D",d["nominal_size"]][1],mapping[suite,"A",a["nominal_size"]][1])
                row.update(factor=a["parameters"]/d["parameters"],delta=gain[0],delta_lower=gain[1],delta_upper=gain[2],
                           noninferior=gain[1]>=-MARGIN)
            cap.append(row)
    sample=[]
    for suite in KINDS[:2]:
        for target in (.2,.3,.4,.5,.6,.7):
            entry={"suite":suite,"target":target}
            found={}
            for kind in "AD":
                for n in (500,1000,2500,5000,10000,20000):
                    rows=one(test,model=kind,phase="primary" if n==20000 else "data",suite=suite,demos=n)
                    if rows and stats(rows)["success"]>=target:
                        found[kind]=n,rows
                        break
                entry[f"{kind.lower()}_demos"]=found[kind][0] if kind in found else None
            if len(found)==2:
                a,d=found["A"],found["D"]
                gain=difference(d[1],a[1])
                entry.update(factor=a[0]/d[0],delta=gain[0],delta_lower=gain[1],delta_upper=gain[2],
                             noninferior=gain[1]>=-MARGIN)
            sample.append(entry)
    return cap,sample


def wall(folder,train,test,oracle):
    metrics=flatten(train,test,oracle)
    export(folder/"metrics.csv",metrics)
    matrix,mapping=summarize_capacity(test)
    export(folder/"capacity_scaling.csv",matrix)
    export(folder/"sample_efficiency.csv",sample_rows(train,test))
    export(folder/"compositional_generalization.csv",[r for r in metrics if r["suite"] in KINDS[1:]])
    cap,data=thresholds(matrix,mapping,train,test)
    export(folder/"capacity_substitution.csv",cap)
    export(folder/"sample_substitution.csv",data)
    edit_table=[]
    latency=[]
    teacher=[]
    ablations=[]
    for r in test.values():
        c=r["configuration"]
        s={"run":r["name"],"parameters":r["parameters"],**c}
        for row in r["edits"]:
            for label in ("all",*dict.fromkeys(q["label"] for q in row["cases"])):
                chosen=[q for q in row["cases"] if label=="all" or q["label"]==label]
                edit_table.append({**s,"edit_type":label,"noise":row["noise"],"held_physics":row["held_physics"],
                    "additional_demos":0,"gradient_updates":0,"n":len(chosen),
                    **{k:mean(q[k] for q in chosen) for k in row["metrics"]}})
        for row in r["latency"]:
            latency.append({**s,"flops_per_action_estimate":train[r["name"]]["flops_per_action_estimate"],**row})
        for key,row in r["teacher"].items():
            teacher.append({**s,"split":key,**row})
        for key,row in r["condition_sensitivity"].items():
            ablations.append({**s,"suite":"matched_observations","intervention":key,**row})
    ablations.extend(r for r in metrics if r["intervention"]!="none" or r["phase"] in
                     ("conditioning_pilot","numeric","learned_hierarchy","extra_features","token_baseline","primitive"))
    paired_edit=[]
    for held in (False,True):
        for left,right in (("D","A"),("D","B"),("D","C")):
            pools={}
            for kind in (left,right):
                records=[r for r in test.values() if r["configuration"]["phase"]=="primary"
                         and r["configuration"]["size"]==MID and r["configuration"]["model"]==kind]
                records.sort(key=lambda r:r["configuration"]["seed"])
                pools[kind]=[next(x for x in r["edits"] if x["held_physics"]==held) for r in records]
            if not pools[left]: continue
            for metric in ("edited_success","intended_change","shared_constraints_retained"):
                delta=difference(pools[left],pools[right],metric)
                paired_edit.append({"comparison":f"{left}-{right}","held_physics":held,"metric":metric,
                                    "mean":delta[0],"ci_lower":delta[1],"ci_upper":delta[2]})
    export(folder/"frozen_program_edits.csv",edit_table)
    export(folder/"paired_edit_effects.csv",paired_edit)
    export(folder/"inference_efficiency.csv",latency)
    export(folder/"action_prediction.csv",teacher)
    export(folder/"conditioning_ablations.csv",ablations)
    return matrix,mapping,cap,data,edit_table,latency,teacher


def report(folder,train,test,oracle,results):
    matrix,mapping,cap,data,edits,latency,teacher=results
    sizes=sorted({r["nominal_size"] for r in matrix})
    small,large=sizes[0],sizes[-1]
    ds=load(folder/"dataset_manifest.json")
    pick=load(folder/"selection.json")
    fit=load(folder/"training_complete.json")
    finish=load(folder/"evaluation_complete.json")
    workload=fit["workload_count"]
    base=lambda model,size=MID,**kw:one(test,model=model,size=size,**kw)
    gains={}
    for suite in ("iid","composition"):
        a=base("A",large,suite=suite)
        d=base("D",small,suite=suite)
        gains[suite]=difference(d,a)
    psmall=next(i["parameters"] for i in matrix if i["model"]=="D" and i["nominal_size"]==small)
    plarge=next(i["parameters"] for i in matrix if i["model"]=="A" and i["nominal_size"]==large)
    run_data={m:next(x for x in train.values() if x["configuration"]["phase"]=="primary" and
                     x["configuration"]["model"]==m and x["configuration"]["size"]==s)
              for m,s in (("A",large),("D",small))}
    speed={}
    for model,size in (("A",large),("D",small)):
        speed[model]={b:mean(r["end_to_end_us_per_action"] for r in latency if r["model"]==model and r["size"]==size
                           and r["batch"]==b) for b in {r["batch"] for r in latency}}
    paired_group={m:difference(base("D",noise=.3,held=True),base(m,noise=.3,held=True)) for m in "ABC"}
    numeric_delta=difference(base("D"),base("N",phase="numeric"))
    hierarchy_delta=difference(base("D"),base("H",phase="learned_hierarchy"))
    stage_results=[]
    for model,phase in (("A","primary"),("B","primary"),("C","primary"),("D","primary"),("N","numeric"),
                        ("H","learned_hierarchy"),("L","extra_features"),("D","token_baseline"),("D","primitive")):
        row=[f"{model} · {phase}"]
        for suite,kwargs in (("iid",{}),("composition",{}),("arguments",{}),
                             ("composition",{"noise":.3,"held":True})):
            rows=base(model,phase=phase,suite=suite,**kwargs)
            row.append(percent(stats(rows)["success"]) if rows else "—")
        stage_results.append(row)
    stress=[]
    for noise,held,independent in ((0.,False,False),(.1,False,False),(.2,False,False),(.3,False,False),
                                      (.4,False,False),(.3,True,False),(.3,False,True)):
        a,d=(base(m,noise=noise,held=held,independent=independent) for m in "AD")
        row=next(x for x in oracle if (x["suite"],x["noise"],x["held_physics"],x["independent_physics"])==
                 ("composition",noise,held,independent))
        stress.append([percent(noise)+(" · unfamiliar" if held else " · independent" if independent else ""),
                       percent(stats(a)["success"]),percent(stats(d)["success"]),percent(row["metrics"]["success"]),
                       band(difference(d,a))])
    data_curve={k:{} for k in "AD"}
    for kind in "AD":
        for n in (500,1000,2500,5000,10000,20000):
            pools=base(kind,phase="primary" if n==20000 else "data",demos=n)
            data_curve[kind][n]=stats(pools)["success"]
    no_overlap=all(r["factor"] is None for r in cap)
    no_data_overlap=all(r.get("factor") is None for r in data)
    observed_n=mean(r["metrics"]["edited_success"] for record in test.values()
                    if record["configuration"]["model"]=="D" and record["configuration"]["size"]==MID
                    and record["configuration"]["phase"]=="primary" for r in record["edits"] if r["held_physics"])
    extended_path=folder/"extended_budget_controls.csv"
    if extended_path.exists():
        with extended_path.open() as stream:
            extended=list(csv.DictReader(stream))
    else:
        extended=[]
    extended_delta=[]
    if extended:
        primary_small=next(r for r in test.values() if r["configuration"]["phase"]=="primary"
                           and r["configuration"]["model"]=="D" and r["configuration"]["size"]==small
                           and r["configuration"]["seed"]==1741)
        for item in load(folder/"extended_complete.json")["checkpoints"]:
            if item["config"]["model"]!="S": continue
            file=folder/"extended_budget"/str(item["steps"])/f"eval-{item['name']}.json.gz"
            extra=load(file)
            for suite,noise,held in (("iid",0,False),("composition",0,False),("composition",.3,True)):
                left=next(row for row in primary_small["rows"] if row["suite"]==suite and row["noise"]==noise
                          and row["held_physics"]==held and row["intervention"]=="none")
                right=next(row for row in extra["rows"] if row["suite"]==suite and row["noise"]==noise
                           and row["held_physics"]==held)
                extended_delta.append([item["steps"],suite+(" · unfamiliar physics" if held else ""),
                    percent(left["metrics"]["success"]),percent(right["metrics"]["success"]),
                    band(difference([left],[right]))])
    doc=[
        "# Executable formal program conditioning",
        f"V3 completed {workload} trained configurations on one {fit['gpu']} at a time. The primary comparison includes "
        f"four capacities, four architectures, and seeds {', '.join(map(str,fit['seeds']))}. Training job {fit['job']} "
        f"ran for {fit['seconds']/60:.1f} minutes. Evaluation job {finish['job']} ran for {finish['seconds']/60:.1f} minutes.",
        f"The training pool contains {ds['datasets']['full']['episodes']:,} demonstrations and "
        f"{ds['datasets']['full']['transitions']:,} transitions. Primary policies used {fit['steps']:,} AdamW updates and "
        f"batch size {fit['batch']}. {pick['conditioning'].capitalize()} conditioning won the validation-only pilot. "
        "An early run without the common object-marker channel was cancelled and preserved separately. "
        "All results below use the corrected common observation.",
        "## Model capacity and sample requirements",
        "The final IID suite balances familiar single-color and ordered multicolor programs. The earlier validation "
        "pilot used the prespecified simple tasks. The bootstrap resamples "
        "paired episode indices, averages the three fitted seeds, and holds the trained weights fixed. "
        "The CSVs report seed standard deviations separately. The prespecified noninferiority margin was 2 percentage points.",
        md(["Split","Nominal tier","A compact","B tokens","C AST","D executed"],[
            [suite,f"{n}K",*[percent(stats(mapping[suite,m,n][1])["success"]) if (suite,m,n) in mapping else "—" for m in "ABCD"]]
            for suite in KINDS[:2] for n in sizes]),
        f"The smallest executed model had {psmall:,} weights, and the largest compact model had {plarge:,}. "
        f"That measured pair differs by **{plarge/psmall:.1f}× in parameters**. Paired D-minus-A success was "
        f"{band(gains['iid'])} on deterministic IID layouts and {band(gains['composition'])} on deterministic compositions. "
        "The pair is separate from the target-threshold substitution factor.",
        md(["Threshold split","Target","Minimum tested A","Minimum tested D","Capacity factor","Paired noninferiority"],[
            [r["suite"],percent(r["target"]),f"{r['a_parameters']:,}" if r["a_parameters"] else "Unreached",
             f"{r['d_parameters']:,}" if r["d_parameters"] else "Unreached",
             f"{r['factor']:.2f}×" if r["factor"] else "—",
             "met" if r["noninferior"] else "unresolved" if r["noninferior"] is not None else "—"] for r in cap]),
        "Minimum values are measured on the tested grid and use point estimates to find candidates. The paired CI check "
        "indicates which candidate reaches noninferiority against its matched comparator. The grid leaves factors undefined "
        "when one family never reaches the target. These are exploratory across multiple thresholds.",
        md(["Threshold split","Target","Minimum tested A demos","Minimum tested D demos","Data factor","Paired noninferiority"],[
            [r["suite"],percent(r["target"]),r["a_demos"] or "Unreached",r["d_demos"] or "Unreached",
             f"{r['factor']:.2f}×" if r.get("factor") else "—",
             "met" if r.get("noninferior") else "unresolved" if "noninferior" in r else "—"] for r in data]),
        "Sample subsets are prefixes of the same randomized episode stream. The primary learning curves use fixed optimizer "
        "draws at every subset size, so decreasing the number of unique demonstrations increases their reuse. "
        "The isolated-primitive arm replaces every fourth minibatch with isolated operations at the same update and draw budget.",
        "## Compositions, controls, and physical uncertainty",
        md(["Matched tier control","IID","Held-out composition","Held-out arguments","Held-out physics"],stage_results),
        md(["Disturbance","Compact A","Executed D","Privileged oracle","D − A with paired 95% CI"],stress),
        "On unfamiliar physics at the 500K tier, paired D-minus-A, D-minus-B, and D-minus-C success changes were "
        + ", ".join(f"{m} {band(d)}" for m,d in paired_group.items()) + ".",
        "The privileged oracle uses exact latent V2 movement mixtures and shortest-path fields for the active subgoal. "
        "It is a reactive upper reference and incurs stochastic failures. V2 used a different task catalog, so relative "
        "noise sensitivity against its scorer cannot be identified from historical percentages.",
        "## Frozen program editing",
        md(["Model and regime","Physics","Original","Edited","Intended change","Shared invariants retained"],[
            [f"{model} · {phase}","unfamiliar" if held else "seen",
             *[percent(mean(r[k] for r in batch)) for k in
               ("original_success","edited_success","intended_change","shared_constraints_retained")]]
            for model,phase in (("A","primary"),("B","primary"),("C","primary"),("D","primary"),
                                ("N","numeric"),("H","learned_hierarchy"))
            for held in (False,True)
            for batch in [[r for r in edits if r["model"]==model and r["phase"]==phase
                           and r["held_physics"]==held and r["edit_type"]=="all"]] if batch]),
        "The paired edit table records bootstrap intervals for edited success, intended changes, and shared-constraint retention. "
        "The branch edit also changes the restriction clause. Alpha-renaming provides a separate equivalence check.",
        "Each frozen pair uses the same physical layout and per-step random numbers. Intended change requires a successful "
        "edited rollout and failure when replaying the original actions against the revised program. A semantically equivalent "
        "branch or spelling edit can preserve success without needing a change in behavior.",
        "## Dependence on the operation and its arguments",
        md(["Intervention","OOD composition success","Paired change from original"],[
            [mode,percent(stats(rows)["success"]),band(difference(rows,base("D",noise=.3,held=True)))]
            for mode in ("null","shuffle","operation","argument","pc","equivalent")
            for rows in [base("D",noise=.3,held=True,intervention=mode)] if rows]),
        "Interventions corrupt the supplied conditions before the forward pass. The original program and verifier determine "
        "the task. Removal and corruption are distribution shifts, while alpha-renaming preserves program meaning. "
        "Destination, order, branch and retry edits separately exercise program changes. Numeric scheduling provides "
        "comparable subgoals through a fixed delivery controller. The learned hierarchy has operation and target label "
        "supervision and predicts both fields at inference.",
        "## Cost and predictive uncertainty",
        f"For the small-D/large-A pair the estimated training arithmetic ratio A/D is "
        f"{run_data['A']['training_flop_estimate']/run_data['D']['training_flop_estimate']:.1f}×. "
        f"Measured training wall time was "
        f"{run_data['A']['training_seconds']:.1f} s for A and {run_data['D']['training_seconds']:.1f} s for D "
        "for the first retained seed. Forward FLOPs count recurrent, dense, convolutional and attention arithmetic. "
        "The training estimate multiplies forward arithmetic by three and excludes CPU preprocessing and optimizer overhead.",
        md(["Batch","Large A µs/action","Small D µs/action","Measured A/D speed"],[
            [b,f"{speed['A'][b]:.1f}",f"{speed['D'][b]:.1f}",f"{speed['A'][b]/speed['D'][b]:.2f}×"]
            for b in sorted(speed["A"])]),
        "Synchronized end-to-end decision timing includes the interpreter, tensor construction, neural forward, and action "
        "selection. One-time parsing and verification are reported separately. The microbenchmark uses initial states; "
        "the full rollout telemetry records actual compute, task wall time, and forward batches. Batch-size-1 overhead "
        "includes GPU synchronization and transfer.",
        md(["Model","IID action NLL","IID entropy (nats)","OOD action NLL","OOD entropy (nats)","OOD action ECE"],[
            [m,*[f"{mean(r[k] for r in teacher if r['model']==m and r['size']==MID and r['phase']=='primary' and r['split']==split):.3f}"
                for split,k in (("iid","nll"),("iid","entropy"),("composition_ood","nll"),
                                ("composition_ood","entropy"),("composition_ood","ece10"))]] for m in "ABCD"]),
        "These cross-entropies and predictive entropies are finite-model estimates. They cannot identify true "
        "conditional mutual information or prove a parameter requirement analytically.",
        *(["## Extended training and a stronger compact baseline",
           "This separate seed-1741 diagnostic trains A, D and the learned hierarchy for 8,000 updates, and trains S "
           "at both budgets. S receives spatial masks for all objects and bins compatible with outstanding counts. "
           "It still learns the active request, target, phase and movement. This checks whether the early compact "
           "baseline saturated or benefited from better goal visibility. O and G receive unordered color-by-bin goals. "
           "G additionally receives invariants. These deliberately reduced-information arms test knowledge completeness.",
           md(["Model","Parameters","Updates","IID","Held-out compositions","Held-out physics"],[
               [m,f"{int(rows[0]['parameters']):,}",n,
                *[percent(float(next(r for r in rows if r["suite"]==suite and r["held_out_physics"]==held)["success"]))
                  for suite,held in (("iid","False"),("composition","False"),("composition","True"))]]
               for m,n in dict.fromkeys((r["model"],r["steps"]) for r in extended)
               for rows in [[r for r in extended if (r["model"],r["steps"])==(m,n)]]]),
           md(["S optimizer steps","Paired seed-1741 split","98K D at 2,000 steps","4.96M spatial S","D minus S"],
              extended_delta),
           "The 8,000-step arms are supplemental. Primary substitution estimates keep their original fixed training budget."]
          if extended else []),
        "## Research conclusions",
        f"1. **Neural capacity.** The smallest D outperformed the largest A on deterministic composition by "
        f"{band(gains['composition'])}. This supports capacity substitution for the tested implementation and training budget.",
        "2. **Factor.** " + (
            "A crossed none of the prespecified 20–70% targets on the primary curves. The threshold-defined factor is "
            "therefore unavailable. The measured smaller-model comparison establishes a gap, without identifying the minimum "
            "size at which A could close it." if no_overlap else
            "Use the threshold-specific table for measured factors and corresponding paired uncertainty."),

        f"3. **Data.** At the 500K tier, D with 500 demonstrations reached "
        f"{percent(data_curve['D'][500])} deterministic compositional success. A with 20,000 reached "
        f"{percent(data_curve['A'][20000])} at the same update budget. "
        + ("A threshold data factor remains unmeasured." if no_data_overlap else
           "See the threshold table for sample ratios on common targets."),
        "4. **Training compute.** Parameter matching, arithmetic estimates and observed seconds are reported separately. "
        "The same number of optimizer batches was used for the primary comparisons.",
        f"5. **Inference latency.** The batch-one cost was {speed['D'][1]:.0f} μs for small D and "
        f"{speed['A'][1]:.0f} μs for large A, including condition generation and synchronized "
        "action selection. This measures latency for the tested pair; a matched-threshold latency factor "
        "requires enough overlap in achieved performance.",
        "6. **Complete vs executed.** B and C expose whole programs while D exposes executed state and arguments. "
        "Their matched-capacity rows identify the contribution of this extra computed information under the common budget.",
        "7. **AST vs tokens.** Compare C against B at each tier. The token-conditioned active-operation baseline additionally "
        "separates tokenization from online interpretation.",
        "8. **Dependence.** The matched-observation probability changes and full-rollout corruption controls measure "
        "sensitivity to operation, binding and interpreter state.",
        "9. **Composition.** The held-out suite combines familiar physical primitives into new repetitions, orderings, "
        "nested sequences and branch forms. The separate argument suite examines selector, color and bin combinations.",
        f"10. **Editing.** Executed conditioning reached {percent(observed_n)} sampled edited-task success under unfamiliar "
        "physics. Intended change and shared invariant retention appear above. All weights stay frozen.",
        "11. **Unfamiliar physics.** The stochastic sweep includes independent movement mixtures and held-out physical parameters. "
        "Both policies still act from public histories.",
        f"12. **Executable semantics vs subgoals.** The numeric scheduler exposed comparable active subgoals. "
        f"The DSL policy's paired deterministic-composition difference against it was {band(numeric_delta)}. "
        "The comparison supports delegated execution as the operative mechanism and leaves an advantage specific "
        "to the DSL unestablished.",
        f"13. **Hierarchy.** The learned hierarchy used the same demonstrations with operation and target supervision. "
        f"The matched executed policy led by {band(hierarchy_delta)} on deterministic compositions.",
        "14. **Delegated decisions.** The interpreter binds a target by a declared observable selector, advances sequence "
        "and loop instructions, dispatches branches, tracks releases, and retries an incomplete operation.",
        "15. **Remaining execution.** Primitive movement, path choice, avoiding collisions, dealing with stochastic "
        "slip and carry failures, and releasing at the intended tile remain neural responsibilities.",
        "16. **Limits.** The language covers bounded delivery tasks with restricted control flow. The CARRYING branch "
        "is tested directly under both custody states, while most benchmark rollouts begin empty-handed and enter its "
        "acquisition arm. Unseen physical operations and continuous residual control require separate tests. "
        "The results rely on privileged training labels and an 8×8 benchmark. Syntactic and abstract validity leave physical execution open.",
        "## Reproduction and evidence",
        "Run from the project root. The source files document the task grammar, public data boundary, architecture, and training protocol.",
        "    t=$(sbatch --parsable v3_train.slurm --output results/formal_conditioning_v3_reproduction)\n"
        "    e=$(sbatch --parsable --dependency=afterok:$t v3_eval.slurm --output results/formal_conditioning_v3_reproduction)\n"
        "    x=$(sbatch --parsable --dependency=afterok:$e v3_extended.slurm results/formal_conditioning_v3_reproduction)\n"
        "    sbatch --dependency=afterok:$x v3_finalize.slurm results/formal_conditioning_v3_reproduction",
        "The output directory contains checksum-verified checkpoints, the dataset and split manifests, raw paired episode metrics, "
        "example annotations, full rollout traces with neural distributions, and the artifact verification record.",
        "The native W&B archive is indexed in wandb-offline.verified.json." if (folder/"wandb-offline.verified.json").exists()
        else "Native W&B export is tracked by the artifact job.",
    ]
    return "\n\n".join(doc)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    train,test=read(folder)
    oracle=load(folder/"oracle.json.gz")
    exports=wall(folder,train,test,oracle)
    (folder/"REPORT.md").write_text(report(folder,train,test,oracle,exports))


if __name__=="__main__":
    main()
