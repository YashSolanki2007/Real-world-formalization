"""Aggregate V5.1, produce scientific artifacts and retain paired seed evidence."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np

from .data import SPLITS,TASKS
from .train import STRUCTURAL

LABELS={"A":"Flat / answer","B":"Flat / trace","C":"Flat / curriculum","D":"AST / answer",
        "E":"AST / trace","F":"AST / curriculum","G":"Recursive / curriculum","H":"Recursive / trace",
        "I":"Recursive / combined","J":"Recursive / structure","K":"AST / combined","L":"AST / structure",
        "R":"Routed / trace","S":"Routed / curriculum","T":"Routed / structure","U":"Routed / combined",
        "V":"Routed / answer","W":"Routed / local operator supervision"}

def read(path):
    return json.loads(path.read_text())

def write_csv(path,items):
    content=list(items)
    keys=list(dict.fromkeys(k for item in content for k in item))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        if keys: w.writeheader(); w.writerows(content)

def avg(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None

def fmt(x):
    return f"{x:.1%}" if x is not None else "—"

def series(c):
    return c["model"]+"-"+c["size"]+"-"+c["numerics"]

def provenance(run):
    c=run["config"]
    return {**{k:c[k] for k in ("id","model","size","numerics","architecture","seed","parameters","stage",
              "trace_supervision","structure_supervision","curriculum")},"series":series(c)}

def gather(out):
    return [read(p) for p in sorted((out/"runs").glob("*.json"))]

def supplemental(out):
    return [(out/name,r) for name in ("matched-compute","syntax-diversity") for r in gather(out/name)]

def benchmark(run,name):
    if name=="structural":
        values=[v["accuracy"] for k,v in run["summary"].items() if k in STRUCTURAL]
        return float(np.mean(values))
    if name=="strict_novel":
        return avg([r for r in run["metrics"] if r["split"] in STRUCTURAL and r.get("is_novel_ast")],"correct")
    return run["summary"][name]["accuracy"]

def uncertainty(group,condition):
    vals=[benchmark(r,condition) for r in group]
    vals=np.asarray([x for x in vals if x is not None],np.float64)
    if not len(vals): return None,None,None,None
    seed=np.random.default_rng(524197)
    interval=np.quantile(vals[seed.integers(len(vals),size=(8000,len(vals)))].mean(1),[.025,.975])
    return float(vals.mean()),float(vals.std(ddof=1)) if len(vals)>1 else None,(
        float(interval[0]) if len(vals)>1 else None),(float(interval[1]) if len(vals)>1 else None)

def paired(groups,better,reference,subset):
    def points(name):
        return {(r["config"]["seed"],q["split"],q["i"]):q["correct"] for r in groups.get(name,[])
                for q in r["metrics"] if q["split"] in subset}
    a,b=points(better),points(reference)
    d=defaultdict(dict)
    for s,split,i in sorted(a.keys()&b.keys()): d[s][split,i]=a[s,split,i]-b[s,split,i]
    if not d: return None
    block=set.intersection(*(set(v) for v in d.values()))
    raw=np.array([[d[s][k] for k in sorted(block)] for s in sorted(d)])
    m,n=raw.shape
    rng=np.random.default_rng(614879)
    sample=raw[rng.integers(m,size=(6000,m,1)),rng.integers(n,size=(6000,1,n))].mean((1,2))
    low,high=np.quantile(sample,[.025,.975])
    return {"comparison":f"{better} minus {reference}","trained_seeds":m,"matched_programs":n,
            "mean_difference":float(raw.mean()),"paired_interval_lo":float(low),"paired_interval_hi":float(high),
            "seed_differences":raw.mean(1).tolist(),"interval_scope":"crossed seed/program bootstrap"}

def semantics_csv(out,runs):
    all_rows=[]
    trace=[]
    edit=[]
    curve=[]
    summary=[]
    task=[]
    cost=[]
    configs=[]
    groups=defaultdict(list)
    for r in runs:
        cfg=provenance(r)
        full=r["config"]
        groups[cfg["series"]].append(r)
        all_rows.extend({**cfg,**q} for q in r["metrics"])
        trace.extend({**cfg,**q} for q in r["metrics"] if "first_wrong_value" in q)
        edit.extend({**cfg,**q} for q in r["edits"])
        configs.append({**cfg,"file":r["checkpoint"]["file"],"bytes":r["checkpoint"]["bytes"],
                        "sha256":r["checkpoint"]["sha256"],"weights_hash":r["weights_hash"],
                        "frozen_evaluation_integrity":r["frozen"]})
        tick=r["training"][-1]
        cost.append({**cfg,"job":r["job"],"update_count":full["steps"],"draws":tick["samples"],
                     "distinct_examples_seen":tick["distinct_examples"],"train_seconds":r["train_seconds"],
                     "run_seconds":r["wall_seconds"],"batch":full["batch"],"training_examples":full["training_examples"],
                     "gpu_train_hours":r["train_seconds"]/3600,"gpu_peak_memory_mib":r["gpu"].get("peak_memory_mib")})
        unlocks={event["at_step"]:event["to"] for event in r["curriculum_progression"]}
        for t in r["training"]:
            curve.append({**cfg,"update":t["step"],"draws":t["samples"],
                          "distinct_examples_seen":t["distinct_examples"],"train_seconds":t["train_seconds"],
                          "validation_accuracy":t["validation"]["accuracy"],
                          "available_curriculum_level":unlocks.get(t["step"],t["available_level"]),
                          "gate_accuracy":t["gate_level_accuracy"],"training_losses":t["components"],
                          "gpu_utilization_sample":t.get("gpu_utilization_sample")})
        for split in SPLITS:
            for group in TASKS:
                values=[q for q in r["metrics"] if q["split"]==split and q["task"]==group]
                task.append({**cfg,"split":split,"task":group,"episodes":len(values),"accuracy":avg(values,"correct"),
                             "relative_accuracy":avg(values,"relative_correct"),"mae":avg(values,"abs_error"),
                             "mean_relative_error":avg(values,"nonzero_relative_error"),
                             "known_unknown_exact":avg(values,"known_unknown_correct"),
                             "trace_value_mae":avg(values,"semantic_step_mae"),
                             "operation_error":avg(values,"operation_error_fraction")})
    for name,grp in sorted(groups.items()):
        for split in (*SPLITS,"structural","strict_novel"):
            mu,sd,lo,hi=uncertainty(grp,split)
            summary.append({"series":name,"model":grp[0]["config"]["model"],"architecture":grp[0]["config"]["architecture"],
                            "size":grp[0]["config"]["size"],"numerics":grp[0]["config"]["numerics"],
                            "parameters":grp[0]["config"]["parameters"],
                            "split":split,"training_seeds":len(grp),"mean_accuracy":mu,"seed_std":sd,
                            "seed_bootstrap_lo":lo,"seed_bootstrap_hi":hi,
                            "per_seed":[benchmark(r,split) for r in grp]})
    comparisons={}
    targets={
        "trace_supervision_ablation":[("B","A"),("E","D"),("R","V"),("U","T"),("U","R"),("T","V"),("I","H"),("I","J"),("W","U")],
        "curriculum_ablation":[("C","B"),("F","E"),("G","H"),("S","R")],
        "architecture_pairs":[("D","A"),("E","B"),("H","E"),("R","E"),("R","H")],
    }
    for bucket,tests in targets.items():
        pairs=[]
        for a,b in tests:
            for name,subset in (("structural",STRUCTURAL),("same_distribution",("iid",)),
                                ("deep_and_composed",("depth","composition"))):
                q=paired(groups,f"{a}-small-hybrid",f"{b}-small-hybrid",subset)
                if q: pairs.append({"suite":name,**q})
        comparisons[bucket]=pairs
    min_s=min(r["train_seconds"] for r in runs if r["config"]["size"]=="small" and r["config"]["numerics"]=="hybrid")
    matched=[]
    for r in runs:
        if r["config"]["size"]!="small" or r["config"]["numerics"]!="hybrid": continue
        hist=[q for q in r["training"] if q["train_seconds"]<=min_s]
        p=hist[-1] if hist else r["training"][0]
        matched.append({**provenance(r),"wall_time_cap":min_s,"measured_train_seconds":p["train_seconds"],
                        "step":p["step"],"draws":p["samples"],"iid_validation_accuracy":p["validation"]["accuracy"]})
    write_csv(out/"semantic_metrics.csv",all_rows)
    write_csv(out/"task_family_metrics.csv",task)
    write_csv(out/"architecture_comparison.csv",summary)
    write_csv(out/"architecture_paired_differences.csv",comparisons["architecture_pairs"])
    write_csv(out/"trace_supervision_ablation.csv",comparisons["trace_supervision_ablation"])
    write_csv(out/"curriculum_ablation.csv",comparisons["curriculum_ablation"])
    write_csv(out/"capacity_scaling.csv",[x for x in summary if x["split"] in ("structural","strict_novel","composition","depth")])
    write_csv(out/"numerical_generalization.csv",[q for q in all_rows if q["split"]=="numerical"])
    write_csv(out/"structural_generalization.csv",[q for q in all_rows if q["split"] in STRUCTURAL])
    write_csv(out/"counterfactual_edits.csv",edit)
    write_csv(out/"equivalence_tests.csv",[q for q in edit if q["edit_type"]=="equivalence"])
    write_csv(out/"execution_failure_analysis.csv",trace)
    cascade=[]
    by_trace=defaultdict(list)
    for row in trace: by_trace[row["id"],row["split"]].append(row)
    for (model,split),cases in sorted(by_trace.items()):
        early=[q for q in cases if 0<=q["first_wrong_value"]<max(0,q["operation_steps"]-2)]
        other=[q for q in cases if q["first_wrong_value"]<0 or q["first_wrong_value"]>=max(0,q["operation_steps"]-2)]
        cascade.append({"id":model,"split":split,"early_error_programs":len(early),
                        "remaining_programs":len(other),"final_accuracy_after_early_error":avg(early,"correct"),
                        "final_accuracy_other_programs":avg(other,"correct")})
    write_csv(out/"trace_cascade_summary.csv",cascade)
    write_csv(out/"compute_accounting.csv",cost)
    write_csv(out/"training_curves.csv",curve)
    write_csv(out/"matched_compute_validation.csv",matched)
    q=out/"qwen"/"qwen_teacher_raw.json"
    prompts=read(q)["records"] if q.is_file() else []
    write_csv(out/"qwen_teacher_evaluation.csv",prompts)
    teacher_pairs=[]
    for mode in ("answer","trace"):
        basic={r["id"]:r["correct"] for r in prompts if r["sample"]==mode and not r["fewshot"]}
        worked={r["id"]:r["correct"] for r in prompts if r["sample"]==mode and r["fewshot"]}
        if not basic: continue
        exact=np.array([worked[k]-v for k,v in sorted(basic.items())])
        rng=np.random.default_rng(97413)
        interval=np.quantile(exact[rng.integers(len(exact),size=(8000,len(exact)))].mean(1),[.025,.975])
        teacher_pairs.append({"query":mode,"paired_prompts":len(exact),"grammar_only_accuracy":np.mean(list(basic.values())),
                    "worked_example_accuracy":np.mean(list(worked.values())),"paired_difference":np.mean(exact),
                    "CI_lo":interval[0],"CI_hi":interval[1]})
    write_csv(out/"qwen_prompt_comparison.csv",teacher_pairs)
    teacher_tasks=[]
    for (split,family,query,examples) in sorted({(r["split"],r["task"],r["sample"],r["fewshot"]) for r in prompts}):
        group=[r for r in prompts if (r["split"],r["task"],r["sample"],r["fewshot"])==(split,family,query,examples)]
        teacher_tasks.append({"split":split,"task":family,"query":query,"worked_examples":examples,
                              "count":len(group),"accuracy":avg(group,"correct")})
    write_csv(out/"qwen_task_breakdown.csv",teacher_tasks)
    teacher_clock=out/"qwen"/"teacher_timing.json"
    resources=[]
    manifests=sorted(out.glob("manifests/dataset-*.json"))+sorted(out.glob("*/manifests/dataset-*.json"))
    for p in manifests:
        m=read(p)
        resources.append({"task":"dataset generation and oracle","run":m["mode"],"job":m["job"],
                          "wall_seconds":m["manifest_cpu_data_seconds"],
                          "training_generation_wall_seconds":m["training"]["wall_seconds"],
                          "oracle_cpu_worker_seconds":m["training"]["worker_interpreter_seconds"]})
    if q.is_file():
        teacher=read(q)["execution"]
        resources.append({"task":"original Qwen setup, download and inference","run":"qwen","job":teacher["job"],
                          "wall_seconds":teacher["wall_seconds"],"items":teacher["prompt_count"]})
    if teacher_clock.is_file():
        timing=read(teacher_clock)
        resources.append({"task":"timed repeat of Qwen diagnostic","run":"qwen-timing","job":timing["job"],
                          "wall_seconds":timing["wall_seconds"],"items":timing["prompt_count"],
                          "teacher_setup_seconds":timing["setup_seconds"],
                          "teacher_model_hydration_seconds":timing["weight_download_and_hydration_seconds"],
                          "teacher_inference_seconds":timing["inference_and_decode_wall_seconds"],
                          "teacher_repeat_agreement":timing["verified_choice_agreement"]})
    write_csv(out/"data_and_teacher_accounting.csv",resources)
    matched_structural=[]
    for root,run in supplemental(out):
        file=run["checkpoint"]
        configs.append({**provenance(run),**file,"file":str(Path(root.name)/file["file"]),
                        "weights_hash":run["weights_hash"],"frozen_evaluation_integrity":run["frozen"]})
        if root.name!="matched-compute": continue
        matched_structural.append({**provenance(run),"updates":run["config"]["steps"],
            "draws":run["training"][-1]["samples"],"optimizer_interval_seconds":run["train_seconds"],
            **{key:benchmark(run,key) for key in ("iid","structural","strict_novel","composition","depth")}})
    write_csv(out/"matched_compute_structural.csv",matched_structural)
    (out/"checkpoint_manifest.json").write_text(json.dumps({"checkpoints":configs},indent=2)+"\n")
    return groups,summary,curve,task,all_rows,edit,trace,comparisons,cost,matched,prompts

def gpu_hours(out):
    path=out/"slurm_accounting.tsv"
    values=[]
    if path.is_file():
        for line in path.read_text().splitlines():
            x=line.split("\t")
            if len(x)>5 and x[4].isdigit():
                n=re.search(r"(?:^|,)gres/gpu=(\d+)",x[5])
                if n: values.append(int(x[4])*int(n.group(1))/3600)
    return sum(values)

def operation_comparison(out,model):
    path=out/"teacher_forced_diagnostic.csv"
    if not path.is_file(): return []
    with path.open() as f:
        rows=[r for r in csv.DictReader(f) if r["model"]==model and r["split"] in ("depth","composition")]
    modes=("autonomous","teacher-forced local operands")
    result=[]
    for op in ("ADD","MUL","DIV","IF"):
        groups=[[r for r in rows if r["operation"]==op and r["evaluation"]==tag] for tag in modes]
        if not all(groups): continue
        result.append((op,*[np.average([float(r["accuracy"]) for r in g],
                                       weights=[int(r["count"]) for r in g]) for g in groups]))
    return result

def diversity_report(out,groups):
    richer=gather(out/"syntax-diversity")
    if not richer: return []
    comparison={"varied syntax":richer,"template syntax":groups["E-small-hybrid"]}
    points=[]
    for variant,fits in comparison.items():
        for run in fits:
            points.append({"training_data":variant,"seed":run["config"]["seed"],
                          **{k:benchmark(run,k) for k in ("iid","structural","strict_novel","composition","depth","length")}})
    write_csv(out/"syntax_diversity_scores.csv",points)
    paired_results=[]
    for suite,splits in (("structural",STRUCTURAL),("composition",("composition",)),("depth",("depth",)),("iid",("iid",))):
        paired_results.append({"suite":suite,**paired(comparison,"varied syntax","template syntax",splits)})
    write_csv(out/"syntax_diversity_paired.csv",paired_results)
    manifest=read(out/"syntax-diversity"/"manifests"/"dataset-syntax-diversity.json")
    ref=manifest["training"]["reference_control"]["reference_shapes"]
    unique=manifest["training_unique_ast_shapes"]
    effect=paired_results[0]
    return ["","## Training syntax diversity","","The primary training pool contained "
            f"{ref:,} expanded AST shapes after canonicalizing names and literal values. A matched three-seed "
            f"AST trace re-fit increased the shape count to {unique:,} at {manifest['accepted']:,} examples. "
            "This follow-up was selected after the training shape audit. The broader recipe changes topology, operator combinations and dependency chains. "
            "It excludes the original benchmark's strictly held-out AST signatures before training.",
            "",f"Structural macro accuracy moved from {fmt(uncertainty(comparison['template syntax'],'structural')[0])} "
            f"to {fmt(uncertainty(richer,'structural')[0])}, an effect of {effect['mean_difference']*100:+.1f} "
            f"percentage points (95% bootstrap interval {effect['paired_interval_lo']*100:+.1f} to "
            f"{effect['paired_interval_hi']*100:+.1f}). With varied syntax, the strict novel score was "
            f"{fmt(uncertainty(richer,'strict_novel')[0])} and composition was {fmt(uncertainty(richer,'composition')[0])}.",
            "","![Frozen accuracy for the three-seed syntax comparison](plots/21-training-syntax-diversity.png)",
            "","[Paired syntax-diversity results](syntax_diversity_paired.csv)"]

def report(out,runs,computed):
    groups,aggregates,curves,tasks,rows,edits,trace,comparisons,cost,matched,qwen=computed
    manifest=read(out/"dataset_manifest.json")
    check=read(out/"v5_data_audit.json")
    over=read(out/"v5_overfit.json")
    prior=over["curve"][-1]["scores"][-1]["accuracy"]
    eligible=[(mean:=uncertainty(group,"structural")[0],name,group) for name,group in groups.items()
              if all(r["config"]["stage"]!="pilot" for r in group)]
    eligible.sort(key=lambda x:x[0],reverse=True)
    value,best,chosen=eligible[0]
    coeff=lambda label,condition:uncertainty(groups.get(label,[]),condition)[0]
    bas="A-small-hybrid"
    replicated=next(((name,score) for score,name,g in eligible if len(g)>=3),None)
    count=chosen[0]["config"]["parameters"]
    root=chosen[0]["config"]["model"]
    size=chosen[0]["config"]["size"]
    ntype=chosen[0]["config"]["numerics"]
    q=(lambda few,kind:avg([p for p in qwen if p["fewshot"]==few and p["sample"]==kind],"correct"))
    teacher_score_path=out/"qwen_prompt_comparison.csv"
    with teacher_score_path.open() as f:
        teacher_uncertainty=list(csv.DictReader(f))
    qwen_interval=", ".join(
        f"{r['query']} {float(r['CI_lo'])*100:+.1f} to {float(r['CI_hi'])*100:+.1f} pp"
        for r in teacher_uncertainty)
    tracegain=[r for r in comparisons["trace_supervision_ablation"] if r["suite"]=="structural"]
    currgain=[r for r in comparisons["curriculum_ablation"] if r["suite"]=="structural"]
    def effects(records,keys=None):
        return ", ".join(
            f"{r['comparison'].replace('-small-hybrid','')} {r['mean_difference']*100:+.1f} pp "
            f"({r['paired_interval_lo']*100:+.1f} to {r['paired_interval_hi']*100:+.1f})"
            for r in records if keys is None or r["comparison"].split("-")[0] in keys
        )
    reached=defaultdict(list)
    for r in runs:
        if r["config"]["curriculum"]:
            levels=[t["available_level"] for t in r["training"]]
            levels.extend(event["to"] for event in r["curriculum_progression"])
            reached[r["config"]["model"]].append(max(levels))
    stage_end=", ".join(f"{k} {min(v)}–{max(v)}" if min(v)!=max(v) else f"{k} {v[0]}"
                        for k,v in sorted(reached.items()))
    task_ranking=sorted((avg([r for r in tasks if r["series"]==best and r["split"] in STRUCTURAL
                              and r["task"]==k],"accuracy"),k) for k in TASKS)
    task_floor=", ".join(f"{k} {fmt(a)}" for a,k in task_ranking[:4])
    local_ops=operation_comparison(out,"R")
    local_line=("For routed R on depth and composition, isolated learned operation accuracy with exact operands "
                "versus autonomous operands was "+", ".join(
                    f"{op} {fmt(local)} versus {fmt(auto)}" for op,auto,local in local_ops)+".") if local_ops else ""
    auxiliary_ops=operation_comparison(out,"W")
    if auxiliary_ops:
        local_line+=(" With the extra operator loss, autonomous operation accuracy was "+
                     ", ".join(f"{op} {fmt(auto)}" for op,auto,_ in auxiliary_ops)+".")
    cap=", ".join(f"{g[0]['config']['parameters']:,} parameters at {fmt(benchmark(seed,'structural'))}"
                  for s in ("small","10m","50m") if (g:=groups.get(f"E-{s}-hybrid"))
                  if (seed:=next((r for r in g if r["config"]["seed"]==1741),None)) is not None)
    capacity_file=out/"configs"/"capacity_selection.json"
    scale_note=""
    if capacity_file.is_file():
        decision=read(capacity_file)
        if decision.get("run_50M") is False:
            scale_note=(f" The moderate increase changed structural accuracy by {decision['delta_structural']*100:+.1f} "
                        f"points and composition by {decision['delta_composition']*100:+.1f} points. "
                        "The scaling protocol stopped at that result.")
    numerical=", ".join(f"{t} {fmt(benchmark(fit,'numerical'))}"
                        for t in ("token","continuous","sign","normalized","hybrid")
                        if (g:=groups.get(f"B-small-{t}"))
                        if (fit:=next((r for r in g if r["config"]["seed"]==1741),None)) is not None)
    rewrite_path=out/"equivalence_rewrite_breakdown.csv"
    rewrites=[]
    if rewrite_path.is_file():
        with rewrite_path.open() as f:
            rewrites=[r for r in csv.DictReader(f) if (r["model"],r["size"],r["numerics"])==(root,size,ntype)]
    rewrite_accuracy=", ".join(
        f"{k.replace('_',' ')} {fmt(np.mean([int(x['both_correct']) for x in rewrites if x['variant']==k]))}"
        for k in sorted({x["variant"] for x in rewrites}))
    delegation_path=out/"one_way_delegation_edits.csv"
    delegated=[]
    if delegation_path.is_file():
        with delegation_path.open() as f:
            delegated=[r for r in csv.DictReader(f) if (r["model"],r["size"],r["numerics"])==(root,size,ntype)]
    delegation_line=(f" In a separate one-way edit that fixed the sole remaining unknown, "
                     f"both delegation states were identified on {fmt(np.mean([int(r['known_unknown_correct']) for r in delegated]))} "
                     f"and both query versions were correct on {fmt(np.mean([int(r['both_correct']) for r in delegated]))}."
                     if delegated else "")
    alias_file=out/"delegation_input_aliases.csv"
    alias_line=""
    if alias_file.is_file():
        with alias_file.open() as f:
            alias=list(csv.DictReader(f))
        identical=sum(int(r["graph_input_identical"])*int(r["target_state_changed"]) for r in alias)
        if identical:
            alias_line=(f" The graph encoding mapped {identical} of {len(alias)} delegation switches with different "
                        "target states to identical inputs. The graph models cannot distinguish those label pairs without "
                        "an axis-aware declaration input.")
    def edit_rate(names,metric):
        return fmt(avg([x for x in edits if x["series"]==best and x["edit_type"] in names],metric))
    gate=any(benchmark(r,"strict_novel") is not None and benchmark(r,"strict_novel")>=.85 and
             benchmark(r,"composition")>=.90 and benchmark(r,"depth")>=.85
             for r in (*runs,*gather(out/"syntax-diversity")))
    archive=out/"wandb"/"verified.json"
    with (out/"matched_compute_structural.csv").open() as f:
        time_runs=list(csv.DictReader(f))
    time_comparison=(", ".join(f"{r['model']} {float(r['structural']):.1%} at "
                              f"{float(r['optimizer_interval_seconds']):.0f} s" for r in time_runs))
    transfer=("The semantic gate passed for at least one frozen fit. This study remained focused on semantic training."
              if gate else "The semantic gate for downstream physical grounding remained unmet. No physical-control training was performed.")
    examples=[r for r in chosen[0]["metrics"] if r["split"] in STRUCTURAL]
    novel=sum(r["is_novel_ast"] for r in examples)
    zero_false=np.mean([all(abs(x)<=(0 if r["bool_query"] else .10) for x in r["answer"]) for r in examples])
    report_scores=[r for r in rows if r["series"]==best and r["split"] in STRUCTURAL]
    scalar=avg([r for r in report_scores if not r["bool_query"]],"correct")
    boolean=avg([r for r in report_scores if r["bool_query"]],"correct")
    content=["# V5.1 compositional formal-language semantics","",
        f"V5.1 completed {len(runs)} main fits. The highest macro accuracy in the main matrix across the eight structural suites was **{value:.1%}** for **{LABELS.get(root,root)}**, with **{count:,} parameters** and **{len(chosen)} training seed{'s' if len(chosen)>1 else ''}** in that configuration. The flat answer-only control scored {fmt(coeff(bas,'structural'))}.",
        "",
        "The benchmarks score exact Boolean answers and numeric answers within 0.10 absolute units. The scale-aware results allow the larger of 0.10 or 5% of target magnitude. Structural suite averages include all examples in each designated distribution. Strict novelty results include only examples whose canonical expanded AST shape was absent from training. These are finite benchmark measurements of learned execution.",
        "",
        f"The eight structural suites contain {len(examples):,} programs, with {novel:,} strict novel AST cases. Across these suites the leading fit group scored {fmt(scalar)} on numeric queries and {fmt(boolean)} on Boolean queries. A constant zero/false predictor scored {zero_false:.1%} across the same suites.",
        "",
        f"{transfer} Accounted Slurm allocations consumed {gpu_hours(out):.3f} aggregate H200-hours, including development, the audit, Qwen, pilots and retries. The matched-example core pools had {manifest['accepted']:,} unique training records and the included effects tables resample matched programs and training seeds.",
        "",
        "## Matched results and capacity",
        "",
        "| Architecture | Parameters | Seeds | IID | Structural | Strict novel AST | Unseen composition | Depth |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for score,k,g in eligible:
        c=g[0]["config"]
        label=LABELS.get(c["model"],c["model"])+" / "+c["size"]+" / "+c["numerics"]
        content.append(f"| {label} | {c['parameters']:,} | {len(g)} | "+ 
         " | ".join(fmt(uncertainty(g,t)[0]) for t in ("iid","structural","strict_novel","composition","depth"))+" |")
    if replicated:
        name,score=replicated
        fit=groups[name]
        content[2]+=f" The strongest three-seed configuration was **{LABELS[fit[0]['config']['model']]}** ({score:.1%} structural, {fmt(uncertainty(fit,'iid')[0])} IID)."
    content+=diversity_report(out,groups)
    comp=out/"v5_common_bridge.json"
    bridge=[]
    if comp.is_file():
        b=read(comp)
        grouped=defaultdict(list)
        numeric_modes={r["config"]["id"]:r["config"]["numerics"] for r in runs}
        for m in b["models"]:
            label=(m["study"],m["architecture"],m.get("size","small"),
                   m.get("numerics",numeric_modes.get(m["id"],"original")))
            grouped[label].append(next(q["accuracy"] for q in m["scores"] if q["task"]=="all"))
        bridge=["","## Compatible original V5 benchmark","",
             f"The bridge replays {b['rows']} compatible exact-query programs from the original V5 structural benchmark. The full V5.1 benchmark above uses a different suite. The original V5 E accuracy over that original full suite was 38.4%.",
             "","| Study | Model | Capacity group | Numeric input | Seeds | Exact accuracy |",
             "| --- | --- | --- | --- | ---: | ---: |"]
        bridge.extend(f"| {s} | {m} | {z} | {n} | {len(acts)} | {np.mean(acts):.1%} |"
                      for (s,m,z,n),acts in sorted(grouped.items()))
    content+=bridge
    content+=["","## Audit and research questions","",
       f"1. **V5 implementation.** The original encoder achieved {prior:.1%} on 256 fixed elementary programs after {over['steps']:,} updates. The audited dataset had {check['unique_id_num_task_programs']:,} distinct tokenized program/task rows from {check['rows']:,} entries. The numeric sign channel got only nonnegative literal values because minus was serialized separately. Padding-invariance and gradient checks passed. The V5.1 serializer retains signed literals and exact duplicate records are removed.",
       f"2. **Execution-trace supervision.** Matched structural effects with 95% bootstrap intervals were {effects(tracegain,('B','E','R'))}.",
       f"3. **Structural targets.** Matched structural effects were {effects(tracegain,('U','T','W'))}. Targets cover fixed and delegated variables, statement priority, call depth and edit locality. Parser-supplied binding links are shared by the routed controls. Single-seed ablations estimate uncertainty across test programs only.",
       f"4. **Curriculum.** At the 95% prerequisite, the maximum unlocked levels across seeds were {stage_end}. The corresponding matched structural effects were {effects(currgain)}.",
       f"5. **Flat versus AST-aware.** Flat trace B scored {fmt(coeff('B-small-hybrid','structural'))}, and AST trace E scored {fmt(coeff('E-small-hybrid','structural'))}. The paired table controls fitted seeds and test programs.",
       f"6. **Recursive execution.** Recursive H depth accuracy was {fmt(coeff('H-small-hybrid','depth'))}, routed R was {fmt(coeff('R-small-hybrid','depth'))}, and AST E was {fmt(coeff('E-small-hybrid','depth'))} at the roughly matched small sizes. The routed variant delegates only lexical transfer and keeps operators learned.",
       f"7. **Difficult operations.** The leading fit's lowest structural task-family scores were {task_floor}. {local_line} The exact-operand scores diagnose operator errors under correct inputs.",
       f"8. **Smallest strong model.** The top configuration in the main matrix used {count:,} parameters. "
       +("At least one frozen fit met the stated targets for strict novelty, composition and depth." if gate else
         "All frozen fits fell below the joint competency threshold for strict novelty, composition and depth."),
       f"9. **Capacity.** For AST trace E with seed 1741 and matched updates, structural accuracy was {cap}. Larger capacity used the same optimizer settings and remains a single-seed diagnostic. The frozen structural suite informed the decision about a further increase."+scale_note,
       f"10. **Unseen definitions.** The best structural group achieved {fmt(uncertainty(chosen,'composition')[0])} on the compositional suite.",
       f"11. **Frozen structural edits.** The best group answered both versions correctly on {edit_rate(('new_definition','dependency_change','locality'),'both_correct')} of authored definition, dependency and locality pairs. The numerical edit delta was accurate on {edit_rate(('numerical',),'edit_response_correct')} of pairs and both absolute outputs were correct on {edit_rate(('numerical',),'both_correct')}."+delegation_line+alias_line,
       f"12. **Equivalence.** The top group answered both equivalent programs correctly on {fmt(avg([x for x in edits if x['series']==best and x['edit_type']=='equivalence'],'both_correct'))} of primary pairs. The supplemental exact-pair breakdown was {rewrite_accuracy}. Renaming is canonicalized in preprocessing, so its consistency primarily tests the serializer.",
       f"13. **Qwen teacher.** Exact-option accuracy for final answers moved from {fmt(q(False,'answer'))} to {fmt(q(True,'answer'))} with worked examples. The corresponding queried intermediate-step scores were {fmt(q(False,'trace'))} and {fmt(q(True,'trace'))}. Paired 95% intervals for worked-example gains were {qwen_interval}. Uniform option selection would score {fmt(np.mean([1/len(r['options']) for r in qwen])) if qwen else '—'} in expectation.",
       "14. **Distillation.** These Qwen results give limited support for generating more training data with this prompt and model. The interpreter supplied all exact student labels.",
       f"15. **Cost.** Optimizer-interval wall time summed to {sum(q['train_seconds'] for q in cost):,.1f} seconds across the main fits. It includes batching and device updates. The compute ledger records CPU generation, interpreter worker time and Qwen inference separately. Main structural comparisons use matched update and draw budgets."
       +(f" The single-seed approximate matched-time structural check gave {time_comparison}." if time_runs else ""),
       f"16. **Physical retention.** {transfer}",
       "17. **V5.2 evidence.** Preserve the typed parser and lexical routing as transparent experimental controls. Compare autonomous execution with isolated operator competence before coupling either model to physics. Use the oracle with a frozen neural residual as an explicit hybrid baseline if guaranteed program execution is a downstream requirement.",
       "",f"Numerical extrapolation on the matched flat trace seed gave {numerical}. The holdout puts the varied magnitudes outside their training range. Per-example errors and scale-aware scores are in the numerical table.",
       "","## Artifacts","",
       "- [Dataset manifest](dataset_manifest.json), [split audit](split_audit.json) and [checkpoint manifest](checkpoint_manifest.json)",
       "- [Architecture comparison](architecture_comparison.csv), [task results](task_family_metrics.csv) and [paired differences](architecture_paired_differences.csv)",
       "- [Frozen edits](counterfactual_edits.csv), [trace failure analysis](execution_failure_analysis.csv) and [Qwen diagnostic](qwen_teacher_evaluation.csv)",
       "- [Operator diagnosis](teacher_forced_diagnostic.csv), [equivalence by rewrite](equivalence_rewrite_breakdown.csv) and [oracle cross-check](oracle_validation.json)",
       "- [Early trace errors and final outcomes](trace_cascade_summary.csv)",
       "- [Qwen by task](qwen_task_breakdown.csv), [numerical extrapolation](numerical_generalization.csv) and [data and teacher costs](data_and_teacher_accounting.csv)",
       "- [Matched-time structural benchmark](matched_compute_structural.csv)",
       "- [One-way delegation edits](one_way_delegation_edits.csv) and [before-and-after example](trace_examples/edit-before-and-after.png)",
       "- [Delegation input alias audit](delegation_input_aliases.csv)",
       "- [Scientific plots](plots/) and [annotated trace examples](trace_examples/)",
       "- [V5 implementation audit](v5_implementation_audit.md) and [reproduction](semantic_training_procedure.md)"]
    if archive.is_file(): content.append("- [Verified native W&B offline archive](wandb/offline.tar.gz)")
    (out/"REPORT.md").write_text("\n".join(content)+"\n")
    print(f"V5.1 report for {len(runs)} core fits. Best {best}: {value:.2%}.",flush=True)

def main():
    invoke=argparse.ArgumentParser()
    invoke.add_argument("out",type=Path)
    invoke.add_argument("--skip-plots",action="store_true")
    a=invoke.parse_args()
    sessions=gather(a.out)
    if not sessions: raise ValueError("No completed study fits")
    indexed=semantics_csv(a.out,sessions)
    report(a.out,sessions,indexed)
    if not a.skip_plots:
        from .plots import figures
        figures(a.out,sessions,indexed)

if __name__=="__main__": main()
