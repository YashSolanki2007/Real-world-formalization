"""Episode-level results, paired physical-scene bootstrap, and the V6 report."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np

from .data import RESULT

NAMES={"A":"Numerical relations","B":"Raw formal structure","C":"Executed final values + errors",
       "D":"Compiled semantics + sensitivities","E":"Complete execution trace",
       "Y":"Sensitivity interface without dependency flags","Z":"Evaluated final values without signed error",
       "F":"Interleaved refinement","G":"Learned-model formal MPC","H":"Matched-capacity deeper direct",
       "expert":"Privileged expert portfolio","geometric":"Geometric pushing","contact":"Contact-aware classical",
       "gradient":"Direct objective gradient","analytical":"Analytical contact MPC","random":"Random neural weights"}
CORE="ACD"
MAIN=("familiar","structural","structural_edit","numerical_edit","dependency_edit","novel_temporal")


def read(file):
    return json.loads(file.read_text())

def write_csv(file,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with file.open("w",newline="") as ar:
        if not columns:return
        output=csv.DictWriter(ar,columns);output.writeheader();output.writerows(rows)

def mean(rows,key):
    chosen=[z[key] for z in rows if z.get(key) is not None]
    return float(np.mean(chosen)) if chosen else None

def pct(n):return "—" if n is None else f"{n:.1%}"

def case(r):
    return (r["suite"],r["family"],r["physics"],r["scene"])

def paired(left,right):
    l={(r["seed"],case(r)):r["success"] for r in left}
    r={(r["seed"],case(r)):r["success"] for r in right}
    both=l.keys()&r.keys()
    by=defaultdict(lambda:defaultdict(list))
    for seed,trial in both: by[seed][trial[-1]].append(l[(seed,trial)]-r[(seed,trial)])
    if not by:return None
    ids=set.intersection(*(set(x) for x in by.values()))
    mat=np.array([[np.mean(by[s][k]) for k in sorted(ids)] for s in sorted(by)])
    ns,ni=mat.shape
    rng=np.random.default_rng(288942)
    sample=mat[rng.integers(ns,size=(3500,ns,1)),rng.integers(ni,size=(3500,1,ni))].mean((1,2))
    low,high=np.quantile(sample,[.025,.975])
    return {"shared_seeds":ns,"scene_clusters":ni,"paired_difference":float(mat.mean()),
            "lower_95":float(low),"upper_95":float(high),"differences_by_seed":mat.mean(1).tolist()}


def analysis(out):
    sources=[read(p) for p in sorted((out/"evaluation").glob("full-*.json")) if not p.stem.startswith("completion")]
    if not sources: raise ValueError("Frozen evaluations missing")
    raw=[v for f in sources for v in f["rows"]]
    e={case(x):x["success"] for x in raw if x["architecture"]=="expert" and x["mode"]=="normal"}
    rows=[{**r,"expert_confirmed_feasible":e.get(case(r))} for r in raw]
    normal=[r for r in rows if r["mode"]=="normal"]
    by=defaultdict(list)
    for r in normal: 
        if r["suite"]=="axis_swap": name=f"axis_{r['family']}"
        else:name=r["suite"]
        by[r["architecture"],name].append(r)
    summary=[]
    per_seed=[]
    for (k,s),pool in sorted(by.items()):
        sets=[]
        for seed in sorted({a["seed"] for a in pool}):
            subset=[v for v in pool if v["seed"]==seed]
            x={"architecture":k,"suite":s,"seed":seed,"episodes":len(subset),"success":mean(subset,"success"),
               "feasibility_conditioned_success":mean([r for r in subset if r["expert_confirmed_feasible"]],"success"),
               "post_edit_success":mean(subset,"post_edit_success"),"terminal_violation":mean(subset,"terminal_violation"),
               "violation_seconds":mean(subset,"violation_seconds"),"position_error":mean(subset,"terminal_position_error")}
            per_seed.append(x);sets.append(x)
        vals=[r["success"] for r in sets]
        summary.append({"architecture":k,"suite":s,"independent_training_seeds":len(sets) if sets[0]["seed"] else 0,
                        "mean_success":float(np.mean(vals)),"sd_training_seeds":float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                        "mean_feasibility_conditioned_success":mean(sets,"feasibility_conditioned_success"),
                        "pooled_episodes":len(pool),"per_seed":vals})
    paired_rows=[]
    for a,b in (("D","A"),("D","C"),("D","B"),("D","E"),("D","Z"),("D","Y"),("F","H")):
        for suite in MAIN:
            z=paired(by[a,suite],by[b,suite])
            if z:paired_rows.append({"contrast":f"{a} minus {b}","suite":suite,**z})
    interventions=defaultdict(list)
    for r in rows:interventions[r["architecture"],r["suite"],r["mode"]].append(r)
    causal=[]
    for (arch,suite,mode),group in sorted(interventions.items()):
        if mode=="normal":continue
        z=paired(interventions[arch,suite,"normal"],group)
        causal.append({"architecture":arch,"suite":suite,"intervention":mode,"episodes":len(group),
                       "success":mean(group,"success"),**(z or {})})
    for n,suites in {
        "familiar_tasks":("familiar",),"structural_generalization":("structural","novel_temporal"),
        "numerical_edits":("numerical_edit",),"structural_edits":("structural_edit","dependency_edit","preference_edit"),
        "dynamic_delegation":("axis_swap",),"physics_robustness":("robustness",)
        }.items():
        write_csv(out/f"{n}.csv",[r for r in normal if r["suite"] in suites])
    write_csv(out/"physical_metrics.csv",rows)
    write_csv(out/"per_seed.csv",per_seed)
    write_csv(out/"success_by_suite.csv",summary)
    write_csv(out/"paired_differences.csv",paired_rows)
    write_csv(out/"sensitivity_ablation.csv",[r for r in rows if (r["architecture"] in ("A","C","D","Y")
         and r["mode"] in ("normal","no_gradient","bad_gradient"))])
    write_csv(out/"semantic_representation_ablation.csv",[r for r in normal if r["architecture"] in "ABCDEYZ"])
    write_csv(out/"neural_necessity_ablation.csv",[r for r in rows if
        (r["architecture"] in ("expert","geometric","contact","gradient","analytical","random","D")
        and r["mode"] in ("normal","no_history","no_interactions"))])
    write_csv(out/"blueprint_necessity_ablation.csv",[r for r in rows if r["architecture"]=="D" and
            r["mode"] not in ("no_history","no_interactions")])
    write_csv(out/"causal_effects.csv",causal)
    equiv=[r for f in sources for r in f["equivalence"]]
    write_csv(out/"equivalence_tests.csv",equiv)
    refinement=[r for r in rows if r["architecture"] in ("F","G","H")]
    write_csv(out/"interleaved_refinement.csv",refinement if refinement else
              [{"status":"not run","reason":"preregistered refinement gate unmet"}])
    refinement_rows=[]
    for (arch,suite,mode),group in sorted(interventions.items()):
        if arch!="F":continue
        refinement_rows.append({"suite":suite,"mode":mode,"n":len(group),**{metric:mean(group,metric)
             for metric in ("success","one_step_position_mae","one_step_velocity_mae","one_step_rotation_mae",
                            "predicted_objective_improvement","actual_objective_improvement","objective_improvement_mae")}})
    if refinement_rows:write_csv(out/"interleaved_summary.csv",refinement_rows)
    latency=[{"architecture":x["config"]["architecture"],"model":x["controller"],**x["latency"]}
             for x in sources if x["latency"]]
    write_csv(out/"inference_latency.csv",latency)
    runs=[read(p) for p in sorted((out/"runs").glob("*.json"))]
    pilot_runs=[read(p) for p in sorted((out/"pilot"/"runs").glob("*.json"))]
    optional=[(p.parents[1].relative_to(out),read(p)) for p in sorted((out/"efficiency").glob("*/runs/*.json"))]
    all_training=[*pilot_runs,*runs,*(v for _,v in optional)]
    write_csv(out/"training_metrics.csv",[{**r["config"],**t} for r in all_training for t in r["history"]])
    artifacts=[]
    for path,r in [*((Path("."),r) for r in runs),*((Path("pilot"),r) for r in pilot_runs),*optional]:
        artifacts.append({**r["checkpoint"],"file":str(path/r["checkpoint"]["file"]),"weight_hash":r["weight_hash"],
                          "config":r["config"]})
    (out/"checkpoint_manifest.json").write_text(json.dumps({"checkpoints":artifacts},indent=2)+"\n")
    cost=[]
    table=out/"slurm_accounting.tsv"
    if table.exists():
        for line in table.read_text().splitlines():
            job,name,state,seconds,tres,*_=line.split("\t")
            n=re.search(r"(?:^|,)gres/gpu=(\d+)",tres)
            if seconds.isdigit():
                cost.append({"scope":"GPU allocation","job":job,"name":name,"state":state,
                    "wall_seconds":int(seconds),"h200_hours":int(seconds)*int(n.group(1))/3600 if n else 0.})
    cost.extend({"scope":"training intervals","job":r["config"]["job"],"name":r["config"]["id"],
                 "wall_seconds":r["history"][-1]["optimizer_interval_seconds"],
                 "draws":r["history"][-1]["draws"],"unique_indices":r["history"][-1]["unique_transition_indices_seen"]}
                for r in all_training)
    cost.extend({"scope":"real simulator and evaluation","name":r["controller"],**r["accounting"]} for r in sources)
    for cohort,p in (("pilot",out),("main",out/"main_data")):
        data=read(p/"dataset_manifest.json")
        cost.append({"scope":"CPU generation, simulation, compilation and serialization","name":cohort,
                     "wall_seconds":data["cpu_wall_seconds"]})
        for s,g in data["splits"].items():
            cost.extend({"scope":"CPU expert generation","name":f"{cohort}/{s}/{q['family']}",
                "wall_seconds":q["cpu_wall_seconds"],"simulator_steps":q["simulator_transitions"],
                "attempts":q["attempts"],"accepted":q["accepted"]} for q in g["accounts"])
    cost.append({"scope":"compiler validation","wall_seconds":read(out/"compiler_audit.json")["elapsed"]})
    write_csv(out/"compute_accounting.csv",cost)
    scaling=read(out/"efficiency-selection.json") if (out/"efficiency-selection.json").exists() else {}
    more=[]
    for p in sorted((out/"efficiency").glob("*/evaluation/full-*.json")):
        x=read(p)
        row=x["config"]
        more.extend({"suite":s,"model":x["controller"],"parameters":row["parameters"],"transitions":104*row["available_trajectories"],
                     "seed":row["seed"],"success":mean([r for r in x["rows"] if r["suite"]==s],"success")}
                   for s in ("familiar","structural"))
    for title in ("capacity_scaling","sample_efficiency"):
        filt=[r for r in more if ("w40" in r["model"])==(title=="capacity_scaling")]
        write_csv(out/f"{title}.csv",filt or [{"status":"not run","reason":scaling.get("reason","gated experiment did not qualify")}])
    return rows,summary,per_seed,paired_rows,causal,runs,latency,cost,equiv,refinement_rows


def report(out,computed):
    rows,summary,per_seed,paired_rows,causal,runs,latency,cost,eqs,refinement=computed
    N={(r["architecture"],r["suite"]):r for r in summary}
    s=lambda a,k:N.get((a,k),{}).get("mean_success")
    ds=read(out/"main_data"/"dataset_manifest.json")["splits"]["train"]
    audit=read(out/"compiler_audit.json")
    gate=read(out/"expert-gate.json")
    choices=read(out/"selection.json")
    scale=read(out/"efficiency-selection.json") if (out/"efficiency-selection.json").exists() else {}
    gpu=sum(q.get("h200_hours",0) for q in cost)
    sizes={r["config"]["architecture"]:r["config"]["parameters"] for r in runs}
    def effect(a,b,k):
        v=next((r for r in paired_rows if r["contrast"]==f"{a} minus {b}" and r["suite"]==k),None)
        return "—" if not v else f"{v['paired_difference']*100:+.1f} pp ({v['lower_95']*100:+.1f} to {v['upper_95']*100:+.1f})"
    fmean=lambda axis:mean([r for r in latency if r["architecture"]=="D"],axis)
    robust=lambda label:mean([r for r in rows if r["architecture"]=="D" and r["suite"]=="robustness"
                    and r["physics"]==label and r["mode"]=="normal"],"success")
    content=["# V6 · Active formal blueprints for robotic manipulation","",
        f"The three-seed compiled policy achieved **{pct(s('D','familiar'))} on familiar manipulation** "
        f"and **{pct(s('D','structural'))} on held-out mathematical expressions**. The information-matched numerical "
        f"controller scored {pct(s('A','familiar'))} and {pct(s('A','structural'))}. The contact-aware classical "
        f"controller scored {pct(s('contact','familiar'))} and {pct(s('contact','structural'))}.","",
        f"The main dataset contains {ds['accepted_trajectories']:,} successful demonstrations, "
        f"{ds['transitions']:,} transitions and {ds['unique_physical_states_and_actions']:,} unique state/action pairs. "
        f"Any contact occurred in {ds['contact_fraction']:.1%} of training steps and object-object contact in "
        f"{ds['object_object_contact_fraction']:.1%}. "
        f"The fitted study consumed {gpu:.3f} aggregate H200-hours, including pilot and optional fits recorded in Slurm.","",
        f"The pretraining compiler gate matched {audit['independent_v52_oracle_values']:,} independent values and "
        f"{audit['finite_difference_components']:,} finite-difference components. The largest derivative discrepancy "
        f"was {audit['max_gradient_discrepancy']:.2g}. The familiar expert gate ranged from "
        f"{min(gate['family_success'].values()):.1%} to {max(gate['family_success'].values()):.1%} by task. "
        "Expert failures remain in the episode ledger.","",
        "## Frozen closed-loop success","",
        "Every phase must satisfy all mandatory clauses in at least seven of its last eight observations. Temporal "
        "safety failures are persistent within each phase. The same physical scenes, disturbances and blueprints "
        "serve each controller. These percentages include the full task sets.","",
        "| Controller | Neural parameters | Familiar | Held-out expressions | Structural edits | Numerical edits | Feasible axis swap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in "ACDBEZYFHG":
        if a not in sizes and a!="G":continue
        if s(a,"familiar") is None:continue
        size=sizes.get(a,next((r["parameters"] for r in rows if r["architecture"]==a),0))
        content.append(f"| {NAMES[a]} | {size:,} | "+" | ".join(pct(s(a,k)) for k in
                           ("familiar","structural","structural_edit","numerical_edit","axis_feasible"))+" |")
    for a in ("random","geometric","contact","gradient","analytical","expert"):
        if s(a,"familiar") is not None:
            size=next(r["parameters"] for r in rows if r["architecture"]==a)
            content.append(f"| {NAMES[a]} | {size:,} | "+" | ".join(pct(s(a,k)) for k in
                           ("familiar","structural","structural_edit","numerical_edit","axis_feasible"))+" |")
    content+=["","A, C and D use three independent training seeds. B, E, Y, Z, F and H are single-seed diagnostics. "
              "G shares F's learned forecast and D action proposal. Bootstrap intervals resample paired physical "
              "scene clusters and training seeds.","",
              "| Paired effect | Familiar | Held-out expressions | Structural edits |",
              "| --- | ---: | ---: | ---: |"]
    for a,b in (("D","A"),("D","C"),("D","B"),("D","E"),("D","Y"),("D","Z"),("F","H")):
        if effect(a,b,"familiar")=="—":continue
        content.append(f"| {a} minus {b} | "+" | ".join(effect(a,b,k) for k in ("familiar","structural","structural_edit"))+" |")
    arm=[r for r in rows if r["architecture"]=="D" and r["suite"]=="axis_swap" and r["mode"]=="normal"]
    modes=[r for r in causal if r["architecture"]=="D" and r["suite"]=="structural" and r["intervention"] in
           ("missing","incorrect","bad_gradient","no_gradient","swapped_dependencies")]
    shows=", ".join(f"{r['intervention'].replace('_',' ')} {pct(r['success'])}" for r in modes)
    f_modes={r["mode"]:r for r in refinement if r["suite"]=="structural_edit"}
    random_result=s("random","familiar")
    content+=["","## Research questions","",
       f"1. **Contact-rich direct execution.** The compact D policy has {sizes.get('D',0):,} parameters and scores {pct(s('D','familiar'))} on familiar tasks. The pilot scored {pct(choices['pilot']['D']['pooled'])} and triggered the matched larger-data replication.",
       f"2. **New mathematical objectives.** Frozen D scores {pct(s('D','structural'))} across midpoint, weighted position, formation, alignment and conditional specifications. The new three-event ordering suite scores {pct(s('D','novel_temporal'))}.",
       f"3. **Sensitivity information.** D minus C on held-out expressions is {effect('D','C','structural')}. The frozen intervention rates are {shows}.",
       f"4. **Compact records and complete traces.** At the common diagnostic seed, D minus E on held-out expressions is {effect('D','E','structural')}. E has {sizes.get('E',0):,} parameters. Matched-capacity Y removes dependency flags and Z removes signed errors and violation features.",
       f"5. **Neural contribution.** Random weights score {pct(random_result)} on familiar scenes. Contact-aware classical control scores {pct(s('contact','familiar'))} and direct goal-gradient control scores {pct(s('gradient','familiar'))}. The interaction and history ablations share the learned weights and physical scenes.",
       f"6. **Blueprint contribution.** The matched relational baseline A receives the same numerical fields, sensitivities and object associations. D minus A on new expressions is {effect('D','A','structural')}. Values corrupted in the network input leave the executable scoring program unchanged.",
       f"7. **Frozen edits.** D achieves {pct(s('D','structural_edit'))} on the midpoint-to-weighted edit and {pct(s('D','dependency_edit'))} on the object-dependency swap. Recorded values, thresholds, settling, overshoot and unaffected-object motion are in the edit tables.",
       f"8. **Dynamic delegation.** Feasible-axis episodes score {pct(s('D','axis_feasible'))}; deliberately misaligned restrictions score {pct(s('D','axis_infeasible'))}. "
       +(f"Raw fixed-axis MAE is {mean(arm,'raw_fixed_error'):.4f} and executable assignment MAE is {mean(arm,'enforced_fixed_error'):.2g} in command units. Enforcement is deterministic." if arm else ""),
       f"9. **Unknown physics.** D scores {pct(robust('unfamiliar'))} under unfamiliar physical properties, {pct(robust('disturbance'))} with impulses, {pct(robust('noise'))} with observation noise, and {pct(robust('motor_noise'))} with imperfect motor execution.",
       ("10. **Interleaving.** On frozen structural edits, initial-only success was "
        +pct(f_modes.get("initial",{}).get("success"))+", current-only "+
        pct(f_modes.get("current",{}).get("success"))+", predicted physical state only "+
        pct(f_modes.get("physical_only",{}).get("success"))+", with a re-executed forecast "+
        pct(f_modes.get("normal",{}).get("success"))+", and with a shuffled forecast "+
        pct(f_modes.get("shuffled_forecast",{}).get("success"))+". These are single-seed results." if f_modes else
        "10. **Interleaving.** The competence gate was unmet. No forecast-specific effect was measured."),
       f"11. **Capacity.** {scale.get('reason','Compare measured parameter counts and equal-update primary fits.')} "
       "The matched comparisons use the same pool and optimization budget within each architecture comparison.",
       "12. **Demonstration efficiency.** Nested data experiments follow the preregistered competence threshold. The report makes a sample-efficiency claim only if a smaller training pool reaches the same measured threshold.",
       (f"13. **Latency.** D uses {fmean('total_ms'):.3f} ms per single control forward on the local CPU, "
        f"including {fmean('execution_ms'):.3f} ms for dynamic execution. The simulator has an 80 ms control step."
        if fmean("total_ms") is not None else "13. **Latency.** See the standalone CPU timing ledger."),
       "14. **Transfer.** Contact geometry, frozen mathematical edits and the ablations establish capabilities for the two-dimensional system. "
       "The measured manipulation failures, uncertainty under physics changes and classical reference results govern the next transfer decision.",
       "","## Artifacts","",
       "- [Paired comparisons](paired_differences.csv), [per-seed results](per_seed.csv), [all physical episodes](physical_metrics.csv) and [compute accounting](compute_accounting.csv)",
       "- [Compiler audit](compiler_audit.md), [environment](environment_spec.md), [semantic interface](semantic_interface_spec.md) and [reproduction commands](reproduce.md)",
       "- [Main dataset manifest](main_data/dataset_manifest.json), [checkpoints](checkpoint_manifest.json), [figures](plots/) and [simulator videos](media/)"]
    if (out/"wandb"/"verified.json").exists():content.append("- [Verified W&B offline archive](wandb/offline.tar.gz)")
    (out/"REPORT.md").write_text("\n".join(content)+"\n")


def main():
    p=argparse.ArgumentParser();p.add_argument("out",type=Path,nargs="?",default=RESULT)
    p.add_argument("--skip-plots",action="store_true")
    a=p.parse_args()
    measured=analysis(a.out)
    report(a.out,measured)
    if not a.skip_plots:
        from .plots import figures
        figures(a.out,measured)
    print("V6 metrics and report written.",flush=True)
if __name__=="__main__":main()
