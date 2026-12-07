"""Build the V2 comparative report and CSVs from completed evaluations."""
import argparse
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
from statistics import mean,stdev

import numpy as np

NOISE=(0.,.1,.2,.3,.4)
CORE_NAMES=("uniform","E_lightweight","A_compact","B_natural","C_formal","D_action_kl","X_abstract_kl",
            "R_reduced_imitation","F_goal","G_constraints","H_process_only","H_process_constraints",
            "I_process_action_kl","X_process_abstract_kl","uniform_learned_dynamics","J_privileged_oracle")
LABELS={"uniform":"Uniform actions","E_lightweight":"Formal only, no dynamics","A_compact":"A · Compact goals",
        "B_natural":"B · Natural language","C_formal":"C · Formal policy","D_action_kl":"D · Action KL",
        "X_abstract_kl":"Abstract KL policy","R_reduced_imitation":"Reduced imitation + KL",
        "F_goal":"F · Learned dynamics + goal","G_constraints":"G · Learned dynamics + constraints",
        "H_process_only":"Process, no invariants","H_process_constraints":"H · Process + invariants",
        "I_process_action_kl":"I · Process + action KL","X_process_abstract_kl":"Process + abstract KL",
        "uniform_learned_dynamics":"Uniform prior + learned dynamics",
        "J_privileged_oracle":"J · Privileged BFS oracle"}


def read(folder):
    configuration=json.loads((folder/"checkpoint_manifest.json").read_text())
    completion=json.loads((folder/"evaluation_complete.json").read_text())
    results=[]
    for seed in completion["seeds"]:
        with gzip.open(folder/f"evaluation-{seed}.json.gz","rt") as stream:
            results.append(json.load(stream))
    return configuration,completion,results


def avg(values):
    filtered=[x for x in values if x is not None and np.isfinite(x)]
    return float(mean(filtered)) if filtered else None


def paired_ci(rows):
    if not rows:
        return [None,None,None]
    d=np.mean(np.array(rows,dtype=float),axis=0)
    draws=np.random.default_rng(9351).integers(0,len(d),size=(3000,len(d)))
    lower,upper=np.quantile(d[draws].mean(axis=1),(.025,.975))
    return [float(d.mean()),float(lower),float(upper)]


def summarize(groups,metric="success",case_key=None):
    if not groups:
        return {}
    statistics=groups[0]["statistics"]
    result={k:avg(g["statistics"].get(k) for g in groups) for k in statistics}
    result["seeds"]=len(groups)
    relative=[g["statistics"][metric] for g in groups]
    result["seed_sd"]=stdev(relative) if len(relative)>1 else None
    if case_key is None: case_key=metric
    if case_key in groups[0].get("cases",[{}])[0]:
        low_high=paired_ci([[c[case_key] for c in r["cases"]] for r in groups])
        result["ci_lower"],result["ci_upper"]=low_high[1:]
    return result


def group_primary(runs):
    aggregate=defaultdict(list)
    for run in runs:
        for obj in run["primary"]:
            suffix=(obj["mode"]["strength"],) if obj["suite"]=="guidance_sweep" else ()
            key=(obj["suite"],obj["physics"],obj["noise"],obj["mode"]["name"],*suffix)
            aggregate[key].append(obj)
    return aggregate


def effects(runs):
    output=[]
    for split in ("iid","composition"):
        for noise in NOISE:
            per=defaultdict(list)
            seed_gains=[]
            for data in runs:
                index={o["mode"]["name"]:o for o in data["primary"] if o["suite"]==split and o["noise"]==noise
                       and o["physics"]=="seen_family"}
                x=lambda k: np.array([c["success"] for c in index[k]["cases"]],dtype=float)
                u,s,n,q,h=map(x,("uniform","E_lightweight","C_formal","uniform_learned_dynamics","H_process_constraints"))
                per["absolute_gain"].append(h-n)
                per["neural_symbolic_interaction"].append(h-n-s+u)
                per["learned_dynamics_interaction"].append(h-n-q+u)
                seed_gains.append(float((h-n).mean()))
            gains={k:paired_ci(v) for k,v in per.items()}
            output.append({"suite":split,"noise":noise,
                           **{f"{k}_{label}":val for k,ci in gains.items() for label,val in zip(("mean","low","high"),ci)},
                           "absolute_gain_seed_sd":stdev(seed_gains) if len(seed_gains)>1 else None})
    return output


def edit_groups(runs):
    output=defaultdict(list)
    for run in runs:
        for e in run["edits"]:
            output[(e["suite"],e["noise"],e["mode"]["name"])].append(e)
    return output


def table(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    buffer=io.StringIO(newline="")
    w=csv.DictWriter(buffer,fieldnames=fields,lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:f"{x:.8g}" if isinstance(x,float) else x for k,x in row.items()})
    path.write_text(buffer.getvalue())


def timing(objects):
    return {f"timing_{k}":avg(o["timing"][k] for o in objects) for k in objects[0]["timing"]}


def export(folder,runs):
    index=group_primary(runs)
    cohort=effects(runs)
    gain_by={(v["suite"],v["noise"]):v for v in cohort}
    results=[]
    for (split,physics,noise,mode,*strength),records in index.items():
        ex=records[0]["mode"]
        summary=summarize(records)
        base={"suite":split,"physics":physics,"noise":noise,"mode":mode,
              "lambda_min":min(m["mode"]["strength"] for m in records),"lambda_max":max(m["mode"]["strength"] for m in records),
              "formal_level":ex["level"] if ex["guidance"]!="none" else None,"scorer":ex["guidance"],
              "horizon":ex["horizon"],"risk":ex["risk"],**summary,**timing(records)}
        if mode=="H_process_constraints" and (split,noise) in gain_by and physics=="seen_family":
            gain=gain_by[split,noise]
            reference=summarize(index[(split,physics,noise,"C_formal")])["success"]
            base.update({k:v for k,v in gain.items() if k not in ("suite","noise")})
            base["relative_error_reduction"]=gain["absolute_gain_mean"]/(1-reference) if reference<1 else None
        results.append(base)
    table(folder/"metrics.csv",results)
    table(folder/"uncertainty_sweep.csv",[r for r in results if r["suite"] in ("iid","composition")
                                        and r["physics"]=="seen_family"])
    table(folder/"guidance_ablation.csv",[r for r in results if r["suite"] in ("guidance_sweep","horizon_control","partial_observable")
                                         or r["physics"]=="unseen_family"]+
          [{"suite":"validation","seed":run["seed"],"mode":"lambda_selection",**row}
           for run in runs for row in run["validation"]])
    per=[]
    for run in runs:
        for item in run["primary"]:
            name=item["mode"]["name"]
            values=item["statistics"]
            ci=paired_ci([[case["success"] for case in item["cases"]]])
            per.append({"seed":run["seed"],"suite":item["suite"],"physics":item["physics"],"noise":item["noise"],
                        "mode":name,"lambda":item["mode"]["strength"],**values,
                        "ci_lower":ci[1],"ci_upper":ci[2],**item["timing"]})
    table(folder/"per_seed_metrics.csv",per)
    cap=[]
    for run in runs:
        for row in run["capability"]:
            base=next(r for r in run["capability"] if r["stage"]==row["stage"] and r["mode"]["name"]=="C_formal")
            standalone=base["statistics"]["success"]
            absolute=row["statistics"]["success"]-standalone
            cap.append({"seed":run["seed"],"stage":row["stage"],"step":row["step"],"mode":row["mode"]["name"],
                        "standalone_success":standalone,"absolute_gain":absolute,
                        "relative_error_reduction":absolute/(1-standalone) if standalone<1 else None,
                        "editing_success":row["edit_success"],**row["statistics"],**row["calibration"]})
    table(folder/"capability_scaling.csv",cap)
    cal=[]
    for run in runs:
        for split,o in run["dynamics"].items():
            for row in o["history"]:
                cal.append({"seed":run["seed"],"split":split,"horizon":1,**row,
                            "nll_history_effect":o["history32_minus_1_nll_ci"][0],
                            "nll_history_effect_ci_lower":o["history32_minus_1_nll_ci"][1],
                            "nll_history_effect_ci_upper":o["history32_minus_1_nll_ci"][2]})
            for row in o["multistep_modal"]:
                cal.append({"seed":run["seed"],"split":split,"history":"32",**row})
    table(folder/"dynamics_calibration.csv",cal)
    edit=[]
    for (suite,noise,kind),rows in edit_groups(runs).items():
        totals=summarize(rows,"edited_success")
        edit.append({"suite":suite,"noise":noise,"mode":kind,"edit_type":"all","extra_demos":0,"gradient_updates":0,**totals})
        for label in sorted({c["label"] for c in rows[0]["cases"]}):
            paired=[[c for c in row["cases"] if c["label"]==label] for row in rows]
            pilot=paired_ci([[x["edited_success"] for x in r] for r in paired])
            combined=[c for r in paired for c in r]
            edit.append({"suite":suite,"noise":noise,"mode":kind,"edit_type":label,"extra_demos":0,"gradient_updates":0,
                         **{key:avg(r[key] for r in combined) for key in combined[0] if key not in ("label","seed")},
                         "ci_lower":pilot[1],"ci_upper":pilot[2]})
    table(folder/"strategy_edit_results.csv",edit)
    diversity=[{"seed":run["seed"],"mode":r["mode"]["name"],"repeats":r["repeats"],"layouts":r["layouts"],
                **r["statistics"]} for run in runs for r in run["diversity"]]
    table(folder/"diversity.csv",diversity)
    table(folder/"paired_effects.csv",cohort)
    return results,cap,cal,edit,diversity,cohort


def md(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def pct(x): return "—" if x is None else f"{100*x:.1f}%"
def pp(x): return "—" if x is None else f"{100*x:+.1f} pp"
def val(x): return "—" if x is None else f"{x:.3f}"


def report(folder, config, completion, runs, outputs):
    metrics,cap,cal,edit,div,cohort=outputs
    lookup={(row["suite"],row["physics"],row["noise"],row["mode"]):row
            for row in metrics if row["suite"]!="guidance_sweep"}
    freeze={(row["suite"],row["mode"]):row for row in edit if row["edit_type"]=="all"}
    p=lambda mode,split="composition",noise=.3,phys="unseen_family":lookup[(split,phys,noise,mode)]
    uncertain=[next(x for x in cohort if x["suite"]=="composition" and np.isclose(x["noise"],n)) for n in NOISE]
    core=p("C_formal")
    hybrid=p("H_process_constraints")
    g=p("G_constraints")
    raw_kl=p("D_action_kl")
    hybrid_kl=p("I_process_action_kl")
    oracle=p("J_privileged_oracle")
    control=p("uniform_learned_dynamics")
    rnd=p("random_dynamics")
    numeric=p("numeric_rules")
    baseline_edit=freeze["unseen_physics","C_formal"]
    hybrid_edit=freeze["unseen_physics","H_process_constraints"]
    paired={}
    for comparator in ("C_formal","A_compact","G_constraints"):
        samples=[]
        for run in runs:
            index={r["mode"]["name"]:r for r in run["primary"] if r["suite"]=="composition" and r["physics"]=="unseen_family"}
            samples.append([h["success"]-b["success"] for h,b in zip(index["H_process_constraints"]["cases"],index[comparator]["cases"])])
        paired[comparator]=paired_ci(samples)
    kc=avg(x["standalone_success"] for x in cap if x["stage"]=="intermediate" and x["mode"]=="C_formal")
    kcf=avg(x["standalone_success"] for x in cap if x["stage"]=="final" and x["mode"]=="C_formal")
    ke=avg(x["absolute_gain"] for x in cap if x["stage"]=="intermediate" and x["mode"]=="H_process_constraints")
    kf=avg(x["absolute_gain"] for x in cap if x["stage"]=="final" and x["mode"]=="H_process_constraints")
    cal_key=lambda history:avg(x.get("event_nll") for x in cal if x["split"]=="unseen_0.3" and
                              x["history"]==history and x["horizon"]==1)
    d_summary={mode:avg(x["unique_given_success"] for x in div if x["mode"]==mode)
               for mode in ("D_action_kl","X_abstract_kl")}
    tgen=json.loads((folder/"training_complete.json").read_text())
    supplementary_path=folder/"supplemental.json"
    supplementary=json.loads(supplementary_path.read_text()) if supplementary_path.exists() else None
    intro=[
        "# Uncertain dynamics V2",
        f"Completed training and evaluation on one H200 at a time. Training job {tgen['job']} used "
        f"{tgen['seconds']/60:.1f} minutes of program wall time and evaluation job {completion['job']} used "
        f"{completion['seconds']/60:.1f} minutes. Preserved {len(config['trained_checkpoints'])} final "
        f"bundles and {len(config['trained_checkpoints'])} intermediate bundles. Each final bundle stores the "
        "shared dynamics core and all six policy heads as FP32 tensors.",
        f"Training used {config['configuration']['trajectories']:,} demonstrations and "
        f"{config['configuration']['training_transitions']:,} transitions. The matched core-plus-policy model "
        f"had {config['trained_checkpoints'][0]['dynamics_and_shared_backbone_parameters']+config['trained_checkpoints'][0]['parameters_per_policy_head']:,} parameters. "
        f"Model seeds were {', '.join(map(str,completion['seeds']))}. Per-seed validation selected "
        f"guidance λ values {', '.join(str(r['selected_lambda']) for r in runs)}. "
        f"The detached-KL policy variants used β = {config['trained_checkpoints'][0]['beta']:g}.",
        "## Main results",
        "Greedy controls execute in the simulator. Shown here are compositional layouts at 30% movement disturbance "
        "with unseen physics mixtures. The edit column reports paired sampled edits on the same physics family. "
        "The full sweep and per-seed results are in the CSVs.",
        md(["Configuration","Success","Goal completion","Violation rate","Sampled edits"],[
            [LABELS.get(k,k),pct(p(k)["success"]),pct(p(k)["goal"]),pct(p(k)["violations"]),
             pct(freeze.get(("unseen_physics",k),{}).get("edited_success"))] for k in CORE_NAMES]),
        "## Paired environmental uncertainty sweep",
        "Rows share layouts, per-step randomness, and model seeds within a comparison. The bootstrap resamples paired "
        "episode indices, holding the fitted seeds fixed. Seed variation is separately recorded in the CSVs. "
        "The learned-dynamics factorial interaction uses hybrid minus neural minus uniform-with-learned-dynamics plus uniform.",
        md(["Noise","IID raw","IID hybrid","Composition raw","Composition hybrid","Hybrid gain, 95% paired CI",
            "Learned-dynamics interaction"],[
            [pct(n),pct(p("C_formal","iid",n,"seen_family")["success"]),
             pct(p("H_process_constraints","iid",n,"seen_family")["success"]),
             pct(p("C_formal","composition",n,"seen_family")["success"]),
             pct(p("H_process_constraints","composition",n,"seen_family")["success"]),
             f"{pp(r['absolute_gain_mean'])} [{pp(r['absolute_gain_low'])}, {pp(r['absolute_gain_high'])}]",
             f"{pp(r['learned_dynamics_interaction_mean'])} [{pp(r['learned_dynamics_interaction_low'])}, {pp(r['learned_dynamics_interaction_high'])}]"]
            for n,r in zip(NOISE,uncertain)]),
        "## Research questions",
        f"1. **Complementarity under uncertainty.** On unseen physics, the neural policy, process hybrid, "
        f"and uniform-prior learned-dynamics policy reached {pct(core['success'])}, {pct(hybrid['success'])}, and "
        f"{pct(control['success'])} respectively. The paired interaction across five disturbance levels is reported above.",
        f"2. **Strong standalone comparison.** On unseen physics the hybrid gained "
        f"{pp(paired['C_formal'][0])} [{pp(paired['C_formal'][1])}, {pp(paired['C_formal'][2])}] over the formal-only "
        f"policy and {pp(paired['A_compact'][0])} [{pp(paired['A_compact'][1])}, {pp(paired['A_compact'][2])}] over "
        "the compact policy. The compact and natural-language controls use the same latent backbone.",
        f"3. **Capability.** From the intermediate to final checkpoints, raw success changed from {pct(kc)} to "
        f"{pct(kcf)}, and the hybrid gain changed from {pp(ke)} to {pp(kf)}. This measures training progress within "
        "one architecture and does not establish scaling to 15M–75M parameters.",
        f"4. **Uncertainty.** Compositional gains at the endpoints were {pp(uncertain[0]['absolute_gain_mean'])} "
        f"at zero disturbance and {pp(uncertain[-1]['absolute_gain_mean'])} at 40%. Interpret the full curve with episode intervals.",
        f"5. **Lightweight guidelines.** The constraints-only hybrid reached {pct(g['success'])} on unseen physics. "
        "Its scores came from predicted event outcomes and observable predicates.",
        f"6. **Process versus constraints.** Adding the abstract process to constraints changed unseen-physics success by "
        f"{pp(hybrid['success']-g['success'])}. Process-only performance was {pct(p('H_process_only')['success'])}.",
        f"7. **Replacing simulator access.** The learned-guidance implementation used no simulator in its scoring path. "
        f"Its {pct(hybrid['success'])} success compares with {pct(oracle['success'])} for the privileged diagnostic, "
        "which itself can fail under stochastic execution.",
        f"8. **Use of predictions.** Guidance using the trained world model reached {pct(hybrid['success'])}; the same scorer "
        f"using random dynamics reached {pct(rnd['success'])}. A uniform action prior with learned dynamics reached "
        f"{pct(control['success'])}. These isolate prediction quality and the learned action prior.",
        f"9. **Model error.** At matched compute, the random-dynamics and confidence controls reached {pct(rnd['success'])} "
        f"and {pct(p('matched_confidence')['success'])}. The archived failed rollout shows a predicted event differing "
        "from the observed event when such a case was found. That example alone does not identify the cause of failure.",
        f"10. **Raw KL compliance.** The raw action-KL violation rate was {pct(raw_kl['violations'])} compared with "
        f"{pct(core['violations'])} for cross-entropy only on unseen physics.",
        f"11. **Guidance dependence.** The guided gain was {pp(hybrid_kl['success']-raw_kl['success'])} for action KL versus "
        f"{pp(hybrid['success']-core['success'])} for the cross-entropy policy at the validation-chosen λ. "
        "The complete seven-strength sweeps are retained and test outcomes were not used to select λ.",
        f"12. **Abstract KL and diversity.** Among successful sampled trials, the fraction with unique action "
        f"sequences was {pct(d_summary['X_abstract_kl'])} for abstract KL and {pct(d_summary['D_action_kl'])} for action KL. "
        "Read these together with successful-trial yield in diversity.csv.",
        f"13. **Frozen editing.** On unseen physics, raw and guided edited-task success were "
        f"{pct(baseline_edit['edited_success'])} and {pct(hybrid_edit['edited_success'])}. The guided policy made "
        f"an appropriate change in {pct(hybrid_edit['appropriate_change'])} and retained shared constraints in "
        f"{pct(hybrid_edit['unchanged_constraint_retention'])}. Editing used zero demonstrations and zero gradient updates.",
        f"14. **Formal text, semantics, and compute.** The equivalent numeric score “goal + invariants + process” "
        f"reached {pct(numeric['success'])} versus {pct(hybrid['success'])} for the formal evaluator. "
        "It recombines the same public predicate terms and is a conformance control rather than a second source of knowledge. "
        "The compact, natural-language, and formal policy heads compare representation while sharing the trained core.",
        "15. **Evidence for complementarity.** The most informative contrasts are paired changes against raw, uniform-prior "
        "learned dynamics, and random dynamics on the same states, plus any gains in observed recovery and held-out edits.",
        "16. **Evidence against.** Null or negative comparisons, any remaining oracle gap, and low sampled editing "
        "success limit a claim of reliable cooperation. The results concern this synthetic observable-event architecture.",
        "## Dynamics and protocol",
        f"Unseen-physics one-step event NLL averaged {val(cal_key('1'))} with one history entry, "
        f"{val(cal_key('32'))} with 32, and {val(cal_key('shuffled'))} after shuffling. The diagnostic "
        "varies usable history at inference on a shared model trained with multiple context lengths. "
        "The 3- and 5-step diagnostics recursively decode modal events under recorded actions.",
        "The movement-noise parameter is the probability of selecting a disturbance mode instead of intended movement. "
        "Conditional modes are stall, left slip, right slip, and overstep. Episode-specific hidden profiles and "
        "terrain-specific mappings determine the conditional mixture. Hidden object difficulty controls transient pickup "
        "failure and fragile interactions can raise an observable damage event. Zero noise gives deterministic transitions.",
        "The predictor estimates a joint distribution over 51 observable displacement and interaction events, not a "
        "distribution over arbitrary hidden object states. The formal engine enumerates these learned events exactly for "
        "one-step expectation. The three-step control uses modal projections and unguided learned continuation actions "
        "for each first-action branch. Its matched control uses model confidence for the same number of branches. "
        "The risk variant subtracts the standard deviation of formal score, rather than generic observation uncertainty.",
        "Training mixed expert, recovery, and randomized actions. Trajectories were regenerated in memory from the "
        "laid-out seeds. The expert used privileged shortest paths for labels only. Held-out composition tasks and novel "
        "physics mixtures were excluded from training. For partial observation, an unseen-layout stress test masks the "
        "board outside radius two without fine-tuning a separate policy.",
        "Intermediate checkpoints represent an earlier stage of joint training and include optimizer state for resume. "
        "The final heads share a frozen physical representation. Action and abstract KL references and physics "
        "probabilities are detached in policy training. The reduced-imitation head uses 0.45 times the action loss. "
        "This staged study leaves larger-size scaling, on-policy distillation and LunarLander as future experiments.",
        *(["## Independent noise and high-success capability controls",
           "The movement comparator preserves the 30% disturbance rate and the population-average disturbance-mode "
           "weights. In its independent condition the weights are fixed to the population mean on every surface. "
           "The contrast removes the persistent and terrain-specific movement profile while retaining stochastic draws; "
           "pickup difficulty stays unchanged. The same layouts, seeds and trained checkpoints are used.",
           md(["Movement mechanism","History 1 NLL","History 32 NLL","Unguided success","Hybrid success"],[
              [kind, val(avg(r["nll_h1"] for r in rows)), val(avg(r["nll_h32"] for r in rows)),
               pct(avg(r["unguided_success"] for r in rows)),pct(avg(r["hybrid_success"] for r in rows))]
              for kind in ("persistent_hidden_profile","independent_draws")
              for rows in [[r for r in supplementary["movement_mechanism"] if r["physics"]==kind]]]),
           "The IID capability extension uses the same formal score with either the compact-goal or formal "
           "policy head. Each hybrid is paired with its own standalone head.",
           md(["Checkpoint","Disturbance","Policy head","Standalone","Hybrid","Gain"],[
               [stage,pct(noise),head,pct(avg(r["unguided_success"] for r in rows)),
                pct(avg(r["guided_success"] for r in rows)), pp(avg(r["gain"] for r in rows))]
               for stage in ("intermediate","final") for noise in (0,.1) for head in ("A","C")
               for rows in [[r for r in supplementary["capability"] if
                            (r["stage"],r["noise"],r["head"])==(stage,noise,head)]]])
          ] if supplementary else []),
        "## Artifacts and reproduction",
        "The output directory contains the six matched seed/stage checkpoints and checksum manifest, paired episode records, "
        "calibration, policy/edit tables, plots, and representative actual trajectories. The Stage 1 archive is retained separately.",
        "    trained=$(sbatch --parsable v2_train.slurm --output results/uncertain_dynamics_v2_reproduction)\n"
        "    evaluated=$(sbatch --parsable --dependency=afterok:$trained v2_eval.slurm --output results/uncertain_dynamics_v2_reproduction)\n"
        "    sbatch --dependency=afterok:$evaluated v2_finalize.slurm results/uncertain_dynamics_v2_reproduction",
        "A verified native offline W&B archive is indexed in wandb-offline.verified.json."
        if (folder/"wandb-offline.verified.json").exists() else "The local results retain full training and evaluation telemetry.",
    ]
    return "\n\n".join(intro)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    folder=p.parse_args().directory
    config,completion,runs=read(folder)
    output=export(folder,runs)
    (folder/"REPORT.md").write_text(report(folder,config,completion,runs,output))


if __name__=="__main__":
    main()
