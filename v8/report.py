"""Assemble paired V8 results and separate high- and low-frequency compute."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from v5.archive import checksum
from v6.data import RESULT as BASE
from v6.report import case,mean,paired,pct,read,write_csv
from v6.scaling import OUT as SCALING,suites
from v7.model import RESULT as V7
from .evaluate import SEEDS
from .language import DEFAULT,decode
from .media import videos
from .model import RESULT,load

LABEL={"scaled_A":"V6.1 scaled numerical","I":"V7 environmental","J":"V7 environmental + procedural",
       "verified":"V8 verified + neural","qwen":"V8 Qwen + neural (subset)","matched":"V8 verified + classical",
       "contact":"Original contact-aware classical"}
MAIN=("familiar","structural","structural_edit","numerical_edit","axis_feasible","dependency_edit")
EXPRS=("midpoint","weighted","formation","alignment","conditional")
PHYSICS=("unfamiliar","disturbance","noise","motor_noise","extrapolate")


def gather(out):
    full=defaultdict(dict)
    generated={}
    training=[]
    weights=[]
    for seed in SEEDS:
        full["scaled_A"][seed]=read(SCALING/"evaluation"/f"full-A-s{seed}-w192.json")
        for key in "IJ": full[key][seed]=read(V7/"evaluation"/f"full-{key}-s{seed}-w132.json")
        ev=full["verified"][seed]=read(out/"evaluation"/f"verified-{seed}.json")
        gen=generated[seed]=read(out/"evaluation"/f"qwen-{seed}.json")
        file=out/"checkpoints"/f"M-s{seed}-w132.pt"
        run=read(out/"runs"/f"M-s{seed}-w132.json")
        _,cfg,step,sha=load(file)
        assert cfg["parameters"]==497030 and step==10000 and cfg["seed"]==seed
        assert ev["frozen_hash"]==gen["frozen_hash"]==run["weight_hash"]==sha
        assert run["checkpoint"]["sha256"]==checksum(file)
        weights.append({**run["checkpoint"],"seed":seed,"parameters":cfg["parameters"],"weight_hash":sha,"step":step})
        training.extend({"seed":seed,**row} for row in run["history"])
    full["matched"][0]=read(out/"evaluation/matched-classical.json")
    full["contact"][0]=read(BASE/"evaluation/full-contact.json")
    expected={(case(r),r["id"]) for r in full["contact"][0]["rows"] if r.get("mode","normal")=="normal"}
    for system in full.values():
        for item in system.values():
            item["rows"]=[r for r in item["rows"] if r.get("mode","normal")=="normal"]
            assert len(item["rows"])==len(expected)==744 and {(case(r),r["id"]) for r in item["rows"]}==expected
    for item in [*full["verified"].values(),*full["matched"].values(),*generated.values()]:
        assert checksum(out/item["receipt"]["file"])==item["receipt"]["sha256"]
        assert all(r.get("planned_steps",0)==0 for r in item["rows"])
        errors=[r["enforced_fixed_error"] for r in item["rows"] if r.get("enforced_fixed_error") is not None]
        assert not errors or max(errors)<1e-7
    (out/"checkpoint_manifest.json").write_text(json.dumps(weights,indent=2)+"\n")
    write_csv(out/"training_metrics.csv",training)
    return full,generated,training


def grouped(rows):
    by=suites(rows)
    for family in EXPRS:
        by.setdefault("structural/"+family,[])
    return by


def summarize(out,full,generated):
    pool=defaultdict(list)
    ledger=[]
    per_seed=[]
    matched_subset=defaultdict(dict)
    for key,system in full.items():
        for seed,ev in system.items():
            rows=[{**r,"seed":seed,"system":key} for r in ev["rows"]]
            ledger.extend(rows)
            for suite,chunk in grouped(rows).items():
                if not chunk: continue
                pool[key,suite].extend(chunk)
                per_seed.append({"system":key,"seed":seed,"suite":suite,"episodes":len(chunk),
                                 **{col:mean(chunk,col) for col in ("success","post_edit_success","terminal_violation",
                                    "persistent_safety_failure","target_contact","productive_contact","sustained_push")}})
            if key=="verified":
                requested={(case(r),r["id"]):r["generation_valid"] for r in generated[seed]["rows"]}
                matched_subset["verified_subset"][seed]=[{**r,"generation_valid":requested[(case(r),r["id"])]}
                           for r in rows if (case(r),r["id"]) in requested]
                assert len(matched_subset["verified_subset"][seed])==len(requested)
    matched_subset["qwen"]={seed:ev["rows"] for seed,ev in generated.items()}
    subset_rows=[]
    for key,system in matched_subset.items():
        for seed,rows in system.items():
            for name,condition in ((key,False),(key+"_valid",True)):
                selected=[{**r,"seed":seed,"system":name} for r in rows if not condition or r["generation_valid"]]
                for suite,chunk in {"all":selected,**grouped(selected)}.items():
                    if not chunk: continue
                    pool[name,suite].extend(chunk)
                    subset_rows.append({"system":name,"seed":seed,"suite":suite,"episodes":len(chunk),"success":mean(chunk,"success")})
    ledger.extend(r for item in generated.values() for r in item["rows"])
    aggregate={key:{"system":key[0],"suite":key[1],"episodes":len(rows),
                    "success":float(np.mean([mean([r for r in rows if r['seed']==seed],"success") for seed in sorted({r['seed'] for r in rows})])),
                    "post_edit_success":mean(rows,"post_edit_success")} for key,rows in pool.items()}
    contrasts=(("verified","I"),("verified","J"),("verified","matched"),("verified","contact"),("qwen","verified_subset"),
               ("qwen_valid","verified_subset_valid"))
    differences=[]
    for a,b in contrasts:
        for suite in sorted(s for key,s in pool if key==a and (b,s) in pool):
            baseline=pool[b,suite]
            if b in ("matched","contact"): baseline=[{**r,"seed":s} for s in SEEDS for r in baseline]
            differences.append({"left":a,"right":b,"suite":suite,**paired(pool[a,suite],baseline)})
    write_csv(out/"per_seed_metrics.csv",[*per_seed,*subset_rows])
    write_csv(out/"success_by_suite.csv",list(aggregate.values()))
    write_csv(out/"paired_differences.csv",differences)
    write_csv(out/"physical_episodes.csv",ledger)
    write_csv(out/"physics_robustness.csv",[r for r in per_seed if r["suite"].startswith("robustness/")])
    subset_task=defaultdict(list)
    for key,systems in matched_subset.items():
        for seed,rows in systems.items():
            for row in rows: subset_task[key,seed,row["suite"],row["family"]].append(row)
    write_csv(out/"qwen/task_metrics.csv",[{"system":k,"seed":seed,"suite":s,"family":f,"episodes":len(rows),
                                  "valid":rows[0]["generation_valid"],"success":mean(rows,"success")}
                                 for (k,seed,s,f),rows in subset_task.items()])
    return pool,aggregate,differences


def compute(out,full,generated,training,qwen,render_seconds):
    rows=[]
    for line in (out/"slurm_accounting.tsv").read_text().splitlines():
        job,name,state,seconds,tres,start,end,code=line.split("\t")[:8]
        assert "gres/gpu=1" in tres.split(",")
        rows.append({"scope":"motor allocated H200","name":name,"job":job,"state":state,"seconds":int(seconds),
                     "gpu_minutes":int(seconds)/60,"resources":tres,"start":start,"end":end,"exit_code":code})
    published_jobs={str(run["config"]["job"]) for run in full["verified"].values()}
    assert published_jobs<={r["job"] for r in rows}, "Missing Slurm accounting for retained fit"
    gpu=sum(q["gpu_minutes"] for q in rows)
    assert gpu<=60
    for seed in SEEDS:
        row=[r for r in training if r["seed"]==seed][-1]
        rows.append({"scope":"retained optimization intervals","seed":seed,"seconds":row["optimizer_interval_seconds"],"optimizer_updates":row["step"]})
    latency=[]
    for label in ("verified","matched"):
        for seed,run in full[label].items():
            latency.append({"system":label,"seed":seed,**run["latency"]})
            rows.append({"scope":"frozen evaluation CPU","name":label,"seed":seed,"seconds":run["seconds"]})
    for seed,run in generated.items(): rows.append({"scope":"Qwen programs physical evaluation CPU","seed":seed,"seconds":run["seconds"]})
    rows.extend(({"scope":"Qwen initialization and repairs wall time","name":qwen["model"],"seconds":qwen["generation_wall_seconds"],
                  "calls":qwen["language_model_calls"],"parameters":qwen["parameter_count"]},
                 {"scope":"Qwen prefill and decoding on local GPU","name":qwen["model"],"seconds":qwen["model_prompt_and_decode_seconds"],
                  "note":"Ollama timing on a 100% GPU model placement, excluding load and request overhead"},
                 {"scope":"annotation audit CPU","seconds":read(out/"training_annotation_audit.json")["seconds"]},
                 {"scope":"video render CPU","seconds":render_seconds}))
    write_csv(out/"compute_accounting.csv",rows)
    write_csv(out/"inference_latency.csv",latency)
    return gpu,latency


def curves(out,training):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.0),layout="constrained")
    for ax,col,title in zip(axes,("train_mse","validation_mse"),("Training action MSE","Validation action MSE")):
        for seed,color in zip(SEEDS,("#186c96","#13774d","#a45323")):
            rows=[r for r in training if r["seed"]==seed and r[col] is not None]
            ax.plot([r["step"] for r in rows],[r[col] for r in rows],label=f"Seed {seed}",color=color)
        ax.set(xlabel="Optimizer updates",ylabel=title,yscale="log")
        ax.grid(alpha=.19)
    axes[0].legend(fontsize=8)
    (out/"plots").mkdir(exist_ok=True)
    for suffix in ("png","pdf"): fig.savefig(out/"plots"/f"learning-curves.{suffix}",dpi=165)
    plt.close(fig)


def csv_rows(path):
    with path.open() as f: return list(csv.DictReader(f))


def make_report(out,full,generated,pool,stats,differences,gpu,latency,qwen,media):
    def success(key,suite): return stats.get((key,suite),{}).get("success")
    def show(key,suite): return pct(success(key,suite))
    def effect(a,b,suite):
        row=next(r for r in differences if (r["left"],r["right"],r["suite"])==(a,b,suite))
        mid,lo,hi=(100*row[k] for k in ("paired_difference","lower_95","upper_95"))
        return f"{mid:+.1f} pp (95% CI {lo:+.1f} to {hi:+.1f})"

    counts={k:next(iter(group.values()))["config"]["parameters"] for k,group in full.items()}
    counts["qwen"]=counts["verified"]
    content=["# V8 · Executable procedural blueprints", "",
             f"The frozen verified neural executor achieved **{show('verified','structural')}** on held-out expressions and "
             f"**{show('verified','structural_edit')}** on the midpoint-to-weighted edit. The matched classical executor used the same "
             f"program and instruction interpreter and reached **{show('matched','structural')}** and **{show('matched','structural_edit')}**. "
             f"Qwen produced executable programs for **{qwen['eventual_executable']}/{qwen['descriptions']}** selected task descriptions.", "",
             "## Frozen controller results", "",
             "| Controller | Motor parameters | Familiar | Held-out expressions | Structural edit | Numerical edit | Feasible axis swap | Dependency swap |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,name in LABEL.items():
        values=" | ".join(show(key,k) for k in MAIN)
        content.append(f"| {name} | {counts[key]:,} | {values} |")
    content += ["", "Verified systems and archived references use the full 744-episode V6 benchmark. Qwen uses six preselected scenes "
                "per task across nine descriptions. Its table row includes rejected programs as failed trials. A dash indicates that the "
                "suite was outside the Qwen generation subset. Neural rates average the original three training seeds.", "",
                "| Paired comparison | Familiar | Held-out expressions | Structural edit |", "| --- | ---: | ---: | ---: |"]
    for key in ("I","J","matched","contact"):
        values=" | ".join(effect("verified",key,s) for s in MAIN[:3])
        content.append(f"| V8 verified neural minus {LABEL[key]} | {values} |")
    content += ["", "Paired bootstrap intervals resample matched physical scene clusters and the three motor seeds following V6. "
                "The table reports raw means. Paired estimates give shared scene clusters equal weight.", "",
                "| Controller | Midpoint | Weighted position | Formation | Alignment | Conditional | Edited phase alone |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in ("I","J","verified","matched","contact"):
        expr=" | ".join(show(k,"structural/"+t) for t in EXPRS)
        content.append(f"| {LABEL[k]} | {expr} | {pct(stats[k,'structural_edit']['post_edit_success'])} |")

    content += ["", "## Language generation", "",
                f"The installed **Qwen3-8B** Instruct-capable checkpoint used Q4_K_M quantization and had "
                f"**{qwen['parameter_count']:,} parameters**. There was no cached Qwen2.5-7B-Instruct checkpoint in the authorized project "
                f"directory. This run made **{qwen['language_model_calls']} calls** for {qwen['descriptions']} descriptions, including "
                f"{qwen['repairs']} repairs. The compiler accepted {qwen['initial_compiler_valid']} first responses. The complete release gate "
                f"accepted {qwen['initial_executable']} initially and {qwen['eventual_executable']} after repairs.", "",
                "| Generation task | Attempts | Syntax/type valid | Constraints preserved | Objective correct | Procedure issues an instruction | Executed |",
                "| --- | ---: | --- | --- | --- | --- | --- |"]
    checks=("compiler_valid","mandatory_valid","objective_correct","procedure_live","executable")
    for rec in qwen["records"]:
        v=rec["attempts"][-1]["validation"]
        flags=" | ".join("yes" if v[k] else "no" for k in checks)
        content.append(f"| {rec['id']} | {len(rec['attempts'])} | {flags} |")
    generated_procedures=[decode((out/r["file"]).read_text()).procedure.strip() for r in qwen["records"] if "file" in r]
    distinct=len(set(generated_procedures))
    copied=sum(s==DEFAULT.strip() for s in generated_procedures)
    grammar="procedure body" if distinct==1 else "procedure bodies"
    content += ["",f"Accepted outputs contained **{distinct} distinct {grammar}**. {copied}/{len(generated_procedures)} reproduced the generic "
                "procedure from the training-family prompt examples. This tests generation of new mathematical sections and reuse of a "
                "known procedure. The run provides no evidence of useful new procedure synthesis.", "",
                "The independent validator compares signed mandatory margins and rule types on perturbed public states. It requires "
                "the same fixed axes and throughout-episode safety obligations, consistent mathematical objectives, and reachable physical "
                "instructions. The obstacle program supplied a terminal condition where the request required continuous avoidance. The "
                "conditional program’s final repair required B in both branches. Rejected programs have no rollout and still count in "
                "all-requested success. The probe is finite.", "",
                "| Same Qwen-requested scenes | Across all requested tasks | Conditional on valid Qwen programs |",
                "| --- | ---: | ---: |",
                f"| Verified handwritten | {show('verified_subset','all')} | {show('verified_subset_valid','all')} |",
                f"| Qwen-generated | {show('qwen','all')} | {show('qwen_valid','all')} |", "",
                f"Paired Qwen minus verified over all requested episodes was {effect('qwen','verified_subset','all')}. "
                f"The same comparison conditional on valid generation was {effect('qwen_valid','verified_subset_valid','all')}.", ""]

    content += ["## Instruction execution and failure stages", "",
                "Approach completion uses interpreter records. Target contacts use native simulator events only after rollout. Productive "
                "contact requires projected object speed above 0.025 m/s. Sustained pushing requires three consecutive productive contact "
                "samples on the same target. Timeout rates divide expired physical instructions by issued physical instructions.", "",
                "| Executor | Suite | Approach completed | Target contacted | Productive contact | Sustained pushing | Physical instruction timeouts |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("verified","matched"):
        for suite in MAIN[:3]:
            rows=pool[key,suite]
            approach=sum(r["approach_started"] for r in rows)
            columns=[pct(sum(r["approach_completions"] for r in rows)/max(1,approach))]
            columns.extend(pct(mean(rows,k)) for k in ("target_contact","productive_contact","sustained_push"))
            ops=("approach","contact","push","reposition")
            duration=sum(r[f"{op}_timeouts"] for r in rows for op in ops)/max(1,sum(r[f"{op}_started"] for r in rows for op in ops))
            columns.append(pct(duration))
            content.append(f"| {LABEL[key]} | {suite.replace('_',' ')} | " + " | ".join(columns) + " |")
    edits=csv_rows(out/"structural_edit_same_state.csv")
    edit_mae=float(np.mean([float(r["action_mae"]) for r in edits]))
    edit_delta=float(np.mean([float(r["correction_delta_m"]) for r in edits]))
    content += ["", f"On the same observed state at the existing edit tick, changing the objective altered the selected correction by "
                f"an average **{edit_delta:.3f} m** and changed the neural command by a mean absolute **{edit_mae:.3f}** normalized units "
                f"over {len(edits)} preselected scenes for seed 1741. The benchmark phase reset discards stale instruction state and applies "
                "the existing V6 safety-history rule. This edit made zero language-model calls.", "",
                "| Frozen instruction intervention | Correct success | Intervened success | Same-state action MAE |",
                "| --- | ---: | ---: | ---: |"]
    for r in csv_rows(out/"causal_effects.csv"):
        content.append(f"| {r['mode'].replace('_',' ')} | {pct(float(r['baseline_success']))} | {pct(float(r['success']))} | "
                       f"{float(r['same_state_action_mae']):.3f} |")
    content += ["", "The instruction interventions use 24 matched episodes and one retained seed. They change only network input. "
                "A change in commands establishes dependence on the input. Rollout success is reported separately.", "",
                "## Physical robustness", "",
                "| Controller | Unfamiliar physics | Impulses | Observation noise | Motor noise | Extrapolated target |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("I","J","verified","matched","contact"):
        values=" | ".join(show(key,"robustness/"+fixture) for fixture in PHYSICS)
        content.append(f"| {LABEL[key]} | {values} |")
    content += ["", "## Compute and latency", "",
                f"Motor training used **{gpu:.1f} allocated H200-minutes**. Hyak completed the original job, "
                "but the stream disconnected after the first checkpoint was received. The two missing seeds were repeated at identical "
                "settings using durable Slurm jobs. The reported total includes all allocations. Exactly three frozen fits enter the comparison.", "",
                f"Local Qwen generation took **{qwen['generation_wall_seconds']:.1f} s** wall time, including "
                f"**{qwen['model_prompt_and_decode_seconds']:.1f} s** of measured prefill and decoding on the local GPU. "
                f"The average cost was {qwen['generation_wall_seconds']/qwen['descriptions']:.2f} s per requested description, including repairs. "
                f"Across the {qwen['eventual_executable']*qwen['scene_count_per_description']*len(SEEDS)} actually executed neural rollouts "
                f"of 104 control ticks each, it amortized to {1000*qwen['generation_wall_seconds']/max(1,qwen['eventual_executable']*qwen['scene_count_per_description']*len(SEEDS)*104):.2f} ms per executed tick. "
                "This is a cost accounting average. Generation runs before the first action.", "",
                "| Executor | Interpreter (ms) | Environmental processing + motor (ms) | Neural forward (ms) | Observation to enforced command (ms) |",
                "| --- | ---: | ---: | ---: | ---: |"]
    for key in ("verified","matched"):
        rows=[r for r in latency if r["system"]==key]
        fields=("interpreter_ms","physical_features_and_motor_ms","motor_forward_ms","end_to_end_ms")
        values=["—" if mean(rows,k) is None else f"{mean(rows,k):.3f}" for k in fields]
        content.append(f"| {LABEL[key]} | " + " | ".join(values) + " |")
    content += ["", "Latency is batch-one local CPU timing, averaged across seed medians after warmup. The simulated interval is 80 ms.", "",
                "## Research conclusions", "",
                f"1. Compared with V7 environmental conditioning, executable instruction decomposition changed held-out success by {effect('verified','I','structural')}.",
                f"2. The same neural executor achieved {show('verified','structural')} across held-out objectives and {show('verified','structural/midpoint')} on midpoint.",
                f"3. A frozen definition edit changed the selected correction and action on identical observed histories. Full edit success was {show('verified','structural_edit')}.",
                f"4. Pretrained Qwen generated {qwen['eventual_executable']} programs that passed the complete gate. It reused the prompt procedure in {copied} accepted programs.",
                "5. The language model ran only during initialization and repair. The exact same validated program was reused across scenes and seeds.",
                "6. The motor model learned actions conditioned on generic operation and body fields. The stage metrics quantify how successfully those actions made contact and moved objects in novel tasks.",
                f"7. The matched classical executor achieved {show('matched','structural')} on held-out objectives with the same interpreter, which isolates the physical executor as a substantial source of the observed gap.",
                "8. The interpreter evaluates requirements and Jacobians, computes bounded object corrections, selects eligible bodies, and advances typed instructions. The neural executor generates continuous commands.",
                f"9. The 497,030-parameter motor reached {show('verified','familiar')} familiar and {show('verified','structural')} held-out success against the 85% and 70% thresholds. "
                "The language model is a separately counted component.", "",
                "![Matched motor training and validation curves](plots/learning-curves.png)", "", "## Artifacts", "",
                "- [Language](formal_language_spec.md), [instruction semantics](instruction_semantics_spec.md), [interpreter source](interpreter_source/interpreter.py), "
                "[annotation audit](training_annotation_audit.md), and [verification](program_verification.json)",
                "- [Qwen prompts and raw programs](qwen/generation_records.json), [task metrics](qwen/task_metrics.csv), [verified seed 1741 trace](instruction_traces/verified-1741.npz), "
                "and [same-state edit diagnostics](structural_edit_same_state.csv)",
                "- [Per-seed results](per_seed_metrics.csv), [paired intervals](paired_differences.csv), [all episodes](physical_episodes.csv), "
                "[latency](inference_latency.csv), [compute](compute_accounting.csv), and [frozen checkpoints](checkpoint_manifest.json)",
                "- " + ", ".join(f"[{name.replace('-', ' ')}]({item['mp4']})" for name,item in media.items()),
                "- [Verified offline W&B archive](wandb/offline.tar.gz) and [reproduction commands](reproduce.md)", ""]
    (out/"REPORT.md").write_text("\n".join(content))


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=RESULT)
    args=p.parse_args();out=args.out
    full,generation,training=gather(out)
    qwen=read(out/"qwen/generation_records.json")
    population,stats,differences=summarize(out,full,generation)
    media,seconds=videos(out,full["verified"][1741],full["matched"][0],generation[1741])
    gpu,latency=compute(out,full,generation,training,qwen,seconds)
    curves(out,training)
    make_report(out,full,generation,population,stats,differences,gpu,latency,qwen,media)
    print(f"V8 report and {len(media)} verified simulator videos prepared.",flush=True)


if __name__=="__main__": main()
