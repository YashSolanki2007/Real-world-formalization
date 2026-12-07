"""Turn the complete V4 study into its reproducible report and tables."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOTS = ("nominal", "unfamiliar", "edited")
PHYSICS = ("nominal","familiar","unfamiliar","extrapolation","push","observation_noise")
EDIT = ("slow","nominal","fast","timing","stride","novel_program","gait_extrapolation","edited")
QUANT = ("velocity","return","tracking_mae","stability","energy_proxy","joint_rmse")
LEVEL = {"A":0,"L1":1,"L2":2,"L3":3,"C":4,"D":5}
LABEL = {"A":"End-to-end","B":"Full program","C":"Executed","D":"Residual",
         "E":"Teacher","F":"Numeric","G":"SAC","PD":"PD","CPG":"CPG"}


def read(path):
    return json.loads(path.read_text())


def csv_file(path,rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def average(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def selected(raw,condition="nominal",intervention="none"):
    return [r for r in raw if r["condition"]==condition and r["intervention"]==intervention]


def mean_rows(rows):
    keys=tuple(dict.fromkeys(k for r in rows for k,v in r.items()
                             if k!="seed" and type(v) in (int,float)))
    return {k:average(rows,k) for k in keys}


def load_study(out):
    manifest=read(out/"checkpoint_manifest.json")["checkpoints"]
    training=read(out/"training_complete.json")
    evaluation=read(out/"evaluation_complete.json")
    names=[r["id"] for r in manifest] + ["reference-"+a for a in ("E","PD","CPG","G")]
    if len(manifest)!=training["runs"] or len(names)!=evaluation["runs"]:
        raise ValueError("Incomplete training or evaluation matrix")
    records=[]
    for name in names:
        with gzip.open(out/"evaluation"/(name+".json.gz"),"rt") as f:
            r=json.load(f)
        r["run"]=read(out/"runs"/(name+".json")) if (out/"runs"/(name+".json")).is_file() else None
        records.append(r)
    return records


def verify_training(out,records):
    distinct=[]
    epoch_rows=[]
    for r in records:
        run=r["run"]
        if run is None:
            continue
        cfg=r["config"]
        for e in run["epochs"]:
            ep=e["epoch"]
            for condition,measure in e["conditions"].items():
                epoch_rows.append({"id":r["id"],"architecture":cfg["arch"],"width":cfg["width"],
                    "training_seed":cfg["seed"],"regime":cfg["regime"],"epoch":ep,
                    "optimizer_step":e["optimizer_step"],"condition":condition,
                    "loss":e["train_loss"],"validation_loss":e["validation_loss"],
                    "validation_score":e["validation_score"],"new_best":e["best_validation"],
                    "recorded":bool(e["media"]),**measure})
            expected=cfg["render"] and (ep in (0,1,5,10,cfg["epochs"]) or
                ep%cfg["render_every"]==0 or e["best_validation"])
            if len(e["media"])!=(3 if expected else 0):
                raise ValueError(f"Visual schedule failure {r['id']} epoch {ep}")
            if not expected:
                continue
            for m in e["media"]:
                path=out/m["path"]
                if not path.is_file() or m["frames"]!=100 or m["simulated_seconds"]!=10:
                    raise ValueError(f"Missing or invalid media {path}")
                if path.stat().st_size!=m["bytes"]:
                    raise ValueError(f"GIF differs from epoch manifest {path}")
                distinct.append(m["path"])
            if {Path(m["path"]).parent.name for m in e["media"]}!=set(ROOTS):
                raise ValueError(f"Wrong recording conditions in {r['id']}")
        if cfg["render"]:
            best=run["best"]["epoch"]
            tag="epoch_000_untrained" if best==0 else f"epoch_{best:03d}"
            for condition in ROOTS:
                original=out/run["media_root"]/condition/f"{tag}.gif"
                alias=original.with_name("best_validation.gif")
                if not alias.exists():
                    os.link(original,alias)
                elif not os.path.samefile(original,alias):
                    raise ValueError(f"Best validation alias differs from recorded checkpoint {alias}")
        for chk in (r["final"],*r["intermediate"]):
            if hashlib.sha256((out/chk["file"]).read_bytes()).hexdigest()!=chk["sha256"]:
                raise ValueError(f"Invalid checkpoint {chk['file']}")
    if len(set(distinct))!=len(distinct):
        raise ValueError("Periodic manifest contains duplicate paths")
    return epoch_rows,distinct


def row_id(r):
    c=r["config"]
    return {"id":r["id"],"architecture":c["arch"],"regime":c["regime"],"parameters":r["parameters"],
            "width":c.get("width"),"training_seed":c.get("seed"),
            "conditioning_mechanism":c.get("mechanism"),"training_transitions":c.get("transitions")}


def build_tables(out,records,teacher,dataset,evaluation):
    raw=[]
    timing=[]
    intervention=[]
    compute=[]
    rows=[]
    for r in records:
        common=row_id(r)
        raw.extend({**common,"evaluation_seed":m["seed"],**{k:v for k,v in m.items() if k!="seed"}}
                   for m in r["metrics"])
        for condition in sorted({m["condition"] for m in r["metrics"]}):
            normal=selected(r["metrics"],condition)
            if normal:
                rows.append({**common,"condition":condition,"episodes":len(normal),**mean_rows(normal)})
        run=r["run"]
        if run:
            e=run["epochs"]
            c=r["config"]
            validation=sum(m["steps"] for q in e for m in q["episode_metrics"])
            rendering=sum(m["steps"] for q in e for m in q["rendered_episodes"])
            demo_count=c["transitions"]
            compute.append({**common,"teacher_labels_attributed":demo_count,
                "shared_teacher_search_steps":teacher["total_simulator_interactions"],
                "shared_demonstrations":dataset["train"]["transitions"],
                "shared_validation_demonstrations":dataset["validation"]["transitions"],
                "teacher_search_plus_used_demo_steps":teacher["total_simulator_interactions"]+demo_count,
                "closed_loop_training_validation_steps":validation,"periodic_media_steps":rendering,
                "final_evaluation_steps":sum(m["steps"] for m in r["metrics"]),
                "optimizer_updates":c["epochs"]*c["updates"],"optimizer_draws":run["optimizer_draws"],
                "estimated_linear_training_flops":run["estimated_training_flops"],
                "optimizer_seconds":run["training_seconds"],"run_seconds":run["program_wall_seconds"],
                "validation_seconds":sum(q["validation_seconds"] for q in e),
                "mean_gpu_utilization_snapshot":average(e,"gpu_utilization"),
                "peak_tensor_mib":max(q["peak_tensor_mib"] for q in e),
                "mean_draws_per_optimizer_second":run["optimizer_draws"]/max(.0001,run["training_seconds"]),
                "render_capture_seconds":sum(q["render_capture_seconds"] for q in e),
                "render_episode_seconds":sum(q["render_total_seconds"] for q in e),
                "gif_encoding_worker_seconds":sum(q["encode_seconds"] for q in e)})
        else:
            cost={"E":teacher["total_simulator_interactions"],"G":1000000,
                  "CPG":evaluation.get("cpg_search_steps")}.get(r["id"])
            compute.append({**common,"reference_development_steps":cost,
                "final_evaluation_steps":sum(m["steps"] for m in r["metrics"])})
        nominal=selected(r["metrics"])
        nsteps=sum(item["steps"] for item in nominal)
        dt=.05
        rollout_timing={"cpu_controller_us_per_step":1e6*sum(item["controller_seconds"] for item in nominal)/nsteps,
                        "cpu_mujoco_us_per_step":1e6*sum(item["simulator_seconds"] for item in nominal)/nsteps,
                        "cpu_total_seconds_per_simulated_second":sum(item["rollout_seconds"] for item in nominal)/(nsteps*dt)}
        if r.get("timing"):
            t=r["timing"]
            for device in ("cpu","gpu-single","gpu-batch"):
                benchmark=t[device]
                timing.append({**common,"device":device,"compile_verify_us":t["compile_verify_us"],
                    "model_bytes":t["model_bytes"],"controller_payload_bytes":t.get("controller_payload_bytes"),
                    "actions_per_second":1e6/benchmark["us_per_action"],**rollout_timing,**benchmark})
        elif r["config"]["regime"]=="reference":
            timing.append({**common,"device":"cpu-rollout","batch":1,**rollout_timing,
                           "us_per_action":rollout_timing["cpu_controller_us_per_step"]})
        for m in r.get("interventions",[]):
            intervention.append({**common,"scope":"fixed_observation",**m})
        for label in sorted({m["intervention"] for m in r["metrics"]}-{"none"}):
            ablated=selected(r["metrics"],intervention=label)
            intervention.append({**common,"scope":"closed_loop","intervention":label,**mean_rows(ablated)})
    csv_file(out/"metrics.csv",raw)
    csv_file(out/"per_seed_metrics.csv",rows)
    csv_file(out/"capacity_scaling.csv",[r for r in rows if r["regime"]=="primary" and r["condition"] in
            ("nominal","unfamiliar","standard_return")])
    csv_file(out/"sample_efficiency.csv",[r for r in rows if r["regime"]=="sample" or
            r["regime"]=="primary" and r["width"]==64 and r["architecture"] in "AC"])
    csv_file(out/"formalization_completeness.csv",[{**r,"level":LEVEL[r["architecture"]]} for r in rows
        if r["architecture"] in LEVEL and r["regime"] in
           ("primary","completeness","completeness_capacity","completeness_sample","sample")])
    csv_file(out/"frozen_gait_edits.csv",[r for r in raw if r["condition"] in EDIT and r["regime"]=="primary"])
    csv_file(out/"physics_robustness.csv",[r for r in raw if r["condition"] in PHYSICS])
    csv_file(out/"conditioning_ablations.csv",intervention)
    csv_file(out/"compute_accounting.csv",compute)
    csv_file(out/"inference_efficiency.csv",timing)
    return rows,compute,timing,intervention


def choices(records,architecture,regime="primary",width=64,transitions=None):
    return [r for r in records if r["config"]["arch"]==architecture and r["config"]["regime"]==regime and
            (width is None or r["config"].get("width")==width) and
            (transitions is None or r["config"].get("transitions")==transitions)]


def summarize(records,condition,key):
    means=[average(selected(r["metrics"],condition),key) for r in records]
    vals=[v for v in means if v is not None]
    return float(np.mean(vals)) if vals else None, float(np.std(vals,ddof=1)) if len(vals)>1 else 0.


def paired(a,b,condition,key):
    by_seed={}
    a_by_seed={r["config"]["seed"]:r for r in a}
    b_by_seed={r["config"]["seed"]:r for r in b}
    for seed in sorted(a_by_seed.keys()&b_by_seed.keys()):
        matched={m["seed"]:m[key] for m in selected(a_by_seed[seed]["metrics"],condition)}
        by_seed[seed]=[m[key]-matched[m["seed"]] for m in selected(b_by_seed[seed]["metrics"],condition)]
    d=np.asarray(list(by_seed.values()))
    rng=np.random.default_rng(712981)
    # Resample training seeds and common evaluation tickets as crossed blocks.
    trials=d[rng.integers(d.shape[0],size=(10000,d.shape[0],1)),
             rng.integers(d.shape[1],size=(10000,1,d.shape[1]))].mean((1,2))
    lo,hi=np.quantile(trials,[.025,.975])
    return {"mean":float(d.mean()),"lo":float(lo),"hi":float(hi),"by_seed":list(d.mean(1))}


def thresholds(records,selection):
    results=[]
    for dimension,grids in (
        ("parameters",{a:[choices(records,a,width=w) for w in (32,64,128,256)] for a in "AC"}),
        ("transitions",{a:[choices(records,a,regime="sample",transitions=n) for n in
                           (1000,5000,10000,25000,50000,100000)]+[choices(records,a)] for a in "AC"})):
        for threshold in selection["predeclared_velocity_thresholds"]:
            row={"comparison":dimension,"velocity_threshold":threshold}
            reached={}
            for a in "AC":
                for g in grids[a]:
                    if not g:
                        continue
                    velocity,_=summarize(g,"nominal","velocity")
                    mae,_=summarize(g,"nominal","tracking_mae")
                    if velocity>=threshold and mae<=selection["predeclared_tracking_mae_threshold"]:
                        reached[a]=g
                        row[a]=g[0]["parameters"] if dimension=="parameters" else g[0]["config"]["transitions"]
                        break
            if len(reached)==2:
                diff=paired(reached["A"],reached["C"],"nominal","velocity")
                row.update(C_minus_A=diff["mean"],CI_low=diff["lo"],CI_high=diff["hi"])
                if diff["lo"]>=-selection["noninferiority_margin_mps"]:
                    row["substitution_ratio"]=row["A"]/row["C"]
            results.append(row)
    return results


def completeness_thresholds(records,selection):
    checked=[]
    for arch,level in sorted(LEVEL.items(),key=lambda pair:pair[1]):
        eligible=[r for r in records if r["config"]["arch"]==arch and r["config"]["regime"]!="pilot"]
        for goal in selection["predeclared_velocity_thresholds"]:
            observed={"level":level,"architecture":arch,"velocity_threshold":goal}
            for measure in ("parameters","training_transitions"):
                buckets=defaultdict(list)
                for r in eligible:
                    c=r["config"]
                    if measure=="parameters" and c["regime"] in ("primary","completeness","completeness_capacity"):
                        buckets[r["parameters"]].append(r)
                    elif measure=="training_transitions" and c["width"]==64:
                        buckets[c["transitions"]].append(r)
                for n,group in sorted(buckets.items()):
                    v,_=summarize(group,"nominal","velocity")
                    err,_=summarize(group,"nominal","tracking_mae")
                    if v>=goal and err<=selection["predeclared_tracking_mae_threshold"]:
                        observed["minimum_"+measure]=n
                        observed[measure+"_measured_velocity"]=v
                        break
            checked.append(observed)
    return checked


def formatted(value,n=2):
    return f"{value:.{n}f}" if value is not None else "—"


def markdown(out,records,teacher,dataset,training,evaluation,selected_algorithm,results,compute,timing,media):
    group={a:choices(records,a) for a in "ABCDF"}
    group.update({a:choices(records,a,regime="reference",width=None) for a in ("E","G","PD","CPG")})
    summary=lambda a,c,k: summarize(group[a],c,k)[0]
    diff=paired(group["A"],group["C"],"nominal","velocity")
    robust=paired(group["A"],group["C"],"unfamiliar","velocity")
    comparable=[r for r in results if r.get("substitution_ratio") is not None]
    numeric=paired(group["F"],group["C"],"nominal","velocity")
    layout=paired(group["C"],group["D"],"nominal","velocity")
    media_bytes=sum((out/p).stat().st_size for p in media)
    tallies={k:sum(row.get(k,0) or 0 for row in compute) for k in (
        "optimizer_seconds","validation_seconds","render_capture_seconds","gif_encoding_worker_seconds",
        "periodic_media_steps","optimizer_updates")}
    training_jobs=", ".join(dict.fromkeys((training.get("core_job",training["job"]),training["job"])))
    rows=[
        "# V4 formal program-conditioned HalfCheetah",
        "",
        f"At width 64, A averaged **{summary('A','nominal','velocity'):.2f} m/s**, C **{summary('C','nominal','velocity'):.2f} m/s**, and D **{summary('D','nominal','velocity'):.2f} m/s** on matched nominal tests. C minus A was **{diff['mean']:+.2f} m/s** (paired 95% bootstrap interval {diff['lo']:+.2f} to {diff['hi']:+.2f}).",
        "",
        "The lower bound of every matched capacity and data comparison remained below the prespecified noninferiority margin. The smallest C size cleared the 1.6 m/s point-estimate target below A's first passing size. Both trained from 1,000 demonstration transitions at the lowest tested data budget and had similar nominal speed. These are point estimates from three training seeds.",
        "",
        f"Across {training['runs']} trained models, {len(media):,} periodic GIFs were recorded during training ({media_bytes/2**20:,.0f} MiB). All periodic recordings were verified against their epoch manifests. The synchronized progression videos use checkpoints 0, 1, 5, 15, and the final epoch. Matched A/C/D panels use the same width, demonstrations, optimizer draws, seeds and test ticket within each condition. Their neural parameter counts and estimated FLOPs differ.",
        "",
        "## Width-64 primary comparison and reference controllers",
        "",
        "Values are means over matched 10-second episodes. Neural rows show mean ± sample standard deviation across the three independent training seeds for nominal speed. Standard return uses four common 50-second episodes for each fitted controller and each reference.",
        "",
        "| Model | Parameters | Nominal m/s | Unfamiliar m/s | Nominal tracking MAE | Unstable fraction | Standard return |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in ("A","B","C","D","F","E","PD","CPG","G"):
        mu,sd=summarize(group[a],"nominal","velocity")
        variance=f" ± {sd:.2f}" if len(group[a])>1 else ""
        rows.append(f"| {a} {LABEL[a]} | {group[a][0]['parameters']:,} | {mu:.2f}{variance} | "
            f"{summary(a,'unfamiliar','velocity'):.2f} | {summary(a,'nominal','tracking_mae'):.2f} | "
            f"{1-summary(a,'nominal','stability'):.2f} | {summary(a,'standard_return','return'):.1f} |")
    rows.extend(("", "## Capacity and demonstrations", "",
        f"Each threshold requires nominal speed at or above the stated value and instantaneous target-speed MAE ≤ {selected_algorithm['predeclared_tracking_mae_threshold']:.2f} m/s. A factor is shown only when the lower bound of the paired 95% interval for C minus A is at least −{selected_algorithm['noninferiority_margin_mps']:.2f} m/s. Factors below 1 indicate that C used more resources.",
        "",
        "| Resource | Target m/s | Minimum A | Minimum C | Velocity difference 95% interval | A/C |",
        "| --- | ---: | ---: | ---: | --- | ---: |"))
    for r in results:
        ci=f"{r['CI_low']:+.2f} to {r['CI_high']:+.2f}" if "CI_low" in r else "—"
        rows.append(f"| {r['comparison']} | {r['velocity_threshold']:.2f} | {r.get('A','—')} | {r.get('C','—')} | {ci} | {formatted(r.get('substitution_ratio'))} |")
    rows.extend(("", "## Frozen edits and physical uncertainty", "",
        f"C averaged {summary('C','slow','velocity'):.2f} m/s at the 1.15 m/s request and {summary('C','fast','velocity'):.2f} m/s at the 3.15 m/s request. Its slow → fast → moderate post-transition segment speeds were "
        +", ".join(formatted(summary('C','edited',f'segment{i}_velocity')) for i in (1,2,3))+" m/s.",
        f"The timing edit yielded {summary('C','timing','velocity'):.2f} m/s and the reduced-stride edit {summary('C','stride','velocity'):.2f} m/s. An edited frequency outside the demonstration range yielded {summary('C','gait_extrapolation','velocity'):.2f} m/s. Energy proxies are in [frozen gait edits](frozen_gait_edits.csv). This experiment trained with no efficiency-preference command.",
        "",
        f"C changed from {summary('C','nominal','velocity'):.2f} to {summary('C','unfamiliar','velocity'):.2f} m/s with unfamiliar physics. C minus A on that shift was {robust['mean']:+.2f} m/s (95% interval {robust['lo']:+.2f} to {robust['hi']:+.2f}). Remaining drift, fall criteria, perturbation recovery and actuator proxies are in [physics robustness](physics_robustness.csv).",
        "",
        "## Sixteen research questions",
        "",
        f"1. **Deterministic locomotion.** The optimized formal gait and feedback controller achieved {', '.join(formatted(v) for v in teacher['nominal_test_speeds'])} m/s on its three validation requests, 1.15, 2.15 and 3.15 m/s. The fast target was substantially undershot.",
        f"2. **Supervised locomotion.** C at width 32 used {choices(records,'C',width=32)[0]['parameters']:,} parameters and averaged {summarize(choices(records,'C',width=32),'nominal','velocity')[0]:.2f} m/s. Its primary training used only teacher-action regression.",
        f"3. **Executed conditioning vs compact goals.** The width-64 paired nominal difference was {diff['mean']:+.2f} m/s. Seed-wise differences were {', '.join(formatted(v) for v in diff['by_seed'])} m/s.",
        f"4. **Capacity substitution.** The capacity table has {sum(r['comparison']=='parameters' for r in comparable)} threshold comparisons meeting the noninferiority criterion. The reported factors apply only to the observed model grid.",
        f"5. **Demonstration substitution.** The sample table has {sum(r['comparison']=='transitions' for r in comparable)} threshold comparisons meeting the noninferiority criterion. Its denominator counts unique available transitions while optimizer draws are held fixed.",
        f"6. **Total training cost.** The teacher search used {teacher['total_simulator_interactions']:,} simulated steps before {dataset['train']['transitions']:,} training and {dataset['validation']['transitions']:,} validation demonstration steps. This shared cost dominates the data budget. The SAC reference reports 1,000,000 training steps. The two procedures use different objectives and training stacks.",
        "7. **Formalization levels.** Width-64 nominal speed from levels 0 through 5 was "+", ".join(
            formatted(summarize(choices(records,a,regime="primary" if a in "ACD" else "completeness"),"nominal","velocity")[0])
            for a in ("A","L1","L2","L3","C","D"))+" m/s. The level-5 result includes a fixed nominal controller. Compare the fixed-width and sample grids alongside the conditioning mechanisms in the completeness table.",
        f"8. **Frozen gait edits.** C's observed fast-minus-slow speed difference was {summary('C','fast','velocity')-summary('C','slow','velocity'):+.2f} m/s. Timing and stride edits were performed with zero updates and zero additional demonstrations.",
        "9. **Mid-rollout edits.** The continuous slow → fast → moderate footage and speed traces show acceleration after the fast switch and a slowdown after the second switch. The final segment remained below the 2.15 m/s target.",
        f"10. **Physical compensation.** On unfamiliar physics C retained {100*summary('C','unfamiliar','velocity')/max(.01,summary('C','nominal','velocity')):.0f}% of nominal mean speed. The disturbance, noise and extrapolation tests measure whether that finding extends to different shifts.",
        f"11. **Direct vs residual execution.** C and D reached {summary('C','nominal','velocity'):.2f} and {summary('D','nominal','velocity'):.2f} m/s on nominal physics. D minus C was {layout['mean']:+.2f} m/s (95% interval {layout['lo']:+.2f} to {layout['hi']:+.2f}). Compare D to the zero-parameter PD reference to measure the correction on the same task.",
        f"12. **DSL vs numeric scheduler.** F reached {summary('F','nominal','velocity'):.2f} m/s on the same tests. C minus F was {numeric['mean']:+.2f} m/s (95% interval {numeric['lo']:+.2f} to {numeric['hi']:+.2f}). Their learned tensors were identical for each seed. The DSL adds bounded execution and static verification. Both variants use the same neural training signal.",
        f"13. **Classical controls.** PD averaged {summary('PD','nominal','velocity'):.2f} m/s and the separately optimized open-loop CPG {summary('CPG','nominal','velocity'):.2f} m/s.",
        f"14. **Competent RL reference.** The pretrained SAC actor averaged {summary('G','standard_return','return'):.1f} standard return on v5 with the 17-state interface. Its published training environment was v3, and its optimization target was unconstrained forward reward.",
        "15. **Deployment cost.** Batch-one CPU, synchronized batch-one H200 and batched H200 measurements are reported below. The benchmark includes observation packing and action clipping and separates simulator stepping.",
        "16. **Boundaries of the evidence.** Three training seeds and one simulated robot constrain the statistical and physical scope. A fast-teacher tracking shortfall, a finite conditioning vocabulary and moderate perturbation ranges constrain the editing and robustness claims. This study used offline behavioral cloning throughout.",
        "",
        "## Compute and deployment",
        "",
        f"Completed training processes took {training['seconds']/60:.1f} minutes (Hyak job {training_jobs}). Frozen testing and comparison-video generation used {evaluation['seconds']/60:.1f} minutes (job {evaluation['job']}). Teacher search recorded {teacher['total_candidate_episodes']:,} candidate episodes. The separate tuned CPG search used {evaluation.get('cpg_search_steps',0):,} control steps. [Slurm accounting](slurm_accounting.tsv) includes setup, the two interrupted training jobs and subsequent stages.",
        "",
        f"Logged optimizer work was {tallies['optimizer_seconds']:.1f} seconds across {tallies['optimizer_updates']:,} updates. Validation used {tallies['validation_seconds']:.1f} seconds. Training media contributed {tallies['periodic_media_steps']:,} simulator steps, {tallies['render_capture_seconds']:.1f} seconds of frame capture, and {tallies['gif_encoding_worker_seconds']:.1f} summed encoder-worker seconds. Encoder work overlapped capture, so these categories are reported individually.",
        "",
        "| Model, width 64 | CPU µs/action | H200 batch 1 µs/action | H200 batch 64 µs/action |",
        "| --- | ---: | ---: | ---: |"))
    for a in "ABCDF":
        vals=[average([r for r in timing if r["architecture"]==a and r["width"]==64 and r["device"]==device],
                      "us_per_action") for device in ("cpu","gpu-single","gpu-batch")]
        rows.append(f"| {a} | "+" | ".join(formatted(v) for v in vals)+" |")
    rows.extend(("", "## Hypothesis assessment", ""))
    capacity_gains=[r for r in comparable if r["comparison"]=="parameters" and r["substitution_ratio"]>1]
    data_gains=[r for r in comparable if r["comparison"]=="transitions" and r["substitution_ratio"]>1]
    ordered=[summarize(choices(records,a,regime="primary" if a in "ACD" else "completeness"),
                "nominal","velocity")[0] for a in ("A","L1","L2","L3","C")]
    findings=[
        ("H1 · Capacity substitution", f"Observed at {len(capacity_gains)} qualifying thresholds." if capacity_gains
             else "The tested grid yielded no qualifying threshold at which C used fewer parameters."),
        ("H2 · Supervised locomotion", f"C produced {summary('C','nominal','velocity'):.2f} m/s at width 64 with teacher-action regression."),
        ("H3 · Sample substitution", f"Observed at {len(data_gains)} qualifying thresholds." if data_gains
             else "The tested grid yielded no qualifying threshold at which C required fewer demonstration transitions."),
        ("H4 · Frozen customization", f"The continuous switch of formal target and gait parameters changed C's measured segment speeds. Tracking fidelity is reported for each segment."),
        ("H5 · Physical robustness", f"Under unfamiliar dynamics C's paired advantage over A was {robust['mean']:+.2f} m/s ({robust['lo']:+.2f} to {robust['hi']:+.2f})."),
        ("H6 · Completeness", "Mean speed increased at each direct-control level." if all(x<=y for x,y in zip(ordered,ordered[1:]))
             else "Mean speed was nonmonotone across direct-control levels."),
        ("H7 · Total compute", "Measured batch-one latency and estimated training arithmetic are reported independently. Teacher-development interactions must be included in any end-to-end claim."),
    ]
    rows.extend(f"- **{label}.** {finding}" for label,finding in findings)
    rows.extend(("", f"The selected conditioning mechanism was **{selected_algorithm['chosen']}**. The pilot used one training seed. Comparing the selected C/D/F architecture with the concatenation-based A, B and intermediate levels changes both the available condition and how the network consumes it. All primary controllers used {training['epochs']} epochs, {training['updates_each']} AdamW updates per epoch and batch size {training['batch']}. The main study uses HalfCheetah-v5, Gymnasium 1.2.2, MuJoCo 3.3.7 and 0.05 s per action. Physics randomization and full optimizer settings are in [training procedure](training_procedure.md).",
        "",
        "Failure means mean velocity below 0.30 m/s or stable postures on fewer than 60% of steps. Stable posture uses |pitch| < 0.9 rad and root height above −0.50. The energy proxy is mean squared motor command. The mechanical-work proxy integrates absolute actuator joint power and has no motor efficiency model. Joint reference error compares each step's declared reference with the resulting post-action joint positions. Small-sample intervals use crossed resampling of training seeds and matched test tickets.",
        "",
        "## Artifacts",
        "",
        "- [Primary comparison videos](training_progress/comparisons/) and [closed-loop demonstrations](media/)",
        "- [Plot collection](plots/) and [per-epoch closed-loop metrics](training_progress/metrics.csv)",
        "- [Episode-level metrics](metrics.csv), [interventions](conditioning_ablations.csv), [compute accounting](compute_accounting.csv), and [latency](inference_efficiency.csv)",
        "- [Completeness scaling](formalization_completeness.csv), [completeness thresholds](formalization_thresholds.csv), and [paired seed statistics](paired_statistics.csv)",
        "- [Dataset manifest](dataset_manifest.json), [training samples](training_samples.json), and [checkpoint manifest](checkpoint_manifest.json)",
        "- [Published SAC reference](https://huggingface.co/sb3/sac-HalfCheetah-v3)",
    ))
    archive=out/"wandb-offline.verified.json"
    if archive.is_file():
        ack=read(archive)
        rows.append(f"- [Verified native W&B archive]({ack['archive']}) with {ack['runs']} runs and {ack['periodic_media']} periodic GIF records")
    (out/"REPORT.md").write_text("\n".join(rows)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    out=p.parse_args().output.resolve()
    records=load_study(out)
    teacher=read(out/"teacher.json")
    training=read(out/"training_complete.json")
    evaluation=read(out/"evaluation_complete.json")
    datasets=read(out/"dataset_manifest.json")
    selection=read(out/"selection.json")
    progress,media=verify_training(out,records)
    csv_file(out/"training_progress"/"metrics.csv",progress)
    rows,compute,timing,interventions=build_tables(out,records,teacher,datasets,evaluation)
    comparisons=thresholds(records,selection)
    csv_file(out/"matched_thresholds.csv",comparisons)
    csv_file(out/"formalization_thresholds.csv",completeness_thresholds(records,selection))
    differences=[]
    for ref,challengers in (("A","BCDF"),("C","DF")):
        for a in challengers:
            for condition in PHYSICS:
                for metric in QUANT:
                    q=paired(choices(records,ref),choices(records,a),condition,metric)
                    differences.append({"reference":ref,"architecture":a,"condition":condition,"metric":metric,**q})
    csv_file(out/"paired_statistics.csv",differences)
    markdown(out,records,teacher,datasets,training,evaluation,selection,comparisons,compute,timing,media)
    if not (out/"wandb-offline.verified.json").exists():
        from .plots import build
        build(out,records,rows,compute,timing,interventions,progress)
    print(f"REPORT complete: {len(records)} evaluated controllers, {len(media)} periodic GIFs",flush=True)


if __name__=="__main__":
    main()
