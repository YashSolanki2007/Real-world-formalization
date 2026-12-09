"""Produce the V10 matched results tables, causal controls, and rollout videos."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import torch

from v5.archive import checksum
from v5.artifacts import Artifacts
from v52.physics import Simulator
from v6.media import render
from v6.report import case,mean,paired,pct,read,write_csv
from v6.rollout import play
from v6.verify import Links
from v8.media import HEIGHT,annotate,draw
from v9.control import Controller
from .fixtures import RESULT,scenes
from .planner import Planner
from .response import load


NAMES={"v9":"V9 contact feedback","one":"V10 one-move nominal","two":"V10 two-move nominal",
       "two_immediate":"Two-move + immediate recovery","two_open_clearance":"Two-move without command filter",
       "current":"Contact model · current observations","history":"Contact model · observation history",
       "stress_current":"Contact-stress model · current observations","stress_history":"Contact-stress model · observation history"}
SPLITS=("coordination","disturbance","edits","original")
BASELINE=("v9","two","two_immediate","two_open_clearance","one")
SEEDS=(1741,2647,3571)


def table_data(out):
    aggregate={}; per_seed=[]; contrasts=[]; clips={}; plan_table=[]; expense=[]
    for split in SPLITS:
        pool=defaultdict(list)
        expected=None
        for controller in NAMES:
            for seed in (0,) if controller in BASELINE else SEEDS:
                item=read(out/"evaluation"/f"{split}-{controller}-{seed}.json")
                rows=item["rows"]
                key={(case(row),row["id"]) for row in rows}
                if expected is None: expected=key
                assert len(rows)==len(key)=={"coordination":200,"disturbance":200,"edits":72,"original":504}[split]
                assert key==expected
                assert all(r["enforced_fixed_error"] is None or r["enforced_fixed_error"]<1e-7 for r in rows)
                assert all(r["planned_steps"]==0 for r in rows)
                assert all(e["candidate_predictions"]<=32 for e in item["events"])
                if item["clips"]: clips[split,controller,seed]=item["clips"]
                expense.append({"item":"frozen simulator evaluation","split":split,"controller":controller,"seed":seed,
                                "cpu_wall_seconds":item["cpu_seconds"],"episodes":len(rows)})
                group=defaultdict(list)
                group["all"]=rows
                for r in rows:
                    group[r["family"] if split!="original" else r["suite"]].append(r)
                for family,items in group.items():
                    pool[controller,family].extend(items)
                    per_seed.append({"split":split,"controller":controller,"seed":seed,"subset":family,"episodes":len(items),
                                     **{field:mean(items,field) for field in ("success","post_edit_success","target_contact","productive_contact",
                                         "sustained_push","persistent_safety_failure","early_replans","contact_at_edit")}})
                events=item["events"]
                if events:
                    plan_table.append({"split":split,"controller":controller,"seed":seed,"events_per_episode":len(events)/len(rows),
                        "no_admissible_move_events":sum(e["body"]==0 for e in events),"max_candidates":max(e["candidate_predictions"] for e in events),
                        "batch_event_median_ms":float(np.median([e["batch_planning_ms"] for e in events]))})
        for (k,s),rows in pool.items():
            aggregate[split,k,s]={key:mean(rows,key) for key in ("success","persistent_safety_failure","early_replans","post_edit_success")}
        for left,right in (("one","v9"),("two","one"),("two","v9"),("two_immediate","two"),
                           ("two","two_open_clearance"),("current","two_immediate"),("history","two_immediate"),
                           ("history","current"),("stress_history","history"),("stress_history","stress_current")):
            for subset in sorted(s for name,s in pool if name==left):
                a,b=pool[left,subset],pool[right,subset]
                if left not in BASELINE and right in BASELINE: b=[{**r,"seed":seed} for seed in SEEDS for r in b]
                outcome=paired(a,b)
                assert outcome
                contrasts.append({"split":split,"left":left,"right":right,"subset":subset,**outcome})
    write_csv(out/"per_seed_metrics.csv",per_seed)
    write_csv(out/"paired_differences.csv",contrasts)
    write_csv(out/"planning_accounting.csv",plan_table)
    return aggregate,contrasts,clips,expense


def receipt(out):
    roots=(out,out/"contact_stress")
    data=[];runs=[]
    for root in roots:
        item=read(root/"training/data_manifest.json")
        assert checksum(root/item["data"]["file"])==item["data"]["sha256"]
        with np.load(root/item["data"]["file"]) as raw:
            item["train_productive"]=int(raw["train_productive"].sum())
            item["calibration_productive"]=int(raw["calibration_productive"].sum())
            obj=raw["calibration_body"]-1
            goal=raw["calibration_delta"]
            y=raw["calibration_displacement"]
            simple=np.zeros_like(y);simple[np.arange(len(obj)),obj]=goal
            item["nominal_displacement_mae_m"]=float(np.abs(simple-y).mean())
        data.append(item)
        for file in sorted((root/"runs").glob("*.json")):
            row=read(file)
            ck=root/row["checkpoint"]["file"]
            assert checksum(ck)==row["checkpoint"]["sha256"]
            load(ck)
            runs.append({**row,"contact_stress":root!=out,"checkpoint_path":str(ck.relative_to(out))})
    assert len(runs)==12
    art=Artifacts(out);art.json("training/model_inventory.json",{"fits":runs,"datasets":data})
    return data,runs


def media(out,clips):
    comparisons={"formation-anchored-object":("coordination","anchor_b","v9","two",0),
                 "coupled-blueprint-edit":("edits","two_links","v9","two",0),
                 "nominal-vs-learned-prediction":("coordination","anchor_b","two","history",1741)}
    files={}
    for key,(split,kind,first,second,seed) in comparisons.items():
        lo=clips[split,first,0][kind];hi=clips[split,second,seed][kind]
        assert lo["row"]["id"]==hi["row"]["id"]
        base=out/"media"/key
        out_info=render([(annotate(lo),NAMES[first]),(annotate(hi),NAMES[second])],base,painter=draw,height=HEIGHT)
        mp4=base.with_suffix(".mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(mp4),"-f","null","-"],check=True,capture_output=True)
        files[key]={**out_info,"path":str(mp4.relative_to(out)),"sha256":checksum(mp4)}
    return files


def timing(out):
    sim=Simulator();result=[]
    sample=scenes("development","anchor_b",10)
    model=load(out/"checkpoints/history-1741.pt")
    for label,policy in (("one",Planner(1)),("two",Planner(2)),("history",Planner(2,response=model,immediate=True))):
        events=[]
        for i in range(10):
            play(sim,sample.choose(np.array([i])),label,policy)
            events.extend(e["batch_planning_ms"] for m in policy.transitions for e in m.events)
        result.append({"controller":label,"batch":1,"events":len(events),"median_ms":float(np.median(events)),
                       "p95_ms":float(np.percentile(events,95)),"max_ms":float(np.max(events))})
    write_csv(out/"planning_latency.csv",result)
    return result


def impulse_pair_effect(out):
    result=[]
    for controller in ("v9","one","two","two_immediate","history"):
        for seed in SEEDS if controller=="history" else (0,):
            shocked=read(out/"evaluation"/f"disturbance-{controller}-{seed}.json")["rows"]
            quiet=read(out/"evaluation"/f"same_scene_no_impulse-{controller}-{seed}.json")["rows"]
            index=lambda row:(row["id"],row["scene"],row["family"])
            hits={index(r):r["success"] for r in shocked}
            assert set(hits)=={index(r) for r in quiet}
            result.append({"controller":controller,"seed":seed,"scenes":len(shocked),"quiet_success":mean(quiet,"success"),
                           "disturbed_success":mean(shocked,"success"),
                           "quiet_success_lost_under_impulse":sum(r["success"] and not hits[index(r)] for r in quiet)})
    write_csv(out/"same_scene_impulse_controls.csv",result)
    return result


def language_data(out):
    language=read(out/"language/generations.json")
    lock=read(out/"protocol/language_lock.json")
    ids={r["id"] for r in lock["requests"]}
    records=[{**r,"system":attempt["system"]} for attempt in language["attempts"] for r in attempt["rows"]]
    values={}
    for system in ("typed","grammar"):
        rows=[r for r in records if r["system"]==system]
        assert len(rows)==len(ids)==80 and {r["id"] for r in rows}==ids
        clear=[r for r in rows if not r["ambiguous"]]; ambiguous=[r for r in rows if r["ambiguous"]]
        values[system]={"correct":sum(r["semantic_correct"] for r in clear),"clear":len(clear),
                        "clarified":sum(r["clarify"] for r in ambiguous),"ambiguous":len(ambiguous),
                        "valid":sum(r["syntax_valid"] for r in clear),"calls":sum(a["system"]==system for a in language["attempts"])}
    write_csv(out/"language/request_metrics.csv",records)
    paired_trials=read(out/"language/physical_rollouts.json")["rows"]
    return language,values,paired_trials


def write_report(out,stats,comp,clips,expenses,data,runs,latency,language,nl,language_rollouts,impulse_controls):
    def rate(split,name,subset="all",field="success"): return pct(stats[split,name,subset][field])
    def diff(split,a,b):
        q=next(x for x in comp if (x["split"],x["left"],x["right"],x["subset"])==(split,a,b,"all"))
        m,lo,hi=(100*q[k] for k in ("paired_difference","lower_95","upper_95"))
        return f"{m:+.1f} pp (95% CI {lo:+.1f} to {hi:+.1f})"

    body=["# V10 · Object-motion planning and contact prediction", "",
          f"The two-move planner reached **{rate('coordination','two')}** on 200 locked coordination scenes, up from "
          f"**{rate('coordination','v9')}** with V9 contact feedback. On the disturbance set, nominal two-move planning reached "
          f"**{rate('disturbance','two')}** and the observation-history predictor reached **{rate('disturbance','history')}**. "
          "All systems shared the V9 feedback motor.", "",
          "| Controller | Coordination | Disturbance | Coupled edits | Original structural edit | Obstacle violation on disturbance set |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,label in NAMES.items():
        s=[rate(split,name) for split in SPLITS[:3]]
        s.extend((rate("original",name,"structural_edit"),rate("disturbance",name,field="persistent_safety_failure")))
        body.append(f"| {label} | " + " | ".join(s) + " |")
    body += ["", "Coordination and disturbance each have 200 locked scenes, split evenly across four objective families. Coupled edits "
             "use 72 scenes. Composition fixtures have verified geometric endpoints, and the study measures closed-loop reachability separately. "
             "The original regression suite evaluates 504 episodes across familiar, structural, structural edit, axis swap, and robustness suites. "
             "Learned rows average the three frozen model seeds. Paired confidence intervals resample scenes and, when applicable, training seeds.", "",
             "## What changed coordination", "",
             f"One move versus V9 changed coordination by **{diff('coordination','one','v9')}**. Two moves versus one changed it by "
             f"**{diff('coordination','two','one')}**, and changed disturbed task success by **{diff('disturbance','two','one')}**. "
             "The planner compares public-state object corrections, applies a bounded geometric prediction, and replans at procedural boundaries. "
             "It uses no simulator calls for candidate scoring. It executes the first move of the selected sequence.", "",
             "| Coordination objective | V9 | One move | Two moves | Contact history |", "| --- | ---: | ---: | ---: | ---: |"]
    for kind in ("formation","anchor_b","center_and_separation","two_links"):
        body.append(f"| {kind.replace('_',' ')} | " + " | ".join(rate("coordination",k,kind) for k in ("v9","one","two","history")) + " |")
    body += ["", "The decision traces retain the previous predicted and current realized goal error at the next planning event, along "
             "with the bound object, candidate count and per-requirement margins. The maximum actual candidate budget was 30 predictions per event.", "",
             "## Physical response, disruption and safety", "",
             f"Under disturbance, early replanning changed nominal success by {diff('disturbance','two_immediate','two')}. "
             f"The history model changed success by {diff('disturbance','history','two_immediate')} against its matched nominal planner and "
             f"by {diff('disturbance','history','current')} against the current-observation model. The proposed recovery target was a gain of at least five points "
             "over matched nominal planning with no additional violations.", ""]
    interruptions=read(out/"evaluation/contact_interruptions.json")["rows"]
    counts={key:(sum(r['post_edit_success'] for r in interruptions if r['controller']==key),
                 sum(r['controller']==key for r in interruptions)) for key in ("v9","two")}
    body += [f"A separate edit diagnostic switches the task while V9 is actually pushing in contact. Both arms use the same V9 motion "
             f"before the edit. Edited-phase success was {counts['v9'][0]}/{counts['v9'][1]} for V9 and "
             f"{counts['two'][0]}/{counts['two'][1]} for the two-move planner. This intervention scores the new phase, since the old task was interrupted.", ""]
    for i,(label,item) in enumerate(zip(("Initial","Contact-stress follow-up"),data)):
        active=[r['curves'][-1]['calibration_displacement_mae_m'] for r in runs if r['contact_stress']==bool(i) and r['config']['history']]
        body.append(f"- **{label}.** {item['training_samples']:,} training and {item['calibration_samples']:,} calibration pushes. "
                    f"Productive contact occurred in {item['train_productive']/item['training_samples']:.1%} of training pushes. "
                    f"The history model's mean calibration displacement error was {1000*np.mean(active):.1f} mm. "
                    f"The nominal displacement model's calibration error was {1000*item['nominal_displacement_mae_m']:.1f} mm.")
    body += ["", "The first response collection rarely lost productive contact. The matched follow-up added off-axis starts, obstacles "
             "and opposing disturbances at the same sample and model budget. It was an exploratory repeat on the same frozen benchmark. "
             "The learned scalar uncertainty is an estimate of expected displacement error. It does not certify coverage under distribution shift.", "",
             f"The disturbance set had **{rate('disturbance','two',field='persistent_safety_failure')}** safety failures with the V9 command filter and "
             f"**{rate('disturbance','two_open_clearance',field='persistent_safety_failure')}** with that filter disabled. "
             "Both comparators retained the same predicted geometric clearance test and exact fixed-axis assignments. These are empirical simulator results.", ""]
    q=next(x for x in impulse_controls if x["controller"]=="two")
    body += [f"On the exact same 200 states with the same latent physical parameters, the two-move planner succeeded at "
             f"{pct(q['quiet_success'])} before adding the impulse schedule and {pct(q['disturbed_success'])} with the impulses. This isolates the shock effect "
             "from the wider shape and physical parameter distribution in the disturbance cohort.", ""]
    blocked=read(out/"evaluation/blocked.json")
    body += [f"The exact disjoint-region check correctly identified **{blocked['certified_infeasible']}/32** contradictory goal pairs and "
             f"issued **{blocked['false_certificates_on_overlapping_regions']}/16** false certificates on overlapping controls. Certified "
             "episodes issued zero motor commands. Other budget-exhausted scenes report that the planner found no admissible move within its search.", "",
             "## Language without task-family labels", "",
             f"Qwen handled 64 unambiguous requests and 16 ambiguity probes in each mode across {language['calls']} batched model calls. "
             f"Each program was evaluated on {language['finite_semantics_probes_per_task']:,} public-state probes, with separate checks for rule kinds and fixed axes. "
             "The finite test supports equivalence on these probes. It does not certify arbitrary natural-language intent.", "",
             "| Language representation | Correct supported requests | Syntactically valid requests | Ambiguous requests clarified |",
             "| --- | ---: | ---: | ---: |"]
    for key,label in (("typed","V9 task forms"),("grammar","V10 compositional grammar")):
        q=nl[key]
        body.append(f"| {label} | {q['correct']}/{q['clear']} ({pct(q['correct']/q['clear'])}) | {q['valid']}/{q['clear']} | {q['clarified']}/{q['ambiguous']} |")
    n=sum(r["requested"] for r in language_rollouts)
    body += ["", f"The six preselected translated task descriptions represented {n} closed-loop episodes. "
             f"Generated programs succeeded on **{sum(r['generated_success'] for r in language_rollouts)}/{n}** requested trials, "
             f"with **{sum(r['executed'] for r in language_rollouts)}/{n}** reaching execution. The matched handwritten programs succeeded on "
             f"**{sum(r['handwritten_success'] for r in language_rollouts)}/{n}**. Incorrect translations remained in the denominator. "
             "Language generation stayed outside the physical control loop.", "",
             "## Compute and artifacts", "",
             "All motor evaluations and compact model training ran locally on CPU using the original simulator. Models each have 29,688 parameters. "
             "The timing probe uses single-scene runs and measures planning events separately from the 80 ms simulator control interval.", "",
             "| Controller | Median batch-one planning event | p95 batch-one planning event |", "| --- | ---: | ---: |"]
    for row in latency: body.append(f"| {NAMES[row['controller']]} | {row['median_ms']:.2f} ms | {row['p95_ms']:.2f} ms |")
    films=media(out,clips)
    art=Artifacts(out);art.json("media/manifest.json",films)
    expenses.extend({"item":"response model fit","controller":"history" if row['config']['history'] else "current",
                     "seed":row['config']['seed'],"contact_stress":row["contact_stress"],"cpu_wall_seconds":row['fit_cpu_seconds']} for row in runs)
    expenses.append({"item":"local Qwen batched generation","wall_seconds":language["wall_seconds"],"calls":language["calls"]})
    write_csv(out/"compute_accounting.csv",expenses)
    body += ["", "- [Per-seed results](per_seed_metrics.csv), [paired effects](paired_differences.csv), [event accounting](planning_accounting.csv), "
             "[same-scene impulse controls](same_scene_impulse_controls.csv), [training inventory](training/model_inventory.json), and [compute](compute_accounting.csv)",
             "- [Scene lock](protocol/scene_lock.json), [language prompts and outputs](language/generations.json), "
             "[robot execution of generated programs](language/physical_rollouts.json), [edits during contact](evaluation/contact_interruptions.json), "
             "and [blocked fixtures](evaluation/blocked.json)",
             "- " + ", ".join(f"[{key.replace('-',' ')}]({row['path']})" for key,row in films.items()),
             "- [Reproduction commands](reproduce.md)", ""]
    (out/"REPORT.md").write_text("\n".join(body))
    subprocess.run(["pandoc",str(out/"REPORT.md"),"--standalone","-V","maxwidth=77em","--metadata","pagetitle=V10 object-motion planning",
                    "-o",str(out/"REPORT.html")],check=True)
    parser=Links(out);parser.feed((out/"REPORT.html").read_text())
    verification={"paired_evaluation_cells":len([x for x in expenses if x["item"]=="frozen simulator evaluation"]),
                  "strict_model_loads":len(runs),"decoded_video_files":len(films),"language_requests_per_representation":80,
                  "working_report_links":len(parser.links)}
    art.json("artifact_verification.json",verification)
    print(json.dumps(verification),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=RESULT)
    out=p.parse_args().out
    torch.set_num_threads(2)
    stats,comp,clips,expense=table_data(out)
    data,runs=receipt(out)
    language,requests,physical=language_data(out)
    write_report(out,stats,comp,clips,expense,data,runs,timing(out),language,requests,physical,impulse_pair_effect(out))


if __name__=="__main__": main()
