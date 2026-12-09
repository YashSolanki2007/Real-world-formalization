"""Verify V9 artifacts and summarize paired closed-loop results."""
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
from v8.evaluate import SEEDS
from v8.language import decode
from v8.media import HEIGHT,annotate,draw
from v8.model import RESULT as V8
from v8.qwen import fixtures as qwen_fixtures
from .control import Controller,PROCEDURE,RESULT
from .evaluate import BLIND_SEED
from .learn import load_residual
from .stages import SWAPS


LABELS={"geometry":"V9 geometric feedback", "feedback_teacher":"V9 contact-feedback reference",
        "frozen_push":"V9 geometry + frozen V8 push", "control":"V9 learned push · archived states",
        "recovery":"V9 learned push · recovery states"}
MAIN=("familiar","structural","structural_edit","numerical_edit")


def groups(rows):
    result=defaultdict(list)
    for r in rows:
        result[r["suite"]].append(r)
        if r["suite"]=="axis_swap" and r["family"]=="feasible": result["axis_feasible"].append(r)
        if r["suite"]=="structural": result["structural/"+r["family"]].append(r)
        if r["suite"]=="robustness": result["robustness/"+(r["family"] if r["physics"]=="familiar" else r["physics"])].append(r)
    return result


def summarize(out):
    stats={}; records=[]; pairs=[]; clips={}
    for split in ("test","v9_blind","swap"):
        swap=split=="swap"
        pool=defaultdict(list)
        modes=SWAPS if swap else LABELS
        expected=None
        for name in modes:
            seeds=SEEDS if swap or name not in ("geometry","feedback_teacher") else (0,)
            for seed in seeds:
                path=(out/"stage_swaps"/f"{name}-{seed}.json" if swap else out/"evaluation"/f"{split}-{name}-{seed}.json")
                doc=read(path)
                rows=doc["rows"]
                ids={(case(r),r["id"]) for r in rows}
                assert len(ids)==len(rows) and (swap or len(rows)==744)
                if expected is None: expected=ids
                assert ids==expected
                if swap:
                    base=read(V8/"evaluation"/f"verified-{seed}.json")
                    assert doc["frozen_hash"]==base["frozen_hash"] and tuple(doc["swapped"])==SWAPS[name]
                    if name=="neural":
                        want={(case(r),r["id"]):r["success"] for r in base["rows"]}
                        assert all(want[case(r),r["id"]]==r["success"] for r in rows)
                if doc.get("clips"): clips[split,name,seed]=doc["clips"]
                for suite,portion in groups(rows).items():
                    pool[name,suite].extend(portion)
                    a=sum(r["approach_started"] for r in portion)
                    records.append({"split":split,"controller":name,"seed":seed,"suite":suite,"episodes":len(portion),
                        "approach_completion":sum(r["approach_completions"] for r in portion)/a if a else None,
                        **{key:mean(portion,key) for key in ("success","post_edit_success","target_contact","productive_contact",
                           "sustained_push","persistent_safety_failure","enforced_fixed_error")}})
        for (controller,suite),rows in pool.items(): stats[split,controller,suite]=mean(rows,"success")
        contrasts=[(n,"neural") for n in SWAPS if n!="neural"] if swap else (
                    ("recovery","control"),("control","geometry"),("recovery","geometry"),
                    ("control","feedback_teacher"),("recovery","feedback_teacher"),("frozen_push","geometry"))
        for a,b in contrasts:
            for suite in sorted(s for n,s in pool if n==a):
                baseline=pool[b,suite]
                if not swap and b in ("geometry","feedback_teacher"):
                    baseline=[{**r,"seed":s} for s in SEEDS for r in baseline]
                pairs.append({"split":split,"left":a,"right":b,"suite":suite,**paired(pool[a,suite],baseline)})
    write_csv(out/"per_seed_metrics.csv",records)
    write_csv(out/"paired_differences.csv",pairs)
    return stats,pairs,clips


def language_rollouts(out):
    report=read(out/"language/typed_generation.json")
    source=qwen_fixtures()
    sim=Simulator()
    entries=[]
    for name in source:
        attempts=[r for r in report["records"] if r["task"]==name]
        if not attempts: continue
        final=attempts[-1]
        trial=source[name].choose(np.arange(6))
        values=[]
        if final["executable"]:
            program=decode((out/final["file"]).read_text())
            values,_,_=play(sim,trial,"typed_task",Controller(program=program))
        entries.append({"task":name,"typed_gate_passed":bool(final["executable"]),"physical_trials":len(values),
                        "physical_successes":sum(r["success"] for r in values),"requested_trials":len(trial.ids),"attempts":len(attempts)})
    write_csv(out/"language/physical_rollouts.csv",entries)
    return report,entries


def media(out,clips):
    tag="structural_edit/midpoint"
    old=read(V8/"evaluation/verified-1741.json")["clips"][tag+"/familiar"]
    groups={"editable-controller":((old,"V8 frozen neural"),(clips["test","geometry",0][tag],"V9 geometric feedback")),
            "learned-push-comparison":((clips["test","control",1741][tag],"V9 learned push · archived"),
                                      (clips["test","recovery",1741][tag],"V9 learned push · recovery"))}
    result={}
    for key,values in groups.items():
        assert len({d["row"]["id"] for d,_ in values})==1
        dest=out/"media"/key
        details=render([(annotate(d),name) for d,name in values],dest,painter=draw,height=HEIGHT)
        mp4=dest.with_suffix(".mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(mp4),"-f","null","-"],check=True,capture_output=True)
        result[key]={**details,"file":str(mp4.relative_to(out)),"sha256":checksum(mp4)}
    return result


def report(out,stats,pairs,language,entries,films):
    trained=[read(path) for path in sorted((out/"runs").glob("*.json"))]
    assert len(trained)==6
    for row in trained:
        file=out/row["checkpoint"]["file"]
        assert checksum(file)==row["checkpoint"]["sha256"]
        load_residual(file)
    pool=read(out/"training/pool.json")
    assert checksum(out/pool["data"]["file"])==pool["data"]["sha256"]
    stamps=[{"scope":"data collection and labeling","CPU wall seconds":pool["cpu_seconds"]}]
    stamps.extend({"scope":"residual fit","CPU wall seconds":row["seconds"],**row["config"]} for row in trained)
    stamps+= [{"scope":"physical evaluation","name":f.stem,"CPU wall seconds":read(f)["seconds"]} for f in (out/"evaluation").glob("*.json")]
    write_csv(out/"compute_accounting.csv",stamps)
    Artifacts(out).data("programs/guarded.procedure",PROCEDURE.encode())
    Artifacts(out).json("media/manifest.json",films)

    def success(split,k,s): return pct(stats[split,k,s])
    def difference(split,a,b,s):
        row=next(r for r in pairs if (r["split"],r["left"],r["right"],r["suite"])==(split,a,b,s))
        v,lo,hi=(100*row[k] for k in ("paired_difference","lower_95","upper_95"))
        return f"{v:+.1f} pp (95% CI {lo:+.1f} to {hi:+.1f})"

    text=["# V9 · Geometric execution and contact recovery", "",
          "The formal program now issues a geometric waypoint, movement normal and bounded displacement. Its approach and contact "
          "operations use deterministic feedback. Each failure has a bounded recovery branch and a push can enter only when the "
          "observed contact precondition holds. A small optional motor network supplies push corrections in the object frame.", "",
          "## Frozen V8 stage swaps", "",
          "| Classical stage substitution | Familiar | Held-out expressions | Midpoint-to-weighted edit |",
          "| --- | ---: | ---: | ---: |"]
    description={"neural":"None", "approach":"Approach only", "contact":"Contact only", "approach_contact":"Approach and contact"}
    for name in SWAPS:
        text.append(f"| {description[name]} | " + " | ".join(success("swap",name,s) for s in MAIN[:3]) + " |")
    text+=["", "The substitutions change only commands issued for the named operations. All three archived neural motors and the V8 "
           "interpreter stay frozen. The two-stage swap justifies prioritizing the geometric approach and contact.", "", "## V9 results", ""]
    for split,title in (("test","Original 744 scenes"),("v9_blind","744 new scenes from a held-out seed")):
        text += [f"### {title}","", "| Controller | Familiar | Held-out expressions | Structural edit | Numerical edit | Feasible axis swap |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for key,n in LABELS.items():
            text.append(f"| {n} | " + " | ".join(success(split,key,s) for s in (*MAIN,"axis_feasible")) + " |")
        text += ["", f"Recovery versus archived-state training changed held-out success by {difference(split,'recovery','control','structural')}. "
                 f"Archived-state learned push versus geometric feedback changed held-out success by {difference(split,'control','geometry','structural')}. "
                 f"Archived-state learned push versus the contact-feedback reference changed it by {difference(split,'control','feedback_teacher','structural')}.", ""]
    text += [f"The additional scene split uses seed {BLIND_SEED}, shares the original task families, and has zero exact physical-scene "
             "overlap with the original test and data-generation scenes. Models were frozen before evaluation. Paired intervals use the "
             "V6 bootstrap on shared physical scene clusters and neural seeds.", "",
             "## Recovery training", "",
             f"Each fit used {pool['base_frames']:,} shared archived push frames and {pool['additional_frames_each']:,} extra frames drawn "
             f"from either the archived replay or push states visited in closed loop. The recovery pool came from {pool['closed_loop_training_trajectories']:,} "
             f"training-split trajectories, and {pool['recovery_hard_selected']:,} selected frames met the slow-motion or poor-contact filter. "
             "Both treatments use the same public-state teacher, parameter count, three seeds, optimizer draws and 2,400-update budget. "
             "The model has 14,498 parameters. All training ran locally on CPU.", "",
             "## Language intake", "",
             f"The local Qwen probe used {language['calls']} calls. A generic union schema ran first. The previously rejected tasks were then "
             "retried with the task family supplied by the caller. That family and any mandatory constraints live in the verified task "
             "entry point. Qwen supplies the object, region, branch or weight fields. The compiled DSL retains mandatory avoidance and "
             "fixed axes. This probe does not test automatic task-family selection.", "",
             "| Task | Final validation | Physical success |", "| --- | --- | ---: |"]
    for r in entries:
        status="passed" if r["typed_gate_passed"] else "rejected"
        text.append(f"| {r['task']} | {status} | {r['physical_successes']}/{r['requested_trials']} |")
    text += ["", "The obstacle guard filters closing commands from public geometric clearance. Fixed axes are enforced after the filter. "
             "Closed-loop obstacle safety still depends on physical dynamics and sensing, so it is scored from simulator outcomes.", "",
             "## Artifacts", "",
             "- [Per-seed physical results](per_seed_metrics.csv), [paired differences](paired_differences.csv), [compute](compute_accounting.csv), "
             "[replay manifest](training/pool.json), and [guarded procedure](programs/guarded.procedure)",
             "- [Typed generation attempts](language/typed_generation.json), [generated-program rollouts](language/physical_rollouts.csv), "
             "and [reproduction commands](reproduce.md)",
             "- " + ", ".join(f"[{k.replace('-',' ')}]({r['file']})" for k,r in films.items()), ""]
    (out/"REPORT.md").write_text("\n".join(text))
    subprocess.run(["pandoc",str(out/"REPORT.md"),"--standalone","-V","maxwidth=67em","--metadata","pagetitle=V9 geometric execution",
                    "-o",str(out/"REPORT.html")],check=True)
    links=Links(out)
    links.feed((out/"REPORT.html").read_text())
    print(json.dumps({"frozen_residuals":len(trained),"stratified_evaluations":22,"rollout_videos":len(films),"report_links":len(links.links)}))


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=RESULT)
    out=p.parse_args().out
    torch.set_num_threads(2)
    stats,pairs,clips=summarize(out)
    language,entries=language_rollouts(out)
    report(out,stats,pairs,language,entries,media(out,clips))


if __name__=="__main__": main()
