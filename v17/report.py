"""Generate V17 numerical results and publication figures from saved runs."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .data import NOVEL, SPLITS
from .model import MODES

STAGES = ("pilot", "main", "transfer", "transfer-align", "architecture", "prob", "scale", "passes", "long", "extras", "paraphrase")
ORDER = "ABCDEFGH IJKLM".replace(" ", "")
COLORS = dict(zip(MODES, ("#64707c", "#295c91", "#29775d", "#99822f", "#553993", "#bd502f", "#95812b",
                          "#168292", "#9b3f77", "#507c97", "#a76929", "#606b49", "#425ea2", "#203a55")))


def read(root, stage):
    folder = root / stage
    if stage == "extras":
        folder = folder / "artifacts"
    return [json.loads(path.read_text()) for path in sorted(folder.glob("?-[a-z]*.json"))]


def groups(records, key):
    group = {}
    for rec in records:
        group.setdefault(key(rec), []).append(rec)
    return group


def select(records, model, strategy=None):
    return [fit for fit in records if fit["model"] == model and (strategy is None or fit["strategy"] == strategy)]


def vals(group, split, key="velocity_rmse_mps", wording="standard", horizon=-1):
    return [r["results"][split][wording][key][horizon] for r in group
            if split in r["results"] and wording in r["results"][split] and key in r["results"][split][wording]]


def value(values, ci=False, digits=3):
    vals = list(map(float, values))
    if not vals:
        return "—"
    center = mean(vals)
    if len(vals) == 1:
        return f"{center:.{digits}f}"
    sd = stdev(vals)
    s = f"{center:.{digits}f} ± {sd:.{digits}f}"
    if ci and len(vals) == 3:
        margin = 4.30265 * sd / np.sqrt(3)
        s += f" [{center-margin:.{digits}f}, {center+margin:.{digits}f}]"
    return s


def table(title, header, rows):
    sep = ["---"] + ["---:"] * (len(header)-1)
    lines = ["", title, "", "| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return lines


def condition(record):
    return f'{record["model"]} · {record["strategy"]}' + (f' · {record["tag"]}' if record["tag"] else "")


def paired(a, b, split, key="velocity_rmse_mps", wording="standard"):
    aa = {r["seed"]: score[0] for r in a if (score := vals([r], split, key, wording))}
    bb = {r["seed"]: score[0] for r in b if (score := vals([r], split, key, wording))}
    return [aa[seed]-bb[seed] for seed in sorted(aa.keys() & bb.keys())]


def numerical(root):
    archives = {stage: read(root, stage) for stage in STAGES}
    main = archives["main"]
    details = [
        "# V17 numerical results", "",
        "All velocities and velocity errors are in m/s. Position is in meters. Horizons are 1, 5, 10 and "
        "20 steps at 0.05 s. Core comparisons use seeds 17, 29 and 43. Cells are mean ± sample standard "
        "deviation. Single entries represent one-seed pilots. Paired contrasts use differences within "
        "matched seeds and 95% Student-t confidence intervals. C has no execution path for the new laws.",
    ]
    details += table("## Architecture and timing", ["Model", "Total student parameters", "Deployed student",
                        "Inference teacher", "Trainable", "Train seconds", "Student-only inference ms/trajectory"],
                     ([f"{m} · {MODES[m]}", f'{grp[0]["total_student_parameters"]:,}' if grp else "—",
                       f'{grp[0]["deployment_parameters"]:,}' if grp else "—",
                       f'{grp[0]["teacher_parameters"]:,}' if grp else "—",
                       f'{grp[0]["trainable_parameters"]:,}' if grp else "—",
                       value((r["seconds_training"] for r in grp), digits=1),
                       value((r["student_inference_ms_per_trajectory"] for r in grp))]
                      for m in ORDER for grp in (select(main,m),)))
    details += table("## Pilot", ["Model", "ID velocity", "ID counterfactual", "Quadratic velocity"],
                     ([r["model"], value(vals([r], "id")), value(vals([r], "id", "cf_velocity_rmse_mps")),
                       value(vals([r], "quadratic"))] for r in archives["pilot"]))
    for split in SPLITS:
        details += table(f"## {split} with literal wording",
                         ["Model",*["Position "+str(i) for i in (1,5,10,20)],
                          *["Velocity "+str(i) for i in (1,5,10,20)],"Counterfactual 20","Correct direction (%)"],
                         ([m, *[value(vals(grp,split,"position_rmse_m",horizon=i)) for i in range(4)],
                           *[value(vals(grp,split,horizon=i)) for i in range(4)],
                           value(vals(grp,split,"cf_velocity_rmse_mps")),
                           value((r * 100 for r in vals(grp,split,"cf_direction")), digits=1)]
                          for m in ORDER for grp in (select(main,m),)))
    wordings = ("standard","alt","order","held","words","irrelevant","omit","conflict")
    details += table("## Wording robustness on familiar physics",
                     ["Model",*wordings],
                     ([m,*[value(vals(select(main,m), "id", wording=variant)) for variant in wordings]]
                      for m in "DEFGHIJKLM"))
    details += table("## Matched effects when the same blueprint tokens are edited without retraining",
                     ["Model","Ablation","Velocity","Change from literal RMS"],
                     ([r["model"], ab, value(vals([r],"id",wording=ab)),
                       value([r["results"]["id"][ab]["change_from_literal_rms_mps"]])]
                     for r in main for ab in ("shuffle","remove_tokens","no_interface","head0","head1","head2","head3")
                     if ab in r["results"]["id"]))
    for stage in ("transfer","transfer-align","architecture","extras","paraphrase","long"):
        cohorts = groups(archives[stage], lambda r:(condition(r), r["steps"]))
        details += table(f"## {stage}",["Model strategy","Updates","ID","Friction extrapolation","Composition",
                                         "Quadratic","Spatial","Speed threshold","Train seconds"],
                         ([label,budget,*[value(vals(group,s)) for s in
                                          ("id","mu_outside","composition","quadratic","spatial","threshold")],
                           value((v["seconds_training"] for v in group),digits=1)]
                          for (label,budget),group in cohorts.items()))
    contrasts = []
    for a,b in (("F","E"),("F","L"),("H","G"),("J","I"),("J","H"),("E","D"),("I","E")):
        for split in ("id","mu_outside","composition","quadratic","spatial","threshold"):
            contrasts.append([f"{a} − {b}",split,value(paired(select(main,a),select(main,b),split),ci=True)])
    details += table("## Paired differences in one-second velocity error",["Contrast", "Split", "95% interval"], contrasts)
    for stage in ("scale", "passes"):
        source = archives[stage] + (main if stage == "scale" else [])
        group = groups([r for r in source if r["model"] in "EF"], lambda r:(r["model"],r["width"],r["sensory_families"]))
        details += table(f"## {stage} sample and capacity comparisons",
                         ["Model","Width","Unique sensory families","Sensory trajectories",
                          "Deployment parameters","Updates","Passes","ID","Friction extrapolation"],
                         ([key[0],key[1],key[2],v[0]["sensory_trajectories"],f'{v[0]["deployment_parameters"]:,}',
                            v[0]["steps"],v[0]["passes"],value(vals(v,"id")),value(vals(v,"mu_outside"))]
                          for key,v in sorted(group.items())))
    details += table("## Bidirectional trajectory retrieval",
                     ["Model","Text→video top 1","Video→text top 1","Paired informative top 1","Paired informative MRR"],
                     ([label, *[value((r["results"]["id"]["retrieval"][path][part] for r in group if
                                       r["results"]["id"].get("retrieval") and r["results"]["id"]["retrieval"][path]))
                                for path,part in (("text_to_video","top1"),("video_to_text","top1"),
                                                  ("paired_informative","top1"),("paired_informative","mrr"))]]
                      for label,group in groups([r for r in main+archives["architecture"] if r["model"] in "GHJ"],
                                                 condition).items()))
    details += table("## Gaussian marginal calibration",
                     ["Model","Familiar velocity NLL","Velocity 90% coverage","Mean velocity SD",
                      "Quadratic velocity NLL","Quadratic 90% coverage","Contradiction SD"],
                     ([m,*[value((r["results"][split]["calibration"][field][1] for r in grp))
                           if field!="coverage_position_velocity" else
                           value((r["results"][split]["calibration"][field]["90"][1] for r in grp))
                           for split,field in (("id","nll_position_velocity"),("id","coverage_position_velocity"),
                                               ("id","mean_std_position_velocity"),("quadratic","nll_position_velocity"),
                                               ("quadratic","coverage_position_velocity"))],
                       value((r["results"]["id"]["conflict"]["mean_std"][1] for r in grp if "conflict" in r["results"]["id"]))]
                      for m,grp in groups(archives["prob"],lambda r:r["model"]).items()))

    isolated = root / "novel_fixed_mass_replay.json"
    if isolated.exists():
        records = json.loads(isolated.read_text())
        sample_groups = groups(records, lambda r:(r["stage"],r["model"],r["strategy"],r["tag"]))
        for law in NOVEL:
            details += table(f"## Zero-shot {law} with mass held fixed",
                ["Stage","Model","Strategy","Variant","One-second velocity","Velocity change RMSE","Direction (%)"],
                ([*k, *[value((r["tests"][law][item][-1] * (100 if item=="cf_direction" else 1) for r in group))
                        for item in ("velocity_rmse_mps","cf_velocity_rmse_mps","cf_direction")]]
                 for k,group in sorted(sample_groups.items())))
    edits = root / "latent_and_force_edits.json"
    if edits.exists():
        measures = ("latent_midpoint_velocity_rmse", "literal_midpoint_velocity_rmse",
                    "fraction_monotonic_along_latent_path", "latent_delta_transfer_vs_literal_delta_rmse",
                    "force_reversal_velocity_delta_rmse", "force_reversal_correct_direction")
        details += table("## Continuous latent edits and force reversal",["Model", *measures],
                         ([m,*[value((r[key] for r in v)) for key in measures]]
                          for m,v in groups(json.loads(edits.read_text()),lambda r:r["model"]).items()))

    wording_replays = root / "explicit_and_generated_wording.json"
    if wording_replays.exists():
        entries = json.loads(wording_replays.read_text())
        details += table("## Explicit coupled-law sentence and validated teacher paraphrases",
                         ["Model", "Explicit stiction synergy RMSE", "Matched paraphrase examples",
                          "Literal velocity RMSE", "Paraphrase velocity RMSE"],
                         ([k, value((r["explicit_coupling_synergy_rmse"] for r in group)),
                           group[0]["paraphrase_trajectories"],
                           *[value((r["paraphrase_velocity_rmse"][wording] for r in group
                                    if "paraphrase_velocity_rmse" in r)) for wording in ("literal", "paraphrase")]]
                          for k,group in groups(entries,lambda r:r["model"]).items()))

    multi_dir = root / "multi"
    multi = [json.loads(p.read_text()) for p in sorted(multi_dir.glob("*-*.json"))]
    v16 = [json.loads(p.read_text()) for p in (root.parent / "neural_programs" / "multi").glob("G-100-*-s1400.json")]
    if multi:
        sets = groups(multi,lambda r:r["kind"])
        names = ("id","rewire","redirect_force","redirect_friction","ring3","disconnected3","chain4",
                 "chain5","chain6","chain8","ring6","star6","branched6","multiplex3","parameters")
        rows = [[kind, group[0]["parameters"], *[value((r["results"][s]["velocity_rmse_mps"][-1] for r in group))
                                                 for s in names]] for kind,group in sets.items()]
        if v16:
            rows.append(["V16 learned aggregation",v16[0]["parameters"],
                         *[value((r["benchmark"][s]["velocity_rmse_mps"][-1] for r in v16)) for s in names]])
        details += table("## Same-data multi-object pilot",["Model","Parameters",*names], rows)
        details += table("### Multi-object relational contrast", ["Model","Rewire Δv","Redirect force Δv","Redirect friction Δv"],
                         ([kind,*[value((r["results"][s]["cf_velocity_rmse_mps"][-1] for r in group)) for s in
                                   ("rewire","redirect_force","redirect_friction")]] for kind,group in sets.items()))
    return "\n".join((*details, ""))


def figures(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    main = read(root,"main")

    def save(fig,name):
        fig.savefig(root/name,dpi=165,facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(1,2,figsize=(10.8,4.2),layout="constrained")
    for m in "ABCEFGHIJL":
        fits = select(main,m)
        if not fits:
            continue
        for axis, label, fn in ((ax[0],"Training prediction loss", lambda record:record["train_losses"][1]),
                                (ax[1],"Validation prediction loss",lambda record:record["validation_loss"])):
            s = [r["step"] for r in fits[0]["curves"]]
            ys = np.asarray([[fn(r) for r in f["curves"]] for f in fits])
            axis.plot(s,ys.mean(0),label=m,color=COLORS[m])
            axis.set(title=label,xlabel="Optimizer steps",ylabel="Normalized MSE",yscale="log")
    ax[1].legend(ncol=2,frameon=False)
    save(fig,"training_validation.png")

    fig, ax = plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    cases=[(m,select(main,m)) for m in "BEFLGHIJ"]
    short={"B":"Numeric", "E":"Scratch", "F":"Qwen", "L":"Random teacher", "G":"Alignment",
           "H":"Qwen + alignment", "I":"Unified", "J":"Unified + Qwen"}
    for axis, split,title in zip(ax,("id","quadratic"),("Familiar physics","Quadratic drag held out of sensory data")):
        data=[(m, vals(g,split)) for m,g in cases if vals(g,split)]
        axis.bar(range(len(data)),[mean(v) for _,v in data], yerr=[np.std(v) for _,v in data],
                 color=[COLORS[m] for m,_ in data],capsize=3)
        axis.set(xticks=range(len(data)),xticklabels=[short[m] for m,_ in data],title=title,ylabel="20-step velocity RMSE (m/s)")
        axis.tick_params(axis="x", labelrotation=28)
        axis.grid(axis="y",alpha=.18)
    save(fig,"distillation_ablation.png")

    fig, ax = plt.subplots(figsize=(8.8,4),layout="constrained")
    for i,m in enumerate("GHJ"):
        group=select(main,m)
        vals_by_key=[]
        for key in ("text_to_video","video_to_text","paired_informative"):
            x=[r["results"]["id"]["retrieval"][key]["top1"] for r in group if r["results"]["id"].get("retrieval")]
            vals_by_key.append(mean(x) if x else 0)
        ax.bar(np.arange(3)+(i-1)*.22,vals_by_key,.21,label=m,color=COLORS[m])
    ax.set(xticks=range(3),xticklabels=("Description → trajectory","Trajectory → description","Within matched families"),
           ylabel="Top-1 accuracy",ylim=(0,1))
    ax.legend(frameon=False)
    save(fig,"cross_modal_retrieval.png")

    graph = root/"transfer"/"F-pre-17-w96-f100-s1800-geometry.npz"
    if not graph.exists():
        graph = root/"main"/"F-joint-17-w96-f100-s1800-geometry.npz"
    if graph.exists():
        with np.load(graph,allow_pickle=False) as blob:
            axes_names = (("teacher","Qwen"),("initial","Student at initialization"),
                          ("distilled","Student after text pretraining"),("representations","Student after dynamics training"))
            fig, axes = plt.subplots(2,2,figsize=(9.1,7.2),layout="constrained")
            friction = blob["numerical"][...,1].reshape(-1)
            for ax,(key,title) in zip(axes.flat,axes_names):
                x=blob[key]
                if not x.size:
                    continue
                x=x.reshape(len(friction),-1).astype(float)
                x=x-x.mean(0)
                u,s,_=np.linalg.svd(x,full_matrices=False)
                coords=u[:,:2]*s[:2]
                points=ax.scatter(coords[:,0],coords[:,1],c=friction,cmap="viridis",s=9,alpha=.55,vmin=.1,vmax=.4)
                ax.set(title=title,xlabel="PC 1",ylabel="PC 2")
            fig.colorbar(points,ax=list(axes.flat),label="Friction coefficient")
        save(fig,"latent_geometry.png")

    causal = root/"main"/"E-scratch-17-w96-f100-s1800-geometry.npz"
    if causal.exists():
        fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
        with np.load(causal,allow_pickle=False) as d:
            i,j=np.triu_indices(5,1)
            real=d["truth"][:,i,0,-1,1]-d["truth"][:,j,0,-1,1]
            pred=d["prediction"][:,i,0,-1,1]-d["prediction"][:,j,0,-1,1]
            r=max(abs(real).max(),abs(pred).max())
            ax[0].plot([-r,r],[-r,r],ls="--",lw=1,color="#747a80")
            ax[0].scatter(real.flatten(),pred.flatten(),s=8,alpha=.23,color=COLORS["E"])
        mods=["alt","order","held","words","irrelevant","conflict","shuffle","no_interface"]
        rows=[r for r in main if r["seed"]==17 and r["model"] in "EFH"]
        for offset,r in enumerate(rows):
            y=[r["results"]["id"].get(m,{}).get("change_from_literal_rms_mps",0) for m in mods]
            ax[1].barh(np.arange(len(mods))+(offset-1)*.23,y,.22,label=r["model"],color=COLORS[r["model"]])
        ax[0].set(xlabel="True one-second velocity change (m/s)",ylabel="Predicted change (m/s)",title="Matched blueprint swap")
        ax[1].set(yticks=np.arange(len(mods)),yticklabels=mods,xlabel="Change from literal prediction (m/s)",title="Frozen wording and interface edits")
        ax[1].legend(frameon=False)
        save(fig,"counterfactual_interventions.png")

    fig,axes=plt.subplots(1,2,figsize=(10.3,4),layout="constrained")
    for ax,stage in zip(axes,("scale","passes")):
        data=read(root,stage)+(main if stage=="scale" else [])
        for model in "EF":
            matches=groups([r for r in select(data,model) if r["width"]==96],lambda r:r["sensory_families"])
            points=[(n,mean(vals(grp,"id")),np.std(vals(grp,"id"))) for n,grp in sorted(matches.items())]
            if points:
                x,y,sd=zip(*points)
                ax.errorbar(x,y,yerr=sd,marker="o",capsize=2,color=COLORS[model],label=model)
        ax.set(xscale="log",xlabel="Unique sensory families",ylabel="20-step velocity RMSE (m/s)",
               title="Matched physical updates" if stage=="scale" else "Matched five family passes")
    axes[0].legend(frameon=False)
    save(fig,"sample_efficiency.png")

    fig,ax=plt.subplots(figsize=(7.8,4),layout="constrained")
    for model in "EF":
        data=[r for r in select(read(root,"scale")+main,model) if r["sensory_families"]==3200]
        families=groups(data,lambda r:r["deployment_parameters"])
        p=[(n,mean(vals(grp,"id")),np.std(vals(grp,"id"))) for n,grp in sorted(families.items())]
        if p:
            x,y,sd=zip(*p)
            ax.errorbar(x,y,yerr=sd,marker="o",color=COLORS[model],label=model)
    ax.set(xscale="log",xlabel="Deployed student parameters",ylabel="20-step velocity RMSE (m/s)")
    ax.legend(frameon=False)
    save(fig,"parameter_efficiency.png")

    isolated_file = root / "novel_fixed_mass_replay.json"
    if isolated_file.exists():
        isolated = json.loads(isolated_file.read_text())
        fig, ax = plt.subplots(figsize=(10.4,4.4),layout="constrained")
        for index, (phase, model, strategy, label) in enumerate((
                ("main","A","scratch","Images and actions"),
                ("main","E","scratch","Scratch text"),
                ("main","F","joint","Distilled, law in language"),
                ("transfer","F","strict","Distilled, law withheld"),
                ("transfer","F","unrelated","Unrelated teacher text"),
        )):
            rows = [r for r in isolated if (r["stage"],r["model"],r["strategy"],r["tag"]) ==
                    (phase,model,strategy,"")]
            if rows:
                v = np.asarray([[r["tests"][law]["cf_velocity_rmse_mps"][-1] for law in NOVEL]
                                 for r in rows])
                ax.bar(np.arange(3) + .155*(index-2),v.mean(0),.15,yerr=v.std(0),label=label,capsize=2)
        ax.set(xticks=range(3),xticklabels=("Quadratic drag","Spatial friction","Speed-threshold drag"),
               ylabel="Velocity-change RMSE (m/s)",title="Novel law edits with mass held fixed")
        ax.legend(ncol=2,frameon=False)
        save(fig,"novel_law_counterfactuals.png")

    prob=read(root,"prob")
    if prob:
        fig,ax=plt.subplots(figsize=(6.9,4.5),layout="constrained")
        levels=[50,80,90,95]
        ax.plot([.5,1],[.5,1],ls="--",lw=1,color="#747a80")
        for model in "ABEFN":
            fits=select(prob,model)
            y=[mean(r["results"]["id"]["calibration"]["coverage_position_velocity"][str(l)][1] for r in fits) for l in levels]
            ax.plot(np.array(levels)/100,y,marker="o",color=COLORS[model],label=model)
        ax.set(xlabel="Nominal coverage",ylabel="Empirical velocity coverage",title="Gaussian velocity calibration")
        ax.legend(frameon=False)
        save(fig,"probabilistic_calibration.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--no-plots",action="store_true")
    args=cli.parse_args()
    (args.root/"RESULTS.md").write_text(numerical(args.root))
    if not args.no_plots:
        figures(args.root)
