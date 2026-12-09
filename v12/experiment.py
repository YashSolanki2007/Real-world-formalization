"""Compare V10-style planning and frozen direct push policies across sizes."""
import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import multiprocessing
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v11.arm import MODEL_REVISION
from v11.control import Planner
from v11.experiment import CORRECTION_LIMIT, SEEDS, Policy, collect, difference, direct_moves, live_snapshot, reset, rollout, x_direct, x_rank
from v11.tasks import TRAIN

from .contact import FRICTION, HELD_FRICTION, TRAIN_FRICTION, ContactPanda, friction_cases, regular


WIDTHS = {"hybrid":94,"direct_15k":100,"direct_150k":366,"direct_1m":974,"direct_10m":3137}
BUFFER = 4
WORK_ENV = None
WORK_MODELS = None
WORK_SNAPSHOTS = None
SUITES = ("familiar","weighted","coupled","live_edit",*FRICTION)
EXTRA_CAPACITY_GAIN = .05


def fit(label, train, validation, seed, steps, device):
    torch.manual_seed(seed)
    rank = label=="hybrid"
    if rank:
        features,mask,selected = (torch.as_tensor(train[i],device=device) for i in (2,4,5))
        active = features[mask]
    else:
        features,selected,displacement = (torch.as_tensor(train[i],device=device) for i in (6,7,8))
        active = features
    width = WIDTHS[label]
    model = Policy(features.shape[-1],1 if rank else 7,width).to(device)
    model.mean.copy_(active.mean(0))
    model.std.copy_(active.std(0,unbiased=False).clamp_min(.004))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00015)
    nominal_cost_column = train[6].shape[-1]+4
    for _ in range(steps):
        batch = torch.randint(len(features),(96,),device=device)
        pred = model(features[batch])
        if rank:
            costs = features[batch,:,nominal_cost_column]/8+CORRECTION_LIMIT*pred.squeeze(-1).tanh()
            loss = F.cross_entropy((-costs/.022).masked_fill(~mask[batch],-torch.inf),selected[batch])
        else:
            choice = selected[batch]
            pushing = choice<2
            output = pred[:,3:].reshape(-1,2,2)[torch.arange(len(batch),device=device),choice.clamp_max(1)]
            error = F.smooth_l1_loss(output,displacement[batch],reduction="none").mean(-1)
            loss = F.cross_entropy(pred[:,:3],choice)+3*(error*pushing).sum()/pushing.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    model = model.cpu().eval().requires_grad_(False)
    if rank:
        valid = validation[2]
        total = valid[...,nominal_cost_column]/8+CORRECTION_LIMIT*np.tanh(model.predict(valid).squeeze(-1))
        chosen = np.where(validation[4],total,np.inf).argmin(axis=1)
        metric = {"validation_candidate_regret":float(validation[3][np.arange(len(chosen)),chosen].mean())}
    else:
        pred = model.predict(validation[6]); chosen = pred[:,:3].argmax(axis=1)
        metric = {"validation_push_choice_accuracy":float(np.mean(chosen==validation[7]))}
    return model,metric


def worker(assets):
    global WORK_ENV,WORK_MODELS,WORK_SNAPSHOTS
    torch.set_num_threads(1)
    WORK_ENV = ContactPanda(assets)
    WORK_MODELS = OrderedDict()
    WORK_SNAPSHOTS = {}


def load(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    model = Policy(checkpoint["inputs"],checkpoint["outputs"],checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False)


def evaluate_chunk(task):
    label,seed,path,cases = task
    model = None
    if path:
        if path not in WORK_MODELS:
            if len(WORK_MODELS)>=BUFFER:
                WORK_MODELS.popitem(last=False)
            WORK_MODELS[path] = load(path)
        model = WORK_MODELS[path]
    kind = label if label in ("nominal","hybrid") else "direct_push"
    rows = []
    for scene in cases:
        saved,start = None,None
        if scene.previous_goal is not None:
            if scene.identity not in WORK_SNAPSHOTS:
                WORK_SNAPSHOTS[scene.identity] = live_snapshot(WORK_ENV,scene)
            saved = WORK_SNAPSHOTS[scene.identity]
            if saved is not None:
                # Physics settings live on MjModel rather than in the data snapshot.
                reset(WORK_ENV,scene)
                start = hashlib.sha256(saved[0][0][0].tobytes()+saved[1].tobytes()).hexdigest()
        if scene.previous_goal is not None and saved is None:
            row = dict(scene=scene.identity,family=scene.family,success=0,safety_failure=0,steps=None,
                       pushes=None,post_edit_contact_verified=False)
        else:
            row = rollout(WORK_ENV,scene,kind,None if model is None else model.predict,saved)
        rows.append(dict(row,controller=label,seed=seed,phase_start_hash=start))
    return label,seed,rows


def evaluate(out, matrix, assets, cases, workers):
    tasks = [(label,seed,path,cases[start:start+8]) for label,seed,path in matrix for start in range(0,len(cases),8)]
    records = defaultdict(list)
    if workers==1:
        worker(assets)
        for name,seed,rows in map(evaluate_chunk,tasks):
            records[name,seed].extend(rows)
    else:
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn"),
                                 initializer=worker,initargs=(assets,)) as pool:
            for name,seed,rows in pool.map(evaluate_chunk,tasks,chunksize=1):
                records[name,seed].extend(rows)
    artifacts = Artifacts(out)
    result = defaultdict(list)
    for (label,seed),rows in records.items():
        if len(rows)!=len(cases) or len({r["scene"] for r in rows})!=len(cases):
            raise ValueError("Incomplete evaluation")
        artifacts.json(f"evaluation/{label}-{seed}.json",rows)
        result[label].extend(rows)
        print(label,seed,{key:round(summarize(group)["success"],3) for key,group in groups(rows).items()},flush=True)
    return dict(result)


def groups(rows):
    return {key:[r for r in rows if (r["family"] in TRAIN if key=="familiar" else r["family"]==key)] for key in SUITES}


def summarize(rows):
    succeeded = [row for row in rows if row["success"]]
    return {"success":len(succeeded)/len(rows),"unsafe":sum(row["safety_failure"] for row in rows),"episodes":len(rows),
            "mean_steps_on_success":float(np.mean([row["steps"] for row in succeeded])) if succeeded else None}


def check_pairs(rows, scenes, pairs):
    reference = {r["scene"]:r["phase_start_hash"] for r in rows["nominal"] if r["family"]=="live_edit"}
    if any(r["phase_start_hash"]!=reference[r["scene"]] for values in rows.values() for r in values if r["family"]=="live_edit"):
        raise ValueError("Controllers received different pre-edit physical histories")
    lookup = {scene.identity:scene for scene in scenes}
    for conditions in pairs.values():
        pair = [lookup[identity] for identity in conditions.values()]
        if len({(case.xy,case.goal,case.mass) for case in pair})!=1:
            raise ValueError("Matched friction controls differ beyond table friction")


def measure_timing(assets, matrix):
    torch.set_num_threads(1)
    env = ContactPanda(assets)
    cases = [c for c in regular("scale_development",8) if c.family in TRAIN[:2]]
    timing = {}
    for label,seed,path in matrix:
        if label in timing:
            continue
        model = None if path is None else load(path)
        measurements = []
        for case in cases:
            reset(env,case)
            planner = Planner(case.goal)
            previous = np.zeros(3,np.float32)
            for iteration in range(18):
                began = time.perf_counter_ns()
                if label=="nominal":
                    planner.options(env,0)
                elif label=="hybrid":
                    moves = planner.options(env,0)
                    if len(moves)>1:
                        prediction = model.predict(x_rank(env,case.goal,previous,planner,moves)).ravel()
                        np.argmin([m.cost for m in moves]+CORRECTION_LIMIT*np.tanh(prediction))
                else:
                    direct_moves(model.predict,x_direct(env,case.goal,previous))
                if iteration>=3:
                    measurements.append((time.perf_counter_ns()-began)/1e6)
        timing[label] = {"median_ms":float(np.median(measurements)),"p95_ms":float(np.quantile(measurements,.95))}
    return timing


def inspect_friction(env, cases):
    observed = {}
    for group in FRICTION:
        case = next(c for c in cases if c.family==group)
        reset(env,case)
        effective = [float(hit.friction[0]) for hit in env.data.contact
                     if env.table_id in (hit.geom1,hit.geom2) and (hit.geom1 in env.cube_geom or hit.geom2 in env.cube_geom)]
        if not effective or not np.allclose(effective,case.friction):
            raise ValueError(f"Table intervention ineffective for {group}")
        observed[group] = {"assigned":case.friction,"measured":effective[0]}
    return observed


def run(out, assets, mode, device, workers):
    torch.set_num_threads(min(6,workers))
    began = time.perf_counter()
    hardware = torch.cuda.get_device_name() if device=="cuda" else "Apple GPU (MPS)" if device=="mps" else "CPU"
    if device=="cuda" and "H200" not in hardware:
        raise RuntimeError(f"Expected one H200, got {hardware}")
    if device=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple Metal is unavailable")
    small = mode!="full"
    sizes = {"smoke":(3,2,2,2,10),"pilot":(20,6,12,8,1400),"full":(120,18,48,32,5000)}[mode]
    n_train,n_valid,n_test,n_contact,steps = sizes
    train_cases = regular("scale_train",n_train)
    validation_cases = regular("scale_validation",n_valid)
    standard = regular("scale_test",n_test)
    variation,pairs = friction_cases(n_contact)
    locked = standard+variation
    group_ids = [[case.identity for case in source] for source in (train_cases,validation_cases,locked)]
    if len(set(sum(group_ids,[])))!=sum(map(len,group_ids)):
        raise ValueError("Scene overlap between splits")
    artifacts = Artifacts(out)
    metadata = {"train":[asdict(q) for q in train_cases],"validation":[asdict(q) for q in validation_cases],
                "test":[asdict(q) for q in locked],"friction_pairs":pairs,
                "training_table_friction":TRAIN_FRICTION,"held_out_table_friction":HELD_FRICTION,
                "large_model_trigger":EXTRA_CAPACITY_GAIN,"large_model_trigger_suites":["coupled","live_edit"]}
    artifacts.json("protocol/scenes.json",metadata)
    physical_check = inspect_friction(ContactPanda(assets),variation)
    artifacts.json("protocol/friction_check.json",physical_check)
    print("Verified table friction",physical_check,flush=True)
    train,trials = collect(assets,train_cases,workers,ContactPanda)
    val,val_trials = collect(assets,validation_cases,workers,ContactPanda)
    stats = {"train_success":sum(q["success"] for q in trials),"train_attempts":len(trials),
             "validation_success":sum(q["success"] for q in val_trials),"validation_attempts":len(val_trials),
             "shared_action_steps":len(train[0]),"ranking_choices":len(train[2]),"push_labels":len(train[6]),"updates_per_fit":steps}
    print("Shared demonstrations",stats,flush=True)
    artifacts.json("training/teacher.json",{"summary":stats,"train":trials,"validation":val_trials})
    fits = {}
    matrix = [("nominal",0,None)]
    num_parameters = {"nominal":0}

    def train_label(label):
        records = []
        for seed in SEEDS[:1] if small else SEEDS:
            started = time.perf_counter()
            model,measures = fit(label,train,val,seed,steps,device)
            count = sum(p.numel() for p in model.parameters())
            variant = f"{label}-{seed}"
            data = dict(model=model.state_dict(),width=WIDTHS[label],inputs=len(model.mean),outputs=model.net[-1].out_features)
            saved = artifacts.tensor(f"checkpoints/{variant}.pt",data)
            fits[variant] = {"seed":seed,"parameters":count,"checkpoint":saved,"weights_hash":frozen_hash(model),
                             "seconds":time.perf_counter()-started,**measures}
            num_parameters[label] = count
            records.append((label,seed,str((out/saved["file"]).resolve())))
            print("Fitted",variant,count,flush=True)
        return records

    for name in (("hybrid","direct_15k") if mode=="smoke" else ("hybrid","direct_15k","direct_150k","direct_1m")):
        matrix.extend(train_label(name))
    rows = evaluate(out,matrix,assets,locked,workers)
    if "direct_1m" in rows:
        effect = {key:difference(groups(rows["direct_1m"])[key],groups(rows["direct_150k"])[key])
                  for key in ("coupled","live_edit")}
    else:
        effect = {}
    added = mode=="full" and any(v["delta"]>=EXTRA_CAPACITY_GAIN for v in effect.values())
    if added:
        extra = train_label("direct_10m")
        matrix.extend(extra)
        rows.update(evaluate(out,extra,assets,locked,workers))
    check_pairs(rows,locked,pairs)
    by_method = {name:groups(values) for name,values in rows.items()}
    results = {key:{name:{**summarize(parts[key]),"parameters":num_parameters[name]} for name,parts in by_method.items()}
               for key in SUITES}
    comparisons = {}
    for key in SUITES:
        comparisons[key] = {f"hybrid_minus_{method}":difference(by_method["hybrid"][key],parts[key])
                            for method,parts in by_method.items() if method!="hybrid"}
    timing = measure_timing(assets,matrix)
    summary = {"mode":mode,"device":hardware,"mujoco":mujoco.__version__,"model_revision":MODEL_REVISION,
               "training":stats,"fits":fits,"physical_verification":physical_check,"evaluation":results,
               "paired":comparisons,"one_million_vs_150k":effect,"ten_million_added":added,"decision_latency":timing,
               "elapsed_seconds":time.perf_counter()-began}
    artifacts.json("summary.json",summary)
    write_report(artifacts,summary)


def write_report(artifacts,s):
    lines = ["# Panda model scaling and table friction","",
             f"The study used {s['device']} for fitting and MuJoCo on CPU for closed-loop rollouts.","",
             "The hybrid ranks moves from the V10-style planner. Direct policies predict the object, displacement, or stop command from numeric goals and the same public observations. All methods share the same push executor. All learned methods imitate choices from the same successful expert demonstrations.","",
             "| Test | Controller | Parameters | Success | Safety failures | Trials |","| --- | --- | ---: | ---: | ---: | ---: |"]
    for key,group in s["evaluation"].items():
        for method,row in group.items():
            lines.append(f"| {key} | {method} | {row['parameters']:,} | {row['success']:.1%} | {row['unsafe']} | {row['episodes']} |")
    lines += ["", "The friction interventions change the cube-table contact coefficient. Initial positions, object masses, and goals are shared within each friction trio. The contact-history inputs record the previous push requested displacement, observed displacement, selected object, contact, and duration.","",
              "| Controller | Median decision latency | p95 decision latency |","| --- | ---: | ---: |"]
    for method,row in s["decision_latency"].items():
        lines.append(f"| {method} | {row['median_ms']:.3f} ms | {row['p95_ms']:.3f} ms |")
    lines += ["", "Timing uses one CPU thread, warm batch-one decisions, and shared simulator states. It includes geometric candidate generation where applicable and excludes physical execution.","",
              "The JSON summary records scene-paired intervals, mean completion steps among successful trials, and the 10M trigger decision. The fixed demonstration budget makes this a capacity comparison at that data budget.",""]
    artifacts.data("REPORT.md","\n".join(lines).encode())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",choices=("smoke","pilot","full"),required=True)
    parser.add_argument("--device",choices=("cpu","cuda","mps"),default="cuda")
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    run(args.out,args.assets,args.mode,args.device,args.workers)
