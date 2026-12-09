"""Paired Panda transfer study with direct and hybrid fits on an H200."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v5.artifacts import Artifacts
from v5.train import frozen_hash
from v6.interface import RULES

from .arm import MAX_DELTA, MODEL_REVISION, Panda, TABLE
from .control import Move, Planner, Push
from .tasks import TEST, TRAIN, scenes


STEPS = 340
BRANCH_LIMIT = 82
SEEDS = (1741, 2647, 3571)
DIRECT_INPUTS = 35
RANK_INPUTS = DIRECT_INPUTS+5+2*RULES
COST_COLUMN = DIRECT_INPUTS+4
CORRECTION_LIMIT = .065
WORKER_ENV = None


def reset(env, scene):
    env.reset(scene.xy,scene.friction,scene.mass)


def x_direct(env, goal, previous):
    return np.r_[env.observation(), goal.numeric(), previous/MAX_DELTA].astype(np.float32)


def x_rank(env, goal, previous, planner, moves):
    obs = x_direct(env,goal,previous)
    rules = planner.evaluate(env).records[0]
    compiled = np.r_[rules[:,2]*8,rules[:,8]]
    values = [np.r_[obs, move.delta*8, np.eye(2)[move.body], move.cost*8, compiled] for move in moves]
    return np.array(values,np.float32)


def failed(env):
    cubes = env.cubes
    return env.contact()[1] or bool(np.any(cubes[:,2]<TABLE-.01))


def branch_cost(env, planner, move):
    push = Push(env,move)
    for t in range(BRANCH_LIMIT):
        env.step(push.next(env))
        if failed(env):
            return .45+float(planner.evaluate(env).terminal_cost[0])
        if push.done:
            break
    return float(planner.evaluate(env).terminal_cost[0])+.016*(not push.contact)+.00012*t


def choose_teacher(env, planner, moves):
    saved = env.save()
    outcomes = []
    for move in moves:
        env.restore(saved)
        outcomes.append(branch_cost(env,planner,move))
    env.restore(saved)
    return int(np.argmin(outcomes)), np.array(outcomes,np.float32)


def rollout(env, scene, controller, outcome=None, saved=None, teacher=False, depth=2):
    planner = Planner(scene.goal,depth)
    if saved is None:
        reset(env,scene)
        previous = np.zeros(3,np.float32)
    else:
        snapshot, previous = saved
        env.restore(snapshot)
    direct_x, direct_y, rank_rows, skill_rows = [], [], [], []
    history = []
    trace = []
    push = None
    nominal_decisions = 0
    risky = False
    for tick in range(STEPS):
        if push is not None and push.done:
            env.observe_push(push)
        current = x_direct(env,scene.goal,previous) if controller in ("direct","direct_push") or teacher else None
        if controller=="direct":
            action = outcome(current[None])[0]*MAX_DELTA
            action *= min(1.,MAX_DELTA/max(1e-9,np.linalg.norm(action)))
        else:
            if push is None or push.done:
                moves = direct_moves(outcome,current) if controller=="direct_push" else planner.options(env,tick)
                chosen = 0
                if moves:
                    nominal_decisions += 1
                    if teacher and len(moves)>1 and nominal_decisions<=3:
                        features = x_rank(env,scene.goal,previous,planner,moves)
                        chosen, realized = choose_teacher(env,planner,moves)
                        rank_rows.append((features,realized,chosen))
                    elif controller=="hybrid" and len(moves)>1:
                        features = x_rank(env,scene.goal,previous,planner,moves)
                        correction = CORRECTION_LIMIT*np.tanh(outcome(features).ravel())
                        chosen = int(np.argmin([m.cost for m in moves]+correction))
                if teacher and (moves or push is not None or not skill_rows):
                    skill_rows.append((current, moves[chosen].body if moves else 2,
                                       moves[chosen].delta if moves else np.zeros(2,np.float32)))
                push = Push(env,moves[chosen]) if moves else None
            action = push.next(env) if push else np.zeros(3,np.float32)
        if teacher:
            direct_x.append(current)
            direct_y.append(action/MAX_DELTA)
        env.step(action)
        previous = action
        risky |= failed(env)
        meaning = planner.evaluate(env,tick)
        history.append(bool(meaning.success[0]))
        if teacher and risky:
            break
        if len(history)>=8 and all(history[-8:]) and (controller=="direct" or push is None or push.done):
            # Confirm the goal at a stationary arm before declaring success.
            if np.linalg.norm(previous)<.003:
                break
        if len(trace)<3 and (tick==0 or tick%100==0):
            trace.append(env.cubes[:,:2].tolist())
    success = len(history)>=8 and sum(history[-8:])>=7 and not risky
    row = {"scene":scene.identity,"family":scene.family,"success":int(success),"safety_failure":int(risky),
           "steps":tick+1,"pushes":nominal_decisions,"terminal_cost":float(meaning.terminal_cost[0]),
           "post_edit_contact_verified": saved is not None,"positions":trace+[env.cubes[:,:2].tolist()]}
    if teacher:
        return row,(np.ascontiguousarray(direct_x),np.ascontiguousarray(direct_y),rank_rows,skill_rows)
    return row


def direct_moves(policy, features):
    prediction = policy(features[None])[0]
    body = int(prediction[:3].argmax())
    if body==2:
        return []
    delta = prediction[3+2*body:5+2*body]*.10
    distance = float(np.linalg.norm(delta))
    if distance<.009:
        return []
    return [Move(body,delta*min(1.,.105/distance),0.)]


def live_snapshot(env, scene):
    reset(env,scene)
    planner = Planner(scene.previous_goal)
    push = None
    for tick in range(STEPS//2):
        if push is None or push.done:
            moves = planner.options(env,tick)
            push = Push(env,moves[0]) if moves else None
        action = push.next(env) if push else np.zeros(3,np.float32)
        env.step(action)
        if failed(env):
            return None
        if push and push.stage=="push" and env.contact()[0][push.move.body]:
            return env.save(),action.copy()
    return None


def train_worker(assets, environment=Panda):
    global WORKER_ENV
    WORKER_ENV = environment(assets)


def teacher_job(scene):
    return rollout(WORKER_ENV,scene,"nominal",teacher=True)


def collect(assets, case_list, workers, environment=Panda):
    if workers==1:
        train_worker(assets,environment)
        jobs = [teacher_job(scene) for scene in case_list]
    else:
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn"),
                                 initializer=train_worker,initargs=(assets,environment)) as pool:
            jobs = list(pool.map(teacher_job,case_list,chunksize=2))
    attempts = [row for row,_ in jobs]
    selected = [payload for row,payload in jobs if row["success"]]
    if not selected:
        raise RuntimeError("No successful arm demonstrations")
    x = np.concatenate([row[0] for row in selected])
    y = np.concatenate([row[1] for row in selected])
    labeled = [group for _,_,groups,_ in selected for group in groups]
    if not labeled:
        raise RuntimeError("No shared demonstrations with alternative candidate pushes")
    rank_x = np.zeros((len(labeled),4,labeled[0][0].shape[-1]),np.float32)
    rank_y = np.zeros((len(labeled),4),np.float32)
    rank_valid = np.zeros((len(labeled),4),bool)
    rank_choice = np.zeros(len(labeled),np.int64)
    for i,(features,cost,selected_move) in enumerate(labeled):
        count = len(cost)
        rank_x[i,:count] = features
        rank_y[i,:count] = cost-cost.min()
        rank_valid[i,:count] = True
        rank_choice[i] = selected_move
    skills = [group for _,_,_,payload in selected for group in payload]
    skill_x = np.stack([x for x,_,_ in skills])
    skill_body = np.array([body for _,body,_ in skills],np.int64)
    skill_delta = np.stack([d for _,_,d in skills]).astype(np.float32)/.10
    return (x,y,rank_x,rank_y,rank_valid,rank_choice,skill_x,skill_body,skill_delta), attempts


class Policy(nn.Module):
    def __init__(self, inputs, outputs, width):
        super().__init__()
        self.register_buffer("mean",torch.zeros(inputs))
        self.register_buffer("std",torch.ones(inputs))
        self.net = nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,outputs))

    def forward(self,x):
        return self.net(((x-self.mean)/self.std).clamp(-12,12))

    @torch.inference_mode()
    def predict(self, x):
        return self(torch.as_tensor(x)).numpy()


def fit(mode, train, validation, seed, updates, device):
    torch.manual_seed(seed)
    model = {"direct":lambda:Policy(DIRECT_INPUTS,3,106),"direct_push":lambda:Policy(DIRECT_INPUTS,7,104),
             "hybrid":lambda:Policy(RANK_INPUTS,1,98)}[mode]()
    model = model.to(device)
    direct_x,direct_y,rank_x,_,rank_valid,rank_choice,skill_x,skill_body,skill_delta = train
    if mode=="direct":
        x,y = (torch.as_tensor(a,device=device) for a in (direct_x,direct_y))
        active = x
    elif mode=="direct_push":
        x,y,delta = (torch.as_tensor(a,device=device) for a in (skill_x,skill_body,skill_delta))
        active = x
    else:
        x,y,valid = (torch.as_tensor(a,device=device) for a in (rank_x,rank_choice,rank_valid))
        active = x[valid]
    model.mean.copy_(active.mean(0))
    model.std.copy_(active.std(0,unbiased=False).clamp_min(.004))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(updates):
        batch = torch.randint(len(x),(192 if mode=="direct" else 96,),device=device)
        pred = model(x[batch])
        if mode=="direct":
            weight = 1+1.5*(y[batch].norm(dim=1)>.15).float()
            loss = (F.smooth_l1_loss(pred,y[batch],reduction="none").mean(1)*weight).mean()
        elif mode=="direct_push":
            body=y[batch]
            take=body<2
            proposed=pred[:,3:].reshape(-1,2,2)[torch.arange(len(batch),device=device),body.clamp_max(1)]
            motion=F.smooth_l1_loss(proposed,delta[batch],reduction="none").mean(-1)
            loss=F.cross_entropy(pred[:,:3],body)+3*(motion*take).sum()/take.sum().clamp_min(1)
        else:
            total = x[batch,:,COST_COLUMN]/8+CORRECTION_LIMIT*pred.squeeze(-1).tanh()
            logits = (-total/.022).masked_fill(~valid[batch],-torch.inf)
            loss = F.cross_entropy(logits,y[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.cpu().eval().requires_grad_(False)
    val = validation
    if mode=="direct":
        metric = {"validation_action_mae_m": float(np.abs(model.predict(val[0])-val[1]).mean()*MAX_DELTA)}
    elif mode=="direct_push":
        pred=model.predict(val[6])
        metric={"validation_selected_object_accuracy":float(np.mean(pred[:,:3].argmax(axis=1)==val[7]))}
    else:
        total = val[2][...,COST_COLUMN]/8+CORRECTION_LIMIT*np.tanh(model.predict(val[2]).squeeze(-1))
        choice = np.where(val[4],total,np.inf).argmin(axis=1)
        metric = {"validation_candidate_regret": float(val[3][np.arange(len(choice)),choice].mean())}
    return model,metric


def outcome_summary(rows):
    n = len(rows)
    return {"success":sum(row["success"] for row in rows)/n,"unsafe":sum(row["safety_failure"] for row in rows),
            "episodes": n,"live_contact_verified": sum(row["post_edit_contact_verified"] for row in rows)}


def difference(left,right):
    seeds = sorted({row["seed"] for row in left})
    refs = defaultdict(dict)
    for row in right:
        refs[row["seed"]][row["scene"]]=row["success"]
    values = []
    for seed in seeds:
        evaluations = {row["scene"]:row["success"] for row in left if row["seed"]==seed}
        baseline = refs[seed] if seed in refs else refs[0]
        if baseline.keys()!=evaluations.keys():
            raise ValueError("Different scenes in paired comparison")
        values.append([evaluations[k]-baseline[k] for k in sorted(baseline)])
    y = np.array(values)
    ns,nc = y.shape
    rng=np.random.default_rng(51612)
    boot=y[rng.integers(ns,size=(3000,ns,1)),rng.integers(nc,size=(3000,1,nc))].mean((1,2))
    return {"delta":float(y.mean()),"95%_interval":np.quantile(boot,[.025,.975]).tolist()}


def buckets(rows):
    return {"familiar":[row for row in rows if row["family"] in TRAIN],
            **{k:[row for row in rows if row["family"]==k] for k in TEST if k not in TRAIN}}


def report(out, result):
    art = Artifacts(out)
    art.json("summary.json",result)
    lines = ["# Panda arm blueprint transfer","",
             f"The {result['mode']} ran with {result['device']} for neural training and MuJoCo CPU physics.","",
             f"The single-cube engineering gate passed {result['gate']['passed']}/{result['gate']['total']} placements.","",
             "All policies used the same bounded Cartesian servo and state observations. The direct controller predicted Cartesian commands. The direct push controller predicted the object and displacement without search, then used the shared geometric push procedure. The hybrid retained V10 candidate generation and learned to select the demonstrated candidate. The shared expert demonstrations used simulator branches to choose moves. The learned controllers used observations and goal inputs at test time.","",
             "| Test | Controller | Neural parameters | Success | Safety failures | Trials |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for suite,group in result.get("evaluation",{}).items():
        for name,row in group.items():
            lines.append(f"| {suite} | {name} | {row['parameters']:,} | {row['success']:.1%} | {row['unsafe']} | {row['episodes']} |")
    if "evaluation" in result:
        lines.extend(("", "A live edit is triggered during measured pusher contact. Each controller starts that phase from the same simulator snapshot after a shared nominal prefix. An unavailable contact prefix counts as a failed trial.",
                      "", "Safety failures cover arm-table or unintended arm-object contact and dropped cubes at the sampled control steps. Success requires seven of the final eight goal checks and zero observed safety failures.",
                      "", "The JSON summary contains scene-paired estimates and three-seed intervals for the full run. Pilot intervals only sample scenes."))
    art.data("REPORT.md",("\n".join(lines)+"\n").encode())


def run(out, assets, mode, device, workers):
    torch.set_num_threads(2)
    start = time.perf_counter()
    gpu = torch.cuda.get_device_name() if device=="cuda" else "CPU smoke check"
    if device=="cuda" and "H200" not in gpu:
        raise RuntimeError(f"Expected one H200, got {gpu}")
    env = Panda(assets)
    art = Artifacts(out)
    n_gate = 5 if mode=="smoke" else 18
    gate = [rollout(env,scene,"nominal") for name in TRAIN[:2] for scene in scenes("development",name,n_gate)]
    pass_gate = sum(row["success"] for row in gate)
    result = {"mode":mode,"device":gpu,"mujoco":mujoco.__version__,"panda_revision":MODEL_REVISION,
              "search_depth":2,"arm_horizon_ticks":STEPS,"control_step_seconds":.04,
              "gate":{"passed":pass_gate,"total":len(gate),"minimum_fraction":.85}}
    art.json("protocol/gate.json",gate)
    print("Arm engineering gate",pass_gate,"/",len(gate),flush=True)
    if pass_gate/len(gate)<.85:
        report(out,result)
        raise RuntimeError("Arm pushing failed the engineering gate")
    train_count,val_count,test_count,updates = {"smoke":(3,2,2,10),"pilot":(22,6,12,1400),"full":(90,16,48,4500)}[mode]
    train_scenes = [scene for family in TRAIN for scene in scenes("train",family,train_count)]
    val_scenes = [scene for family in TRAIN for scene in scenes("validation",family,val_count)]
    locked_split = "full_locked" if mode=="full" else "locked"
    locked = [scene for family in TEST for scene in scenes(locked_split,family,test_count)]
    groups = {"train":[x.identity for x in train_scenes],"validation":[x.identity for x in val_scenes],"locked":[x.identity for x in locked]}
    if sum(map(len,groups.values()))!=len(set(sum(groups.values(),[]))):
        raise ValueError("Scene key repeats between splits")
    art.json("protocol/scenes.json",groups)
    train, train_rows = collect(assets,train_scenes,workers)
    validation, val_rows = collect(assets,val_scenes,workers)
    result["data"] = {"train_success":sum(q["success"] for q in train_rows),"train_attempts":len(train_rows),
                      "validation_success":sum(q["success"] for q in val_rows),"validation_attempts":len(val_rows),
                      "shared_actions":len(train[0]),"candidate_groups":len(train[2]),"push_choices":len(train[6]),"updates":updates}
    art.json("training/teacher.json",{"train":train_rows,"validation":val_rows,"summary":result["data"]})
    print("Demonstrations collected",result["data"],flush=True)
    snapshots = {scene.identity:live_snapshot(env,scene) for scene in locked if scene.family=="live_edit"}
    result["actual_live_edits"] = sum(x is not None for x in snapshots.values())

    def evaluate(name,seed,model=None):
        rows = []
        for scene in locked:
            saved = snapshots.get(scene.identity)
            if scene.family=="live_edit" and saved is None:
                row = {"scene":scene.identity,"family":scene.family,"success":0,"safety_failure":0,"post_edit_contact_verified":False}
            else:
                row = rollout(env,scene,name,None if model is None else model.predict,saved)
            rows.append(dict(row,seed=seed,controller=name))
        art.json(f"evaluation/{name}-{seed}.json",rows)
        print(name,seed,{k:round(outcome_summary(v)["success"],3) for k,v in buckets(rows).items()},flush=True)
        return rows

    evaluated = {"nominal":evaluate("nominal",0),"direct":[],"direct_push":[],"hybrid":[]}
    fits = {}
    sizes = {"nominal":0}
    for seed in SEEDS if mode=="full" else SEEDS[:1]:
        for name in ("direct","direct_push","hybrid"):
            before = time.perf_counter()
            model, metrics = fit(name,train,validation,seed,updates,device)
            identity = frozen_hash(model)
            sizes[name] = sum(p.numel() for p in model.parameters())
            file = art.tensor(f"checkpoints/{name}-{seed}.pt",{"model":model.state_dict(),"parameters":sizes[name]})
            fits[f"{name}-{seed}"] = {"sha256":identity,"file":file,"seconds":time.perf_counter()-before,"parameters":sizes[name],**metrics}
            evaluated[name].extend(evaluate(name,seed,model))
            if frozen_hash(model)!=identity:
                raise ValueError("Frozen evaluator changed the weights")
    if any(abs(sizes[name]-sizes["hybrid"])/sizes["hybrid"]>.04 for name in ("direct","direct_push")):
        raise ValueError("Learned baselines have mismatched capacities")
    grouped={name:buckets(rows) for name,rows in evaluated.items()}
    result["fits"] = fits
    result["evaluation"] = {key:{name:dict(outcome_summary(value[key]),parameters=sizes[name]) for name,value in grouped.items()}
                             for key in grouped["nominal"]}
    result["paired"] = {key:{f"{left}_minus_{right}":difference(grouped[left][key],grouped[right][key])
                             for left,right in (("direct","nominal"),("direct_push","nominal"),("hybrid","nominal"),("hybrid","direct"),("hybrid","direct_push"))}
                         for key in grouped["nominal"]}
    result["elapsed_seconds"] = time.perf_counter()-start
    report(out,result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("smoke","pilot","full"),required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    run(args.out,args.assets,args.mode,args.device,args.workers)
