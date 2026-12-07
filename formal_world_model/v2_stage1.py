"""Stage 1 smoke and controlled latent-physics diagnostic."""
from io import BytesIO
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from .environment import Action, layout_from_seed
from .strategy import HOLDOUT, TRAIN
from .v2_environment import UncertainWorld, make_world
from .v2_model import PhysicsModel, Policy, abstract_kl, expected, instruction, observation_row, reverse_kl, task_features
from .v2_protocol import (OUTCOMES, Phase, Program, formal_tables, parse_program,
                          phase, simulation_scope, verification)


def integrity():
    program = Program(next(iter(TRAIN.values())))
    assert parse_program(program.emit()) == program
    with simulation_scope("test"):
        layout = layout_from_seed(713)
        a = UncertainWorld(layout,96,.3)
        b = UncertainWorld(layout,96,.3)
        assert a.observable() == b.observable()
        probs = a.movement_distribution()
        assert np.isclose(probs.sum(),1) and np.isclose(probs[0],.7)
        alternate = UncertainWorld(layout,96,.3,held_out=True)
        assert a.observable() == alternate.observable()
        assert not np.allclose(a.movement_distribution(),alternate.movement_distribution())
        assert phase(a.observable(),program) in (Phase.APPROACH,Phase.ACQUIRE)
        for k in range(18):
            action = k%7
            assert a.step(action,program) == b.step(action,program)
        certain = UncertainWorld(layout,96,0)
        assert np.array_equal(certain.movement_distribution(),[1,0,0,0,0])
    prior = a.observable()
    class Probe:
        @property
        def deposited(self):
            a.step(0,program)
        @property
        def initial_count(self):
            return prior.initial_count
    for violation in (lambda: a.step(0,program),lambda: formal_tables(Probe(),program)):
        try:
            violation()
        except RuntimeError as error:
            assert "Unauthorized privileged" in str(error)
        else:
            raise AssertionError("Unprivileged simulator call succeeded")
    s,g,invalid = formal_tables(prior,program)
    assert s.shape==(4,OUTCOMES) and g.shape==invalid.shape==(OUTCOMES,)
    synthetic = torch.zeros(2,7,OUTCOMES,requires_grad=True)
    w = torch.from_numpy(np.stack([s[3]]*2))
    q = expected(synthetic,w).softmax(-1)
    action = torch.zeros(2,7,requires_grad=True)
    (reverse_kl(action,q)+abstract_kl(action,synthetic,q,torch.from_numpy(np.stack([g]*2)))).backward()
    assert synthetic.grad is None and torch.allclose(q.sum(-1),torch.ones(2))
    return {"simulator_guard": True, "hidden_parameter_isolation": True, "reproducibility": True,
            "normalization": True, "detached_kl": True, "typed_round_trip": True}


def generate(episodes,seed,held,uncertain_only=False):
    plans = [Program(s) for name,s in (HOLDOUT if held else TRAIN).items() if "near" not in name]
    rng = np.random.default_rng(seed)
    levels = (.3,.4) if uncertain_only else (0,.1,.2,.3)
    rows = []
    states = []
    signatures = set()
    with simulation_scope("data"):
        for i in range(episodes):
            setting = plans[i%len(plans)]
            level = levels[i%len(levels)]
            layout_seed = int(rng.integers(2**61))
            world = make_world(layout_seed,level,held_out=held)
            observation = world.observable()
            signature = (observation.terrain,observation.surface,observation.objects,observation.agent)
            assert signature not in signatures
            signatures.add(signature)
            history = []
            behavior = i % 5
            for step in range(46):
                row = observation_row(observation,history)
                teacher = world.teacher(setting)
                u = rng.random()
                explore = behavior==0 or u < (.32 if behavior<3 else .12)
                if explore:
                    action = int(rng.choice((0,1,2,3,4,5,6),p=(.19,.19,.19,.19,.12,.08,.04)))
                else:
                    action = teacher
                new, event = world.step(action,setting,uniform=rng.random())
                row["action"],row["event"],row["expert"] = action,event,teacher
                row["goals"] = np.asarray(task_features(observation,setting),np.float32)
                row["instruction"] = instruction(setting,"C")
                row["episode"] = i
                row["noise"] = float(level)
                history.append((action+1,observation.surface[observation.agent]+1,event+1))
                rows.append(row)
                observation = new
                if verification(observation,setting)[1]:
                    break
            states.append((layout_seed,level,setting))
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]},signatures,states


def device_data(arrays,device):
    return {k:torch.as_tensor(x,device=device) for k,x in arrays.items()}


def subset(data,index):
    return {k:v[index] for k,v in data.items() if k not in ("episode","noise")}


def draw_levels(model, data, label):
    levels = {"1":(1,False),"4":(4,False),"8":(8,False),"16":(16,False),"32":(32,False),
              "removed":(0,False),"shuffled":(32,True)}
    record, vectors = {}, {}
    with torch.inference_mode():
        for name,(history,shuffle) in levels.items():
            p = []
            for i0 in range(0,len(data["action"]),384):
                batch = subset(data,slice(i0,i0+384))
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z = model.encode(batch,history,shuffle)
                    scores = model.dynamics(z,batch["action"])
                p.append(scores.float().softmax(-1))
            p = torch.cat(p)
            y = data["event"].long()
            nll = -p[torch.arange(len(y),device=p.device),y].clamp_min(1e-12).log()
            vectors[name] = nll.cpu().numpy()
            collision_mask = torch.tensor([(i<36 and bool(i&1)) for i in range(OUTCOMES)],device=p.device)
            actual = collision_mask[y].float()
            hazard = p[:,collision_mask].sum(dim=-1)
            confidence,pred = p.max(dim=-1)
            accuracy = (pred==y).float()
            bins = (confidence*10).long().clamp(0,9)
            ece = 0.0
            for i in range(10):
                elems = bins==i
                if elems.any():
                    ece += float(elems.float().mean()*(confidence[elems].mean()-accuracy[elems].mean()).abs())
            record[name] = {"nll":float(nll.mean()),"accuracy":float(accuracy.mean()),"ece10":ece,
                            "collision_brier":float((hazard-actual).square().mean())}
    episode = data["episode"].cpu().numpy()
    delta = vectors["32"]-vectors["1"]
    by_episode = np.asarray([delta[episode==i].mean() for i in np.unique(episode)])
    index = np.random.default_rng(970).integers(0,len(by_episode),size=(2000,len(by_episode)))
    ci = np.quantile(by_episode[index].mean(axis=1),(.025,.975))
    return {"split":label,"metrics":record,"history32_minus_1_nll":[float(by_episode.mean()),*ci.tolist()],
            "examples":len(data["action"]),"episodes":len(by_episode)}


@torch.inference_mode()
def rollouts(core,head,cases,device):
    inv = ("U","Lightweight","Neural","Prediction+uniform","ConstraintHybrid","ProcessHybrid","Oracle")
    batch_size = len(cases)
    uniforms = np.random.default_rng(8542).random((96,batch_size,2))
    summaries = {}
    for mode in inv:
        world, observations, histories = [],[],[[] for _ in cases]
        with simulation_scope("execute"):
            world = [make_world(seed,r,held_out=True) for seed,r,program in cases]
            observations = [w.observable() for w in world]
        steps = [0]*batch_size
        active = list(range(batch_size))
        for tick in range(96):
            if not active:
                break
            if mode=="Oracle":
                with simulation_scope("oracle"):
                    actions = [world[i].teacher(cases[i][2],oracle=True) for i in active]
            elif mode=="U":
                actions = [int(uniforms[tick,i,1]*7) for i in active]
            else:
                representations = [observation_row(observations[i],histories[i]) for i in active]
                batch = device_data({k:np.stack([row[k] for row in representations]) for k in representations[0]},device)
                goal = torch.as_tensor(np.asarray([task_features(observations[i],cases[i][2]) for i in active]),
                                       device=device,dtype=torch.float32)
                words = torch.as_tensor(np.stack([instruction(cases[i][2],"C") for i in active]),device=device)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z = core.encode(batch,32)
                    logits = head(z,goal,words,"C").float()
                    prediction = core.dynamics(z)
                if mode=="Lightweight":
                    # With no action-to-event model, all actions receive the same expected formal score.
                    actions = [int(uniforms[tick,i,1]*7) for i in active]
                elif mode=="Neural":
                    actions = logits.argmax(-1).tolist()
                else:
                    level = 1 if mode=="ConstraintHybrid" else 3
                    score = torch.as_tensor(np.stack([formal_tables(observations[i],cases[i][2])[0][level]
                                                      for i in active]),device=device)
                    adjustment = expected(prediction,score)
                    policy = adjustment if mode=="Prediction+uniform" else logits+adjustment
                    actions = policy.argmax(-1).tolist()
            following = []
            for i,a in zip(active,actions):
                before = observations[i]
                with simulation_scope("execute"):
                    obs,event = world[i].step(a,cases[i][2],uniform=uniforms[tick,i,0])
                histories[i].append((a+1,before.surface[before.agent]+1,event+1))
                observations[i] = obs
                steps[i] += 1
                if not verification(obs,cases[i][2])[1]:
                    following.append(i)
            active = following
        outcomes = [verification(o,case[2]) for o,case in zip(observations,cases)]
        summaries[mode] = {"success_count":sum(x[0] for x in outcomes),"goal_count":sum(x[1] for x in outcomes),
                           "violations":sum(x[2] for x in outcomes),"episodes":batch_size,
                           "mean_steps":float(np.mean(steps))}
    return summaries


def run():
    started = time.perf_counter()
    checks = integrity()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    torch.manual_seed(1701)
    device = torch.device("cuda")
    training,a,_ = generate(420,84012,False)
    known,b,_ = generate(74,95012,False,True)
    held,c,cases = generate(74,98092,True,True)
    assert not(a&b or a&c or b&c)
    checks["held_out_layout_integrity"] = True
    datatime = time.perf_counter()-started
    training,known,held = (device_data(x,device) for x in (training,known,held))
    core,head = PhysicsModel().to(device),Policy().to(device)
    opt = torch.optim.AdamW(list(core.parameters())+list(head.parameters()),lr=4e-4,fused=True)
    t0 = time.perf_counter()
    final = None
    for i in range(420):
        idx = torch.randint(len(training["action"]),(256,),device=device)
        b = subset(training,idx)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z = core.encode(b,(32,32,32,16,8,4,1)[i%7])
            physical = core.dynamics(z,b["action"])
            intent = head(z,b["goals"],b["instruction"],"C")
        dynamics = F.cross_entropy(physical.float(),b["event"].long())
        imitation = F.cross_entropy(intent.float(),b["expert"].long())
        total = dynamics+imitation
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(core.parameters())+list(head.parameters()),1.0)
        opt.step()
        if i in (0,99,199,319,419):
            final = [float(total),float(dynamics),float(imitation),float(grad)]
            print("V2_SMOKE_TRAIN",i+1,final,flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-t0
    checkpoint = BytesIO()
    torch.save({"core":core.state_dict(),"head":head.state_dict()},checkpoint)
    checkpoint.seek(0)
    saved = torch.load(checkpoint,map_location=device,weights_only=True)
    core.load_state_dict(saved["core"],strict=True)
    head.load_state_dict(saved["head"],strict=True)
    core.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    checks["checkpoint_round_trip_ram"] = True
    checks["frozen_eval"] = all(not x.requires_grad for x in list(core.parameters())+list(head.parameters()))
    calibration = [draw_levels(core,known,"new-layout seen-family"),draw_levels(core,held,"new-layout unseen-family")]
    pilot = rollouts(core,head,cases[:32],device)
    verdict = {"checks":checks,"data_seconds":datatime,"training_seconds":seconds,
               "gpu":torch.cuda.get_device_name(),"job":os.getenv("SLURM_JOB_ID"),
               "parameters":sum(x.numel() for x in list(core.parameters())+list(head.parameters())),
               "training_episodes":420,"training_transitions":len(training["action"]),
               "steps":420,"examples_per_second":420*256/seconds,"last_losses":final,
               "calibration":calibration,"rollout_smoke":pilot,"wall_seconds":time.perf_counter()-started}
    print("V2_SMOKE_RESULT "+json.dumps(verdict,allow_nan=False),flush=True)
    return verdict


if __name__=="__main__":
    run()
