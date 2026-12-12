"""Supervised neural task-management pilots on encoded flat programs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from flax import linen as nn, serialization
import jax
import jax.numpy as jp
import numpy as np
import optax

from v24.actors import actor
from v24.benchmark import course, score
from v24.dsl import compile_program
from v24.geometry import command, goal_features, relative
from v24.native import DT, Simulator
from v24.runtime import Runtime

CAP = 20
KIND = {"Move": 0, "Turn": 1, "Face": 1, "Stand": 2}


class TaskPolicy(nn.Module):
    motor: bool

    @nn.compact
    def __call__(self, local, program):
        context = nn.silu(nn.Dense(40)(program))
        x = jp.concatenate((local, context), axis=-1)
        x = nn.silu(nn.Dense(112)(x))
        x = nn.silu(nn.Dense(112)(x))
        change = nn.Dense(1)(x).squeeze(-1)
        action = jp.tanh(nn.Dense(12)(x)) if self.motor else jp.zeros((*x.shape[:-1], 12))
        return change, action


def tape(code, points):
    out = np.zeros((CAP, 7), dtype=np.float32)
    for i, skill in enumerate(code):
        out[i, KIND[skill.name]] = 1.
        if skill.name in ("Move", "Face"):
            out[i, 3:5] = points[skill.value]
        else:
            out[i, 5] = skill.value
        out[i, 6] = skill.speed
    return out.ravel()


def local_features(observed, error, skill, speed, age, idx, remaining, duration):
    return np.concatenate((goal_features(observed.proprio, error, np.asarray(skill), np.asarray(speed)),
                           np.array((observed.height, observed.up, age*DT, idx/CAP, remaining/CAP,
                                     duration), dtype=np.float32))).astype(np.float32)


def apply_controller(motor, instructor, physical, err, sk, speed):
    residual = np.asarray(instructor(goal_features(physical, err, sk, speed))) if instructor else None
    commands = command(err, sk, speed, residual).astype(np.float32)
    return np.asarray(motor(np.concatenate((physical, commands), axis=1)))


def rollout(sim, trials, motor, instructor, *, policy=None, direct=False, threshold=0.):
    codes = [compile_program(t.source, t.points) for t in trials]
    if any(len(c)>CAP or any(s.name not in KIND for s in c) for c in codes):
        raise ValueError("Task baseline pilots use flat action sequences of up to 20 tokens.")
    n = len(trials)
    data = [sim.new(t.seed, t.yaw) for t in trials]
    runtimes = [Runtime(c, t.points) for c, t in zip(codes,trials)]
    program = np.stack([tape(code, trial.points) for code, trial in zip(codes,trials)])
    previous = last = np.zeros((n,12), np.float32)
    rollouts = [[] for _ in trials]
    for tick in range(8200 if policy is not None else 1600):
        samples = [sim.sense(d,p) for d,p in zip(data,previous)]
        inputs, errors, flags, rates, motions = [], [], [], [], []
        advance = np.zeros(n)
        for i, (state, code, x) in enumerate(zip(runtimes,codes,samples)):
            index = len(state.completed)
            if policy is None:
                prior = state.active
                prior_goal = state.goal
                req = state.update(x)
                transition = len(state.completed) > index
                if transition:
                    advance[i] = 1.
                active = prior if transition else state.active
                goal = prior_goal if transition else state.goal
                on = req is not None
            else:
                if x.fallen:
                    state.status = "fall"
                if index == len(code) and state.status == "running":
                    state.status = "finished"
                if state.active is None and state.status == "running":
                    state.start(code[index],x)
                active, goal = state.active, state.goal
                on = state.status == "running"
            if active is None:
                err, skill, speed, duration = np.zeros(3), 2, 0., 0.
            else:
                err, skill, speed = relative(x.pose, goal), KIND[active.name], active.speed
                duration = active.value if active.name == "Stand" else 0.
            age = state.completed[-1][1] if advance[i] else state.age
            inputs.append(local_features(x, err, skill, speed, age,index,len(code)-index,duration))
            if policy is None and req is not None:
                err, skill, speed = relative(x.pose, req.goal), req.skill, req.speed
            errors.append(err)
            flags.append(skill)
            rates.append(speed)
            motions.append(on)
        if not any(motions):
            break
        local, error = np.asarray(inputs), np.asarray(errors,np.float32)
        flag, velocity = np.asarray(flags), np.asarray(rates,dtype=np.float32)
        algorithm = apply_controller(motor,instructor,np.stack([s.proprio for s in samples]),error,flag,velocity)
        if policy is not None:
            logits, predicted = map(np.asarray, policy(local, program))
            decisions = logits > threshold
            for i, (state, x) in enumerate(zip(runtimes,samples)):
                if state.status != "running":
                    continue
                state.age += 1
                if decisions[i]:
                    state.completed.append((state.active.name,state.age,x.pose.tolist(), state.goal.tolist(),0.,0.,state.initial_pose.tolist()))
                    state.active = None
                elif state.age > 480:
                    state.status = "task_timeout"
            if direct:
                algorithm = predicted
        else:
            for i in range(n):
                if motions[i] or advance[i]:
                    # The last action on a completed skill is excluded from joint-action imitation.
                    rollouts[i].append((local[i], program[i], advance[i], algorithm[i], float(not advance[i])))
        for i, on in enumerate(motions):
            if on:
                sim.step(data[i],algorithm[i])
        previous,last=last,algorithm
    rows = [score(t,m) for t,m in zip(trials,runtimes)]
    return rows, [row for history in rollouts for row in history], [m.status for m in runtimes]


def fit(model, data, seed, updates):
    raw = [jp.asarray(np.stack(x)) for x in zip(*data)]
    x, tape_x, label, joints, mask = raw
    key = jax.random.PRNGKey(seed)
    params = model.init(key, x[:1], tape_x[:1])
    optimizer = optax.adam(.00065)
    opt = optimizer.init(params)
    pos = np.flatnonzero(np.asarray(label) > .5)
    neg = np.flatnonzero(np.asarray(label) < .5)
    if len(pos)<10:
        raise ValueError("Too few expert transition labels.")
    pos, neg = jp.asarray(pos), jp.asarray(neg)

    def loss(p, b):
        guess, motors = model.apply(p,x[b],tape_x[b])
        trans = optax.sigmoid_binary_cross_entropy(guess,label[b]).mean()
        servo = (((motors-joints[b])**2).mean(1)*mask[b]).mean()
        return trans + 5.*servo if model.motor else trans

    @jax.jit
    def update(p, opt, k):
        a,b = jax.random.split(k)
        indices = jp.concatenate((jax.random.choice(a,pos,(72,)), jax.random.choice(b,neg,(440,))))
        value, grad = jax.value_and_grad(loss)(p,indices)
        deltas,opt = optimizer.update(grad,opt,p)
        return optax.apply_updates(p,deltas),opt,value

    trace = []
    for i in range(updates):
        key, k = jax.random.split(key)
        params,opt,value=update(params,opt,k)
        if (i+1)%250==0 or i+1==updates:
            trace.append(float(value))
    return params, trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motor",type=Path,required=True)
    p.add_argument("--instructor",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--batches",type=int,default=5)
    p.add_argument("--updates",type=int,default=1800)
    p.add_argument("--residual-gain",type=float, default=1.)
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--courses-only", action="store_true")
    args=p.parse_args()
    sim=Simulator()
    motor=jax.jit(jax.vmap(actor(args.motor,128,48,12)))
    physical_instructor = jax.vmap(actor(args.instructor,32,52,2))
    instructor=jax.jit(lambda observations: args.residual_gain * physical_instructor(observations))
    if args.courses_only:
        receipt=json.loads((args.out/"task-pilots.json").read_text())["methods"]["B"]
        if not receipt["gate"]:
            p.error("B must pass its familiar-task gate first.")
        network = TaskPolicy(False)
        shape = network.init(jax.random.PRNGKey(args.seed),jp.zeros((1,58)),jp.zeros((1,CAP*7)))
        params = serialization.from_bytes(shape,(args.out/"B-params.msgpack").read_bytes())
        policy = jax.jit(lambda local,tokens: network.apply(params,local,tokens))
        all_cases = []
        for length in (1,2,4,6,8,10,15,20):
            heldout=[course(730_000+args.seed*10_000+length*300+i,length,"composition") for i in range(20)]
            scores,_,statuses=rollout(sim,heldout,motor,instructor,policy=policy,threshold=receipt["threshold"])
            print("B",length,sum(row[0] for row in scores),len(scores),flush=True)
            all_cases.extend({"length":length,"success":row[0],"passed":row[1],"status":status,"seed":trial.seed}
                             for row,status,trial in zip(scores,statuses,heldout))
        (args.out/"qualified-heldout.json").write_text(json.dumps(all_cases,indent=2)+"\n")
        return
    data, expert_total= [],0
    start = perf_counter()
    for b in range(args.batches):
        familiar=[course(1_200_000+b*100+i,4,"familiar") for i in range(24)]
        outcomes, labels,_=rollout(sim,familiar,motor,instructor)
        expert_total+=sum(o[0] for o in outcomes)
        data.extend(labels)
    rows={}
    for method in ("A","B"):
        model=TaskPolicy(method=="A")
        params,losses=fit(model,data,args.seed,args.updates)
        policy=jax.jit(lambda local,tokens: model.apply(params,local,tokens))
        calibration = {}
        threshold = 0.
        if args.calibrate:
            validation=[course(1_531_000+i,4,"familiar") for i in range(24)]
            for candidate in (0., .7, 1.4, 2.1):
                probe, _, _ = rollout(sim,validation,motor,instructor,policy=policy,direct=(method=="A"),threshold=candidate)
                calibration[candidate]=sum(row[0] for row in probe)
            threshold=max(calibration,key=calibration.get)
        tasks=[course(1_620_000+i,4,"familiar") for i in range(32)]
        evaluation,_,statuses=rollout(sim,tasks,motor,instructor,policy=policy,direct=(method=="A"),threshold=threshold)
        passed=sum(r[0] for r in evaluation)
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/f"{method}-params.msgpack").write_bytes(serialization.to_bytes(params))
        rows[method]={"success":passed,"count":len(tasks),"gate":passed/len(tasks)>=.9,"losses":losses,
                      "parameters":sum(x.size for x in jax.tree.leaves(params)),
                      "outcomes":evaluation,"statuses":statuses,"validation_thresholds":calibration,"threshold":threshold}
        print(method,passed,"/",len(tasks),flush=True)
    (args.out/"task-pilots.json").write_text(json.dumps({"methods":rows,"expert_successes":expert_total,
        "expert_episodes":24*args.batches,"demonstration_frames":len(data),"seconds":perf_counter()-start},indent=2)+"\n")


if __name__ == "__main__":
    main()
