"""Frozen robustness, edit, attribution, standard return, and inference cost study."""
import argparse
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .cpg import OpenLoop,develop
from .data import History,cases,fixtures
from .gait import Interpreter,parse
from .media import movie
from .render_worker import RenderService
from .model import Frozen,actual_action,format_input
from .rollout import Numeric,Zoo,episode,reduce
from .sim import Simulation
from .teacher import nominal,read_programs
from .train import load_checkpoint,read,write


def save_gzip(path,items):
    draft=path.with_suffix(".new")
    with gzip.open(draft,"wt",compresslevel=4) as stream:
        json.dump(items,stream,allow_nan=False,separators=(",",":"))
    draft.replace(path)


def load_gzip(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def scalar_benchmark(model,sim,progs):
    p,gains=progs[1]
    arch=model.architecture
    baseline=arch in ("A","B")
    frozen=Frozen(model)
    source=json.dumps(p.document())
    static=p.static_features()
    compile_us=0.
    if arch not in ("A","F"):
        t=time.perf_counter()
        for _ in range(60):
            parse(source,sim.limits)
        compile_us=(time.perf_counter()-t)*1e6/60
    payload_bytes=sum(x.numel()*x.element_size() for x in model.state_dict().values())
    result={"compile_verify_us":compile_us,"parameters":model.parameter_count(),
            "model_bytes":payload_bytes,"controller_payload_bytes":payload_bytes+static.nbytes+8*3,
            "memory_scope":"persistent tensor buffers plus canonical static program and scalar clock state"}
    for device in ("cpu","gpu-single","gpu-batch"):
        in_gpu=device.startswith("gpu")
        count=64 if device=="gpu-batch" else 1
        states=[sim.reset(39931+k) for k in range(count)]
        histories=[History(obs) for obs in states]
        clocks=[] if baseline else [(Numeric if arch=="F" else Interpreter)(sim.dt) for _ in states]
        batch_model=model.to("cuda" if in_gpu else "cpu")
        per_step={"interpreter":0.,"neural":0.,"bounding":0.}
        total=0.
        for tick in range(145):
            start=time.perf_counter()
            conditions=[None]*count if baseline else [it.condition(p,o)[0] for it,o in zip(clocks,states)]
            features=[format_input(arch,h.input(o,0),static,c) for h,o,c in zip(histories,states,conditions)]
            batch=features[0] if count==1 else np.stack(features)
            base=([nominal(o,c,sim.gear,*gains[:2]) for o,c in zip(states,conditions)] if arch=="D" else None)
            feature_end=time.perf_counter()
            if in_gpu:
                with torch.inference_mode():
                    action=batch_model(torch.as_tensor(batch,device="cuda")).cpu().numpy()
                torch.cuda.synchronize()
            else:
                action=frozen(batch)
            forward_end=time.perf_counter()
            actual_action(arch,action,base[0] if base and count==1 else base)
            end=time.perf_counter()
            if tick>=25:
                per_step["interpreter"]+=feature_end-start
                per_step["neural"]+=forward_end-feature_end
                per_step["bounding"]+=end-forward_end
                total+=end-start
        samples=120*count
        result[device]={"us_per_action":1e6*total/samples,"batch":count,
                        **{k+"_us":1e6*v/samples for k,v in per_step.items()}}
    model.to("cpu")
    return result


def action_interventions(policy,sim,progs):
    items=[]
    p,g=progs[1]
    other,og=fixtures(progs)["timing"]
    for seed in (18011,18043,18059,18101):
        obs=sim.reset(seed)
        inter=Interpreter(sim.dt)
        hist=History(obs)
        for t in range(65):
            c,phase,recover=inter.condition(p,obs)
            if t%3==0:
                x=hist.input(obs,t)
                items.append((x.copy(),c.copy(),phase,obs))
            x=hist.input(obs,t)
            u=policy(format_input(policy.architecture,x,p.static_features(),c))
            if policy.architecture=="D":
                u=actual_action("D",u,nominal(obs,c,sim.gear,*g[:2]))
            after,_,_,_=sim.step(u)
            hist.update(obs,u)
            obs=after
    equivalent=p.document()
    for joint in equivalent["joint_reference"].values():
        joint["offset"]=f"({joint['offset']}) + 2 * PI"
    equivalent=parse(equivalent,sim.limits)
    resp={}
    residual_response={}
    for i,(x,c,phase,obs) in enumerate(items):
        init=policy(format_input(policy.architecture,x,p.static_features(),c))
        alternatives={
            "null":(p,np.zeros_like(c)),
            "shuffle":(p,items[(i+22)%len(items)][1]),
            "phase_shift":(p,Interpreter(sim.dt,phase+np.pi*.5).condition(p,obs)[0]),
            "target":(replace(p,speed=p.speed+.35),np.r_[p.speed+.35,c[1:]].astype(np.float32)),
            "joint_reference":(other,Interpreter(sim.dt,phase).condition(other,obs)[0]),
            "mode":(p,np.r_[c[:3],1-c[3],c[4:]].astype(np.float32)),
            "equivalent":(equivalent,Interpreter(sim.dt,phase).condition(equivalent,obs)[0]),
            "valid_gait":(progs[2][0],Interpreter(sim.dt,phase).condition(progs[2][0],obs)[0]),
        }
        for key,(q,b) in alternatives.items():
            alt=policy(format_input(policy.architecture,x,q.static_features(),b))
            a0,a1=init,alt
            if policy.architecture=="D":
                latter_gains=progs[2][1] if key=="valid_gait" else g
                a0=actual_action("D",init,nominal(obs,c,sim.gear,*g[:2]))
                a1=actual_action("D",alt,nominal(obs,b,sim.gear,*latter_gains[:2]))
            residual_response.setdefault(key,[]).append(float(np.linalg.norm(init-alt)))
            resp.setdefault(key,[]).append(float(np.linalg.norm(a0-a1)))
    return [{"intervention":k,"mean_action_l2":float(np.mean(v)),
             "mean_neural_output_l2":float(np.mean(residual_response[k])),"n_states":len(v)} for k,v in resp.items()]


def render_one(renderer,path,case,actor,arch,parameters,epoch,loss):
    batch=[(case,path,{"arch":arch,"parameters":parameters,"epoch":epoch,
                       "loss":loss,"condition":case["label"]})]
    outcomes,_=renderer.record(batch,actor,arch,retain=True)
    item=outcomes[0]
    movie([path],path.with_suffix(".mp4"))
    return item["metrics"],item["trace"]


def baseline(out,controller,arch,sim,renderer,progs,final_cases):
    stage=out/"evaluation"
    dest=stage/f"reference-{arch}.json.gz"
    if dest.exists(): return load_gzip(dest)
    rows=[episode(sim,c,controller,arch)[0] for c in final_cases]
    nominal_case=[dict(c,label="standard_return") for c in final_cases if c["label"]=="nominal"]
    rows.extend(episode(sim,c,controller,arch,horizon=1000)[0] for c in nominal_case[:4])
    file=out/"media"/f"{arch}-reference.gif"
    parameters=controller.parameters if controller else 0
    if not file.exists():
        c=next(c for c in final_cases if c["label"]=="nominal")
        m,trace=render_one(renderer,file,c,controller,arch,parameters,0,None)
        write(file.with_suffix(".json"),{"metrics":m,"trace":trace})
    record={"id":arch,"parameters":parameters,"config":{"arch":arch,"regime":"reference"},"metrics":rows}
    save_gzip(dest,record)
    return record


def selected_media(out,record,actor,sim,conditions):
    arch=record["config"]["arch"]
    root=out/"media"
    options=("nominal","edited","unfamiliar","push","timing","stride","gait_extrapolation")
    if arch=="A":
        options=("nominal","unfamiliar")
    elif arch=="D":
        options=("nominal","push","edited")
    for name in options:
        path=root/f"{arch}-final-{name}.gif"
        case=next(c for c in conditions if c["label"]==name)
        if path.exists(): continue
        run=read(out/"runs"/f"{record['id']}.json")
        m,trace=render_one(sim,path,case,actor,arch,record["parameters"],record["final"]["epoch"],
                           run["epochs"][-1]["train_loss"])
        write(path.with_suffix(".json"),{"metrics":m,"trace":trace})


def stages(n):
    vals=[0,1,5,15,n]
    return [f"epoch_{i:03d}"+("_untrained" if i==0 else "") for i in dict.fromkeys(x for x in vals if x<=n)]


def progression(out,runs):
    directory=out/"training_progress"/"comparisons"
    directory.mkdir(parents=True,exist_ok=True)
    selected={}
    for rec in runs:
        c=rec["config"]
        if not c["render"]: continue
        history=read(out/"runs"/f"{rec['id']}.json")
        root=out/history["media_root"]
        videos=[root/"nominal"/f"{stage}.gif" for stage in stages(c["epochs"])]
        path=directory/f"{rec['id']}-progression.mp4"
        if not path.exists():
            movie(videos,path,cols=3)
        if c["width"]==64 and c["arch"] in "ACD":
            selected[c["arch"],c["seed"]]=root,stages(c["epochs"])
    seeds=sorted({s for _,s in selected})
    for seed in seeds:
        for condition in ("nominal","unfamiliar","edited"):
            panels=[]
            for name in "ACD":
                root,epochs=selected[name,seed]
                panels.extend(root/condition/f"{ep}.gif" for ep in epochs)
            path=directory/f"matched-A-C-D-s{seed}-{condition}.mp4"
            if not path.exists():
                movie(panels,path,cols=len(epochs))


def final_comparisons(out,records,conditions,renderer):
    paths=out/"media"
    staging=read(out/"training_complete.json")["seeds"][0]
    primary=[r for r in records if r["config"]["regime"]=="primary"]
    selected={r["config"]["arch"]:r for r in primary if r["config"]["width"]==64
              and r["config"]["seed"]==staging}
    for condition in ("nominal","unfamiliar","push","edited"):
        panel=[]
        case=next(c for c in conditions if c["label"]==condition)
        for a in "ACD":
            r=selected[a]
            file=paths/f"{a}-final-{condition}.gif"
            if not file.exists():
                actor=Frozen(load_checkpoint(out,r["final"]))
                loss=read(out/"runs"/f"{r['id']}.json")["epochs"][-1]["train_loss"]
                m,trace=render_one(renderer,file,case,actor,a,r["parameters"],r["final"]["epoch"],loss)
                write(file.with_suffix(".json"),{"metrics":m,"trace":trace})
            panel.append(file)
        path=paths/f"matched-final-A-C-D-{condition}.mp4"
        if not path.exists():
            movie(panel,path)
    candidates=[(r,m) for r in primary for m in r["metrics"] if m["failure"] and m["intervention"]=="none"
                and m["condition"]!="standard_return"]
    if candidates and not (paths/"representative-failure.gif").exists():
        r,s=min(candidates,key=lambda pair:(pair[1]["stability"],pair[1]["velocity"]))
        a=r["config"]["arch"]
        case=next(c for c in conditions if c["label"]==s["condition"] and c["seed"]==s["seed"])
        actor=Frozen(load_checkpoint(out,r["final"]))
        loss=read(out/"runs"/f"{r['id']}.json")["epochs"][-1]["train_loss"]
        file=paths/"representative-failure.gif"
        m,trace=render_one(renderer,file,case,actor,a,r["parameters"],r["final"]["epoch"],loss)
        write(file.with_suffix(".json"),{"run":r["id"],"metrics":m,"trace":trace})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--episodes",type=int,default=8)
    args=p.parse_args()
    out=args.output.resolve()
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Evaluation is budgeted for one H200")
    torch.set_num_threads(2)
    sim,renderer=Simulation(),RenderService()
    progs=read_programs(out,sim)
    final_cases=cases("test",args.episodes,progs)
    covered=["nominal","unfamiliar","familiar","extrapolation","push","observation_noise",
             "novel_program","slow","fast","timing","stride","edited","gait_extrapolation"]
    clock=time.perf_counter()
    root=out/"evaluation"
    root.mkdir(exist_ok=True)
    records=read(out/"checkpoint_manifest.json")["checkpoints"]
    assessed=[]
    for r in records:
        path=root/f"{r['id']}.json.gz"
        if path.exists():
            assessed.append(load_gzip(path))
            continue
        cfg=r["config"]
        arch=cfg["arch"]
        model=load_checkpoint(out,r["final"])
        actor=Frozen(model)
        subset=final_cases if cfg["regime"]=="primary" else [c for c in final_cases if c["label"] in
            ("nominal","unfamiliar","edited")]
        metrics=[episode(sim,c,actor,arch)[0] for c in subset]
        if cfg["regime"]=="primary":
            one=[dict(c,label="standard_return") for c in final_cases if c["label"]=="nominal"]
            metrics.extend(episode(sim,c,actor,arch,horizon=1000)[0] for c in one[:4])
        actions=[]
        if cfg["regime"]=="primary" and arch in "ACD" and cfg["width"]==64:
            altered=[c for c in final_cases if c["label"]=="nominal"]
            if arch in "CD":
                for mode in ("null","shuffle","phase_shift","target","joint_reference","mode","equivalent","gait"):
                    for j,c in enumerate(altered):
                        alt=fixtures(progs)["timing"] if mode=="joint_reference" else progs[(j+1)%len(progs)]
                        metrics.append(episode(sim,{**c,"alternative":alt},actor,arch,intervention=mode)[0])
                actions=action_interventions(actor,sim,progs)
            if cfg["seed"]==1741:
                selected_media(out,r,actor,renderer,final_cases)
        costs=scalar_benchmark(model,sim,progs) if cfg["regime"] in ("primary","completeness","completeness_capacity") else None
        item={**r,"metrics":metrics,"interventions":actions,"timing":costs}
        save_gzip(path,item)
        assessed.append(item)
        print(f"EVALUATED {r['id']} episodes={len(metrics)}",flush=True)
    cpg=develop(out,sim,int(os.getenv("SLURM_CPUS_PER_TASK","4")))
    for arch in ("E","PD","CPG","G"):
        actor={"G":lambda:Zoo(out/"rl-zoo-sac-original.zip"),"CPG":lambda:OpenLoop(cpg)}.get(arch,lambda:None)()
        assessed.append(baseline(out,actor,arch,sim,renderer,progs,final_cases))
    if set(task["label"] for task in final_cases)!=set(covered):
        raise RuntimeError("Unexpected test scenario")
    t=time.perf_counter()
    progression(out,records)
    final_comparisons(out,assessed,final_cases,renderer)
    write(out/"evaluation_complete.json",{"job":os.getenv("SLURM_JOB_ID"),"runs":len(assessed),
          "seconds":time.perf_counter()-clock,"video_comparison_seconds":time.perf_counter()-t,
          "test_episodes_per_condition":args.episodes,"conditions":covered,
          "cpg_search_steps":cpg["interaction_steps"],"cpg_search_wall_seconds":cpg["wall_seconds"],
          "zero_additional_demos_after_training":True,"zero_test_gradient_updates":True,
          "rl_reference":{"source":"https://huggingface.co/sb3/sac-HalfCheetah-v3",
                          "training_steps":1000000,"original_environment":"HalfCheetah-v3",
                          "evaluation_environment":"HalfCheetah-v5","observation":"raw 17-D v3-compatible interface",
                          "checkpoint_sha256":__import__("hashlib").sha256((out/"rl-zoo-sac-original.zip").read_bytes()).hexdigest()}})
    renderer.close()
    sim.close()


if __name__=="__main__":
    main()
