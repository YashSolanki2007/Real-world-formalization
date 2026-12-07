"""Train shared V2 physics models and matched frozen-backbone policy heads."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .train import on_quota_retry, write_json
from .v2_data import language_tensors, training_stream
from .v2_model import PhysicsModel, Policy, abstract_kl, expected, reverse_kl

ARCHITECTURE = {"width":384,"channels":128,"history":96}
SEEDS = (1741,2647,3571)
HEADS = {"A":"A","B":"B","C":"C","D":"C","X":"C","R":"C"}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--trajectories",type=int,default=20_000)
    p.add_argument("--base-steps",type=int,default=5200)
    p.add_argument("--head-steps",type=int,default=1300)
    p.add_argument("--pilot-steps",type=int,default=260)
    p.add_argument("--batch",type=int,default=384)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--mini",action="store_true")
    args=p.parse_args()
    if args.mini:
        args.trajectories, args.base_steps, args.head_steps, args.pilot_steps, args.batch = 220,32,12,6,96
        args.seeds = [1741]
    return args


def save_weights(path, payload):
    temporary=path.with_suffix(".pt.new")
    def write():
        torch.save(payload,temporary)
        temporary.replace(path)
    on_quota_retry(write)
    loaded=torch.load(path,map_location="cpu",weights_only=True)
    if loaded["configuration"]!=payload["configuration"] or loaded["seed"]!=payload["seed"]:
        raise RuntimeError(f"Checkpoint metadata failed to round-trip for {path}")
    return {"file":path.name,"bytes":path.stat().st_size,"sha256":file_digest(path),"load_checked":True}


def file_digest(path):
    sha=hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b""):
            sha.update(chunk)
    return sha.hexdigest()


def pack(model,heads,seed,config,step,**meta):
    return {"architecture":config["architecture"],"core":{k:v.detach().cpu() for k,v in model.state_dict().items()},
            "heads":{n:{k:v.detach().cpu() for k,v in h.state_dict().items()} for n,h in heads.items()},
            "configuration":config,"seed":seed,"step":step,**meta}


def log_event(path, payload):
    row=json.dumps(payload,allow_nan=False,separators=(",",":"))+"\n"
    def append():
        with path.open("a") as stream:
            stream.write(row)
    on_quota_retry(append)


def gpu():
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    try:
        numbers=subprocess.check_output(
            ["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits","-i",devices[0]],
            stderr=subprocess.DEVNULL,text=True,timeout=5).strip().split(",")
        return {"gpu_utilization_pct":float(numbers[0]),"gpu_device_memory_mib":float(numbers[1]),
                "gpu_peak_torch_mib":torch.cuda.max_memory_allocated()/2**20}
    except (OSError,ValueError,subprocess.SubprocessError):
        return {"gpu_peak_torch_mib":torch.cuda.max_memory_allocated()/2**20}


def batch(data,idx,language=None):
    result={k:v[idx] for k,v in data.items()}
    if language is not None:
        result["words"]={k:t[result["task_id"].long()] for k,t in language.items()}
    return result


def to_gpu(arrays):
    return {k:torch.as_tensor(v,device="cuda") for k,v in arrays.items()}


def objective(model,policy,latent,b,kind):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return policy(latent,b["goals"].float(),b["words"][kind],kind).float()


def val_table(model,head,valid,guide,language):
    with torch.inference_mode():
        ids=guide["index"][::10][:3072]
        rows=[]
        start=0
        for j in range(0,len(ids),384):
            subset=batch(valid,ids[j:j+384],language)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=model.encode(subset,32)
                pr=model.dynamics(z)
            action=objective(model,head,z,subset,"C")
            scorer=guide["scores"][j*10:(j+len(action))*10:10].float()
            scores=expected(pr,scorer)
            rows.append((F.cross_entropy(action,subset["expert"].long(),reduction="none"),
                         (action.softmax(-1)*scores).sum(-1),
                         (action.argmax(-1)==subset["expert"]).float()))
            start += len(action)
        avg=[float(torch.cat(col).mean()) for col in zip(*rows)]
    return {"action_ce":avg[0],"expected_formal_score":avg[1],"teacher_accuracy":avg[2],"n":start}


def base_fit(model,heads,data,language,seed,args,output,config):
    step=0
    rng=torch.Generator(device="cuda").manual_seed(seed+3112)
    opt=torch.optim.AdamW(list(model.parameters())+list(heads.parameters()),lr=4e-4,fused=True,weight_decay=.015)
    mid=max(1,int(args.base_steps*.28))
    intermediate=output/f"checkpoint-intermediate-{seed}.pt"
    journal=output/f"training-{seed}.jsonl"
    if intermediate.exists():
        old=torch.load(intermediate,map_location="cpu",weights_only=True)
        if old["architecture"]!=config["architecture"] or old["configuration"]!=config:
            raise ValueError("Intermediate checkpoint configuration differs")
        model.load_state_dict(old["core"])
        for name in heads: heads[name].load_state_dict(old["heads"][name])
        opt.load_state_dict(old["optimizer"])
        rng.set_state(old["sampling_rng"])
        step=old["step"]
        del old
    tick=last_tick=time.perf_counter()
    previous_step=step
    opt.zero_grad(set_to_none=True)
    while step < args.base_steps:
        step+=1
        index=torch.randint(len(data["action"]),(args.batch,),device="cuda",generator=rng)
        row=batch(data,index,language)
        length=(32,32,32,16,8,4,1)[step%7]
        lr=4e-4*min(1,step/max(15, min(160,args.base_steps//12)))*(.24+.76*.5*(1+np.cos(np.pi*(step-1)/args.base_steps)))
        opt.param_groups[0]["lr"]=float(lr)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            latent=model.encode(row,length)
            predicted=model.dynamics(latent,row["action"])
        dynamic=F.cross_entropy(predicted.float(),row["event"].long())
        imitation=torch.stack([F.cross_entropy(objective(model,head,latent,row,name),row["expert"].long())
                               for name,head in heads.items()]).mean()
        total=dynamic+imitation
        total.backward()
        grad=nn.utils.clip_grad_norm_(list(model.parameters())+list(heads.parameters()),1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step==1 or step%200==0 or step in (mid,args.base_steps):
            torch.cuda.synchronize()
            t=time.perf_counter()
            log_event(journal,{"stage":"base","seed":seed,"step":step,"total_loss":float(total),
                               "action_loss":float(imitation),"dynamics_nll":float(dynamic),
                               "gradient_norm":float(grad),"lr":float(lr),
                               "throughput_samples_s":(step-previous_step)*args.batch/(t-last_tick),
                               "wall_seconds":t-tick,**gpu()})
            last_tick,previous_step=t,step
        if step==mid:
            state=pack(model,heads,seed,config,step,checkpoint_stage="intermediate",
                       optimizer=opt.state_dict(),sampling_rng=rng.get_state())
            save_weights(intermediate,state)
    return intermediate


def guided_step(core,heads,opts,data,guide,language,rng,beta,mini_batch):
    ids=torch.randint(len(guide["index"]),(mini_batch,),device="cuda",generator=rng)
    row=batch(data,guide["index"][ids],language)
    with torch.no_grad():
        with torch.autocast("cuda",dtype=torch.bfloat16):
            latent=core.encode(row,32)
            transition=core.dynamics(latent)
        scores=guide["scores"][ids].float()
        q=expected(transition,scores).softmax(-1).detach()
    summaries={}
    for name,head in heads.items():
        k=HEADS.get(name,"C")
        logits=objective(core,head,latent,row,k)
        action=F.cross_entropy(logits,row["expert"].long())
        kl=reverse_kl(logits,q)
        abstract=abstract_kl(logits,transition,q,guide["groups"][ids].long())
        total=(.45 if name=="R" else 1.0)*action
        if name in ("D","R"):
            total=total+beta*kl
        elif name=="X":
            total=total+beta*abstract
        opt=opts[name]
        opt.zero_grad(set_to_none=True)
        total.backward()
        grad=nn.utils.clip_grad_norm_(head.parameters(),1.0)
        opt.step()
        summaries[name]={"loss":float(total.detach()),"action":float(action.detach()),"action_kl":float(kl.detach()),
                         "abstract_kl":float(abstract.detach()),"gradient_norm":float(grad.detach())}
    return summaries


def fit_heads(core,heads,data,guide,valid,val_guide,language,seed,args,output):
    beta_path=output/"pilot_beta.json"
    journal=output/f"training-{seed}.jsonl"
    if not beta_path.exists():
        pilot=[]
        for beta in (0,.01,.1,.5):
            test=deepcopy(heads["C"])
            rng=torch.Generator(device="cuda").manual_seed(seed+1912)
            opt=torch.optim.AdamW(test.parameters(),lr=2e-4,fused=True)
            for i in range(args.pilot_steps):
                guided_step(core,{"D":test},{"D":opt},data,guide,language,rng,beta,args.batch)
            row={"beta":beta,**val_table(core,test,valid,val_guide,language)}
            row["rank_score"]=row["action_ce"]-.35*row["expected_formal_score"]
            pilot.append(row)
            log_event(journal,{"stage":"pilot","seed":seed,**row})
        selected=min((row for row in pilot if row["beta"]>0),key=lambda row:row["rank_score"])["beta"]
        write_json(beta_path,{"pilot":pilot,"selected_positive_beta":selected,
                              "criterion":"validation action CE minus 0.35 times expected formal score",
                              "zero_beta_is_the_comparison_control":True})
    else:
        selected=json.loads(beta_path.read_text())["selected_positive_beta"]
    for name in ("D","X","R"):
        heads[name]=deepcopy(heads["C"])
    opts={name:torch.optim.AdamW(head.parameters(),lr=2e-4,fused=True) for name,head in heads.items()}
    rng=torch.Generator(device="cuda").manual_seed(seed+3366)
    start=last=time.perf_counter()
    previous=0
    for n in range(1,args.head_steps+1):
        summaries=guided_step(core,heads,opts,data,guide,language,rng,selected,args.batch)
        if n==1 or n%150==0 or n==args.head_steps:
            torch.cuda.synchronize()
            t=time.perf_counter()
            log_event(journal,{"stage":"policy","seed":seed,"step":n,"beta":selected,"heads":summaries,
                               "lr":2e-4,"throughput_samples_s":(n-previous)*args.batch/(t-last),
                               "wall_seconds":t-start,**gpu()})
            last,previous=t,n
    return selected


def run(args):
    folder=args.output.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("This protocol uses exactly one H200")
    torch.set_num_threads(max(1,min(4,args.workers)))
    torch.set_float32_matmul_precision("high")
    cfg=({"width":96,"channels":32,"history":48} if args.mini else ARCHITECTURE.copy())
    config={"architecture":cfg,"trajectories":args.trajectories,"base_steps":args.base_steps,
            "head_steps":args.head_steps,"batch":args.batch,"dataset_seed":86215,"validation_seed":65019,
            "policies":HEADS,"precision":"BF16 autocast, FP32 checkpoint weights"}
    t0=time.perf_counter()
    data,guide,seen=training_stream(args.trajectories,config["dataset_seed"],args.workers)
    valid,vguide,other=training_stream(288 if not args.mini else 96,config["validation_seed"],args.workers)
    if seen & other or not len(guide["index"]) or not len(vguide["index"]):
        raise RuntimeError("Data split integrity or formal-reference sample failed")
    (folder/"train_layout_hashes.txt").write_text("\n".join(sorted(seen))+"\n")
    (folder/"validation_layout_hashes.txt").write_text("\n".join(sorted(other))+"\n")
    config["training_transitions"]=len(data["action"])
    config["guidance_transitions"]=len(guide["index"])
    config["validation_transitions"]=len(valid["action"])
    meta_path=folder/"training_configuration.json"
    if meta_path.exists() and json.loads(meta_path.read_text())!=config:
        raise ValueError("Use a new output directory when changing the experiment configuration")
    write_json(meta_path, config)
    print(f"TRAINING_DATA {len(data['action'])} transitions, {len(guide['index'])} formal targets, {time.perf_counter()-t0:.1f}s",flush=True)
    data,guide,valid,vguide=map(to_gpu,(data,guide,valid,vguide))
    language={k:language_tensors(k,"cuda") for k in "ABC"}
    manifest_path=folder/"checkpoint_manifest.json"
    old_manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    checkpoint_catalog={row["seed"]:row for row in old_manifest.get("trained_checkpoints",[])}
    for seed in args.seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        torch.cuda.reset_peak_memory_stats()
        path=folder/f"checkpoint-final-{seed}.pt"
        if seed in checkpoint_catalog and path.exists() and file_digest(path)==checkpoint_catalog[seed]["final"]["sha256"]:
            print(f"RESUME_SKIP {seed}",flush=True)
            continue
        model=PhysicsModel(**cfg).cuda()
        started=time.perf_counter()
        initial=Policy(cfg["width"]).cuda()
        heads=nn.ModuleDict({name:deepcopy(initial) for name in "ABC"})
        del initial
        intermediate=base_fit(model,heads,data,language,seed,args,folder,config)
        model.eval().requires_grad_(False)
        beta=fit_heads(model,heads,data,guide,valid,vguide,language,seed,args,folder)
        torch.cuda.synchronize()
        checkpoint=pack(model,heads,seed,config,args.base_steps,checkpoint_stage="final",
                        beta=beta,head_steps=args.head_steps)
        final=save_weights(path,checkpoint)
        parameters=sum(p.numel() for p in model.parameters())
        head_parameters=sum(p.numel() for p in heads["C"].parameters())
        checkpoint_catalog[seed]={"seed":seed,"policies":list(heads),"beta":beta,"final":final,
                                  "intermediate":{"file":intermediate.name,"bytes":intermediate.stat().st_size,
                                                  "sha256":file_digest(intermediate),"load_checked":True,
                                                  "includes_base_optimizer_for_resume":True},
                                  "dynamics_and_shared_backbone_parameters":parameters,
                                  "parameters_per_policy_head":head_parameters,
                                  "training_seconds":time.perf_counter()-started}
        write_json(manifest_path,{"status":"primary_checkpoints_preserved","configuration":config,
                                  "trained_checkpoints":list(checkpoint_catalog.values()),"slurm_job":os.getenv("SLURM_JOB_ID")})
        print(f"TRAINED seed={seed} beta={beta:g} n={parameters+head_parameters:,} time={time.perf_counter()-started:.1f}s",flush=True)
        del model,heads,checkpoint
    write_json(folder/"training_complete.json",{"seconds":time.perf_counter()-t0,"job":os.getenv("SLURM_JOB_ID"),
                                                "seeds":args.seeds,"gpu":torch.cuda.get_device_name()})


if __name__=="__main__":
    run(arguments())
