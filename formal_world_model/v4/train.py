"""Matched supervised experiments with mandatory closed-loop training footage."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import MARGIN,build,cases,file_hash
from .media import movie,schedule
from .render_worker import RenderService
from .model import Frozen,Policy,format_input
from .rollout import episode,reduce
from .sim import Simulation
from .teacher import read_programs

SEEDS=(1741,2647,3571)


def write(path,value):
    draft=path.with_suffix(path.suffix+".new")
    draft.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    draft.replace(path)


def read(path):
    return json.loads(path.read_text())


def torch_save(obj,path):
    temp=path.with_suffix(path.suffix+".new")
    torch.save(obj,temp)
    temp.replace(path)


def save_checkpoint(out,model,cfg,epoch,tag):
    file=out/"checkpoints"/f"{identity(cfg)}-{tag}.pt"
    file.parent.mkdir(exist_ok=True)
    item={"config":cfg,"epoch":epoch,"weights":{k:v.detach().cpu() for k,v in model.state_dict().items()}}
    torch_save(item,file)
    check=torch.load(file,map_location="cpu",weights_only=True)
    with torch.random.fork_rng(devices=[]):
        Policy(cfg["arch"],cfg["width"],cfg["mechanism"]).load_state_dict(check["weights"],strict=True)
    if check["config"]!=cfg or check["epoch"]!=epoch:
        raise ValueError("Checkpoint configuration mismatch")
    return {"file":str(file.relative_to(out)),"sha256":file_hash(file),"bytes":file.stat().st_size,"epoch":epoch,
            "strict_load_verified":True}


def load_checkpoint(out,record,device="cpu"):
    file=out/record["file"]
    if file_hash(file)!=record["sha256"]:
        raise RuntimeError(f"Checkpoint checksum mismatch for {file.name}")
    payload=torch.load(file,map_location="cpu",weights_only=True)
    cfg=payload["config"]
    m=Policy(cfg["arch"],cfg["width"],cfg["mechanism"])
    m.load_state_dict(payload["weights"],strict=True)
    return m.to(device).eval().requires_grad_(False)


def identity(cfg):
    return f"{cfg['regime']}-{cfg['arch']}-w{cfg['width']}-{cfg['mechanism']}-n{cfg['transitions']}-s{cfg['seed']}"


def trial_score(data):
    return -(data["tracking_mae"]+1.3*(1-data["stability"])+.6*data["failure"])


def wandb_online():
    if not os.getenv("WANDB_API_KEY") or os.getenv("WANDB_MODE") in ("offline","disabled"):
        return None
    try:
        import wandb
    except ImportError:
        return None
    return wandb


def gpu():
    try:
        ident=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0]
        line=subprocess.check_output(["nvidia-smi","-i",ident,"--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"],stderr=subprocess.DEVNULL,
                                      timeout=4,text=True).strip()
        percent,mib=map(float,line.split(","))
        return {"gpu_utilization":percent,"gpu_memory_mib":mib,
                "peak_tensor_mib":torch.cuda.max_memory_allocated()/2**20}
    except (ValueError,OSError,subprocess.SubprocessError):
        return {"peak_tensor_mib":torch.cuda.max_memory_allocated()/2**20}


def arrays(file):
    with np.load(file) as stored:
        return {k:torch.as_tensor(stored[k],device="cuda") for k in ("x","program","condition","teacher","nominal")}


def by_arch(data,arch):
    x=format_input(arch,data["x"],data["program"],data["condition"])
    labels=data["teacher"]-data["nominal"] if arch=="D" else data["teacher"]
    return x,labels


def run_online(sdk,output,cfg):
    if sdk is None:
        return None
    return sdk.init(project="formal-strategy-world-models",group="v4-formal-conditioned-locomotion",
                    name=identity(cfg),config=cfg,dir=str(output/".runtime"),mode="online")


def validation_rollouts(sim,progress,policy,arch):
    rows=[episode(sim,c,policy,arch)[0] for c in progress]
    return rows,{name:reduce([r for r in rows if r["condition"]==name])
                 for name in ("nominal","unfamiliar","edited")}


def aliases(directory,basename,best,final):
    links=[]
    for name in ("nominal","unfamiliar","edited"):
        path=directory/name/f"{basename}.gif"
        for target in ([f"best_validation_{basename}.gif"] if best else [])+(["final.gif"] if final else []):
            alias=path.with_name(target)
            if not alias.exists():
                os.link(path,alias)
            links.append(alias)
    return links


def record_render(renderer,progress,model_directory,basename,snapshot,arch,epoch,loss):
    batch=[]
    for name in ("nominal","unfamiliar","edited"):
        case=next(c for c in progress if c["label"]==name)
        path=model_directory/name/f"{basename}.gif"
        batch.append((case,path,{"arch":arch,"parameters":snapshot.parameters,"epoch":epoch,
                                 "loss":loss,"condition":name}))
    outcomes,media=renderer.record(batch,snapshot,arch)
    return [item["metrics"] for item in outcomes],media


def fit(out,cfg,data,valid,progress,sim,renderer,online=True):
    identifier=identity(cfg)
    path=out/"runs"/f"{identifier}.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        saved=read(path)
        if saved["config"]!=cfg or saved["final"]["sha256"]!=file_hash(out/saved["final"]["file"]):
            raise RuntimeError("Existing study record differs from requested resume")
        return saved
    torch.manual_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    arch=cfg["arch"]
    model=Policy(arch,cfg["width"],cfg["mechanism"]).cuda()
    x,y=by_arch(data,arch)
    vx,vy=by_arch(valid,arch)
    n=cfg["transitions"]
    if n>len(x):
        raise ValueError("Training prefix exceeds dataset")
    model.center.copy_(x[:n].mean(0))
    model.scale.copy_(x[:n].std(0).clamp_min(.025))
    opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.001,fused=True)
    generator=torch.Generator(device="cuda").manual_seed(cfg["seed"]+71842)
    period_dir=out/"training_progress"/f"{cfg['regime']}_{arch}_w{cfg['width']}_{cfg['mechanism']}_n{n}"/str(cfg["seed"])
    states=out/"checkpoints"
    states.mkdir(exist_ok=True)
    resume=states/f"{identifier}.resume.pt"
    events=[]
    checkpoints=[]
    top=None
    start_epoch=0
    if resume.exists():
        old=torch.load(resume,map_location="cpu",weights_only=True)
        if old["config"]!=cfg: raise ValueError("Cannot resume a different training protocol")
        model.load_state_dict(old["weights"],strict=True)
        opt.load_state_dict(old["optimizer"])
        generator.set_state(old["generator"])
        start_epoch=old["epoch"]+1
        events,checkpoints,top=old["events"],old["checkpoints"],old["top"]
        print(f"RESUMED {identifier} epoch={start_epoch}",flush=True)
    training_total=sum(e["optimizer_seconds"] for e in events)
    protocol_start=time.perf_counter()
    tracker=run_online(wandb_online() if online else None,out,cfg)
    for ep in range(start_epoch,cfg["epochs"]+1):
        mark=time.perf_counter()
        if ep==0:
            with torch.inference_mode():
                loss=float(F.mse_loss(model(x[:min(n,2048)]),y[:min(n,2048)]))
            train_seconds=0.
            throughput=None
        else:
            model.train()
            total=torch.zeros((),device="cuda")
            sums=torch.zeros((),device="cuda")
            lr=.0016*(.25+.75*.5*(1+math.cos(math.pi*(ep-1)/cfg["epochs"])))
            opt.param_groups[0]["lr"]=lr
            for _ in range(cfg["updates"]):
                choices=torch.randint(n,(cfg["batch"],),device="cuda",generator=generator)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    output=model(x[choices])
                l=F.mse_loss(output.float(),y[choices])
                l.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                total+=l.detach()
                sums+=norm.detach()
            torch.cuda.synchronize()
            train_seconds=time.perf_counter()-mark
            loss=float(total/cfg["updates"])
            throughput=cfg["updates"]*cfg["batch"]/train_seconds
        training_total+=train_seconds
        model.eval()
        t=time.perf_counter()
        with torch.inference_mode():
            vloss=float(F.mse_loss(model(vx),vy))
        snap=Frozen(model)
        val,aggregate=validation_rollouts(sim,progress,snap,arch)
        validation_seconds=time.perf_counter()-t
        score=trial_score(aggregate["nominal"])
        better=top is None or score>top["score"]
        if better:
            top={"epoch":ep,"score":score,"validation_nominal":aggregate["nominal"]}
        basename=schedule(ep,cfg["epochs"],cfg["render_every"],better) if cfg["render"] else None
        media=[]
        measured=[]
        summaries=[]
        if basename:
            measured,media=record_render(renderer,progress,period_dir,basename,snap,arch,ep,loss)
            alias=aliases(period_dir,basename,better,ep==cfg["epochs"])
            summaries=[str(p.relative_to(out)) for p in alias]
            for item in media: item["path"]=str(Path(item["path"]).relative_to(out))
            # Repair the manifest when an interruption stopped the epoch commit after writing a GIF.
            if len(media)<3:
                expected={m["path"] for m in media}
                for case_name in ("nominal","unfamiliar","edited"):
                    artifact=period_dir/case_name/f"{basename}.gif"
                    rel=str(artifact.relative_to(out))
                    if rel not in expected:
                        media.append({"path":rel,"frames":100,"fps":10,"simulated_seconds":10,
                                      "bytes":artifact.stat().st_size,"encode_seconds":None})
            if ep in (0,1,5,10,15) or better and ep in (2,3,4):
                checkpoints.append(save_checkpoint(out,model,cfg,ep,basename))
        statistics={"epoch":ep,"optimizer_step":ep*cfg["updates"],"train_loss":loss,
                    "validation_loss":vloss,"parameters":model.parameter_count(),"best_validation":better,
                    "validation_score":score,"conditions":aggregate,"episode_metrics":val,
                    "optimizer_seconds":train_seconds,"validation_seconds":validation_seconds,
                    "render_capture_seconds":sum(r["render_seconds"] for r in measured),
                    "render_total_seconds":sum(r["rollout_seconds"] for r in measured),
                    "encode_seconds":sum(x["encode_seconds"] or 0 for x in media),
                    "rendered_episodes":measured,"media":media,"media_aliases":summaries,
                    "throughput_draws_s":throughput,"lr":0 if ep==0 else lr,
                    "gradient_norm":None if ep==0 else float(sums/cfg["updates"]),**gpu()}
        events.append(statistics)
        if tracker:
            event={f"{key}":val for key,val in statistics.items() if type(val) in (int,float,bool)}
            for label,row in aggregate.items():
                event.update({f"validation/{label}/{k}":v for k,v in row.items() if v is not None})
            for m in media:
                event[f"training_progress/{Path(m['path']).parent.name}"]=wandb_online().Video(
                    str(out/m["path"]),format="gif")
            tracker.log(event,step=statistics["optimizer_step"])
        torch_save({"config":cfg,"epoch":ep,"weights":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    "optimizer":opt.state_dict(),"generator":generator.get_state(),"events":events,
                    "checkpoints":checkpoints,"top":top},resume)
        if basename or ep==cfg["epochs"]:
            print(f"EPOCH {identifier} {ep}/{cfg['epochs']} loss={loss:.4f} "
                  f"nominal={aggregate['nominal']['velocity']:.3f} GIFs={len(media)}",flush=True)
    final=save_checkpoint(out,model,cfg,cfg["epochs"],"final")
    result={"id":identifier,"config":cfg,"parameters":model.parameter_count(),"forward_flops":model.forward_flops(),
            "estimated_training_flops":model.forward_flops()*3*cfg["epochs"]*cfg["updates"]*cfg["batch"],
            "optimizer_draws":cfg["epochs"]*cfg["updates"]*cfg["batch"],"training_seconds":training_total,
            "program_wall_seconds":time.perf_counter()-protocol_start,"final":final,"intermediate":checkpoints,
            "best":top,"epochs":events,"media_root":str(period_dir.relative_to(out)) if cfg["render"] else None}
    write(path,result)
    resume.unlink()
    if tracker: tracker.finish()
    return result


def setup_teacher_media(out,sim,renderer,progs):
    q=read(out/"teacher.json")
    if not q["teacher_validated"]:
        raise RuntimeError("Teacher failed useful locomotion gate")
    cases_now=cases("progress",1,progs)
    representative=next(c for c in cases_now if c["label"]=="nominal")
    root=out/"media"
    root.mkdir(exist_ok=True)
    if not (root/"teacher.gif").exists():
        batch=[(representative,root/"teacher.gif",{"arch":"E","parameters":0,"epoch":0,
                                                    "loss":None,"condition":"nominal"})]
        outcomes,_=renderer.record(batch,None,"E",retain=True)
        metrics,trace=outcomes[0]["metrics"],outcomes[0]["trace"]
        movie([root/"teacher.gif"],root/"teacher.mp4")
        write(root/"teacher_rollout.json",{"metrics":metrics,"trace":trace})
        print(f"TEACHER_VIDEO {metrics['velocity']:.3f} m/s",flush=True)


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--trajectories",type=int,default=600)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--updates",type=int,default=80)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--render-every-epochs",type=int,default=5)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--extend-levels",action="store_true")
    return p.parse_args()


def main():
    args=options()
    out=args.output.resolve()
    if args.render_every_epochs<1:
        raise ValueError("Rendering interval must be positive")
    if torch.cuda.device_count()!=1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Use a single H200")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    start=time.perf_counter()
    prior=read(out/"training_complete.json") if args.extend_levels and (out/"training_complete.json").exists() else None
    sim,renderer=Simulation(),RenderService()
    progs=read_programs(out,sim)
    setup_teacher_media(out,sim,renderer,progs)
    validation=8 if args.smoke else 50
    manifests=build(out,21 if args.smoke else args.trajectories,args.workers,validation)
    train,valid=(arrays(out/manifests[key]["file"]) for key in ("train","validation"))
    n=len(train["x"])
    progress=cases("progress",2 if args.smoke else 3,progs)
    records=[]
    def launch(regime,arch,width,method,seed,epochs,draw_limit=n,render=False):
        cfg={"regime":regime,"arch":arch,"width":width,"mechanism":method,"seed":seed,
             "transitions":draw_limit,"epochs":epochs,"updates":4 if args.smoke else args.updates,
             "batch":64 if args.smoke else args.batch,"render":render,"render_every":args.render_every_epochs}
        result=fit(out,cfg,train,valid,progress,sim,renderer)
        records.append({k:result[k] for k in ("id","config","parameters","final","intermediate")})
        write(out/"checkpoint_manifest.json",{"checkpoints":records})
        return result
    if args.smoke:
        for arch in "ACD":
            launch("smoke",arch,16,"concat",1741,2,render=True)
        sim.close()
        renderer.close()
        write(out/"training_complete.json",{"runs":len(records),"smoke":True,"seconds":time.perf_counter()-start})
        return
    selection=[]
    for method in ("concat","structured","film"):
        r=launch("pilot","C",64,method,SEEDS[0],5)
        selection.append({"mechanism":method,"score":r["epochs"][-1]["validation_score"],
                          "error":r["epochs"][-1]["conditions"]["nominal"]["tracking_mae"]})
    best=max(selection,key=lambda v:(v["score"],-v["error"]))["mechanism"]
    write(out/"selection.json",{"pilot":selection,"chosen":best,"validation_criterion":"negative tracking MAE, instability and failure",
                               "predeclared_velocity_thresholds":[.8,1.2,1.6,2.0],
                               "predeclared_tracking_mae_threshold":1.25,"noninferiority_margin_mps":MARGIN})
    for seed in SEEDS:
        for width in (32,64,128,256):
            for arch in "ACD":
                launch("primary",arch,width,best if arch in "CD" else "concat",seed,args.epochs,render=True)
        for arch in "BF":
            launch("primary",arch,64,best if arch=="F" else "concat",seed,args.epochs,render=True)
        for arch in ("L1","L2","L3"):
            launch("completeness",arch,64,"concat",seed,args.epochs)
        for limit in (1000,5000,10000,25000,50000,100000):
            if limit<n:
                for arch in "AC":
                    launch("sample",arch,64,best if arch=="C" else "concat",seed,args.epochs,limit)
    extension_start=time.perf_counter()
    if args.extend_levels:
        for seed in SEEDS:
            for arch in ("L1","L2","L3"):
                for width in (32,128):
                    launch("completeness_capacity",arch,width,"concat",seed,args.epochs)
            for arch in ("L1","L2","L3","D"):
                for limit in (10000,50000):
                    launch("completeness_sample",arch,64,best if arch=="D" else "concat",seed,args.epochs,limit)
    sim.close()
    renderer.close()
    elapsed=time.perf_counter()-start
    core_seconds=prior.get("core_seconds",prior["seconds"]) if prior else extension_start-start
    write(out/"training_complete.json",{"runs":len(records),"seconds":core_seconds+elapsed if prior else elapsed,
                                        "render_worker_restarts":renderer.restart_count,
                                        "core_seconds":core_seconds,"core_job":prior.get("core_job",prior["job"]) if prior else os.getenv("SLURM_JOB_ID"),
                                        "completeness_extension_seconds":time.perf_counter()-extension_start if args.extend_levels else 0,
                                        "job":os.getenv("SLURM_JOB_ID"),"gpu":torch.cuda.get_device_name(),
                                        "epochs":args.epochs,"updates_each":args.updates,"batch":args.batch,
                                        "render_every_epochs":args.render_every_epochs,"seeds":list(SEEDS)})
    print(f"TRAINING_FINISHED {len(records)} models",flush=True)


if __name__=="__main__":
    main()
