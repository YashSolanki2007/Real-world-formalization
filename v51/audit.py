"""Reproduce V5 semantic gradients and its elementary memorization capacity."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v5.dsl import pack,parse,tokens,VOCAB
from v5.models import FormalPolicy,parameter_count
from v5.semantics import TASKS,encoded,generate,make
from v5.train import sem_group

def elementary():
    seed=498131
    rng=np.random.default_rng(seed)
    seq,ts,y,m=[],[],[],[]
    for i in range(256):
        task=(0,2,4)[i%3]
        a,b,q=(int(x) for x in rng.integers(-5,6,3))
        symbol=f"f{rng.integers(50000,90000)}"
        if task==0:
            src=f"QUERY ({a}) * ({b}) + ({q})"
            expected=a*b+q
        elif task==2:
            src=f"LET x{i} = {a}\nLET y{i} = {b}\nQUERY x{i} - y{i} + ({q})"
            expected=a-b+q
        else:
            src=f"DEFINE {symbol}(t): ({a}) * t + ({b})\nQUERY {symbol}({q})"
            expected=a*q+b
        p=parse(src)
        value=p.values("QUERY",{})[0][1][0]
        if value!=expected: raise ValueError("Interpreter differs from elementary semantic oracle")
        vv,mm=encoded([value],task)
        seq.append(tokens(p)); ts.append(task); y.append(vv); m.append(mm)
    ids,num=pack(seq)
    return ids,num,np.asarray(ts,np.int16),np.asarray(y),np.asarray(m)

def audit_v5(root,out):
    archive=np.load(root/"datasets"/"semantic_interpreter.npz")
    ids=archive["tokens"]
    values=archive["numbers"]
    labels=archive["labels"]
    length=np.count_nonzero(ids,axis=1)
    numeric=ids==VOCAB["NUMBER"]
    numerical=np.asarray(values[numeric])
    encoded_unique=len({bytes(a)+bytes(b)+bytes(t) for a,b,t in zip(ids,values,archive["tasks"])})
    found=[]
    for file in sorted((root/"runs").glob("[CDE]-s*.json")):
        doc=json.loads(file.read_text())
        before=[q["accuracy"] for q in doc["semantic_pre"] if q["task"]=="all" and q["split"]=="structural"]
        after=[q["accuracy"] for q in doc["semantic_post"] if q["task"]=="all" and q["split"]=="structural"]
        found.append({"architecture":doc["config"]["architecture"],"seed":doc["config"]["seed"],
               "before":before[-1],"after":after[-1],"parameters":doc["parameters"],
               "configured_semantic_updates":doc["config"]["semantic_iterations"]})
    c=torch.load(next((root/"checkpoints"/"D"/"s1741").glob("semantic-final.pt")),
                 map_location="cpu",weights_only=True)
    model=FormalPolicy(c["config"]["width"],c["config"]["layers"])
    model.load_state_dict(c["state_dict"],strict=True)
    model.eval()
    with torch.inference_mode():
        whole=model.answer(torch.from_numpy(ids[:5]),torch.from_numpy(values[:5]),
                           torch.from_numpy(archive["tasks"][:5]))
        tail_id=torch.cat((torch.from_numpy(ids[:5]),torch.zeros((5,17),dtype=torch.int16)),dim=1)
        tail_val=torch.cat((torch.from_numpy(values[:5]),torch.zeros((5,17))),dim=1)
        padded=model.answer(tail_id,tail_val,torch.from_numpy(archive["tasks"][:5]))
    data={"rows":len(ids),"unique_id_num_task_programs":encoded_unique,"sequence_quantiles":[float(x) for x in
          np.quantile(length,[0,.25,.5,.75,.95,1])],
          "numeric_token_range":[float(np.min(numerical)),float(np.max(numerical))],
          "encoded_target_range":[float(np.min(labels)),float(np.max(labels))],
          "padding_response_max_delta":float((padded-whole).abs().max()),"checkpoints":found,
          "strict_pretrained_checkpoint_load":True}
    Artifacts(out).json("v5_data_audit.json",data)
    print(f"Audited {len(ids)} prior examples, padding delta {data['padding_response_max_delta']:.3g}.",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prior",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--steps",type=int,default=4500)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.prior: audit_v5(a.prior,a.out); return
    if a.out is None:
        art=Artifacts(stream=sys.stdout.buffer)
        sys.stdout=sys.stderr
    else: art=Artifacts(a.out)
    device=a.device
    torch.manual_seed(493)
    train=elementary()
    tensors=[torch.from_numpy(v).to(device) for v in train]
    model=FormalPolicy().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0010,weight_decay=.001)
    rng=torch.Generator(device=device).manual_seed(493)
    wall=time.perf_counter()
    history=[]
    grads={}
    for step in range(a.steps+1):
        if step%250==0 or step==a.steps:
            row={"step":step,"scores":sem_group(model,train,device)}
            history.append(row)
            acc=row["scores"][-1]["accuracy"]
            print(f"V5 exact elementary memorization {step} {acc:.4f}",flush=True)
            if step and acc>=.995: break
        if step==a.steps: break
        model.train()
        choice=torch.randint(256,(64,),generator=rng,device=device)
        ids,num,t,ystar,mask=(v[choice] for v in tensors)
        opt.zero_grad(set_to_none=True)
        pred=model.answer(ids,num,t)
        objective=((pred-ystar).square()*mask).sum()/mask.sum()
        objective.backward()
        if step==0:
            grads={k:float(x.grad.norm()) for k,x in model.named_parameters()
                   if x.grad is not None and (k.startswith("formal.") or k.startswith("semantic."))}
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    art.json("v5_overfit.json",{"seconds":time.perf_counter()-wall,"parameters":parameter_count(model),
          "examples":256,"steps":step,"reached_near_perfect":history[-1]["scores"][-1]["accuracy"]>=.99,
          "first_step_gradient_norms":grads,"curve":history,"same_v5_head_target_and_metric":True})

if __name__=="__main__":
    main()
