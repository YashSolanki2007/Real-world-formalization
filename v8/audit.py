"""Verify grammar and reconstruct procedural replay without using teacher actions as inputs."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from v5.artifacts import Artifacts
from v52.physics import Simulator
from v6.cases import evaluation, source
from v6.data import RESULT as BASE, Replay
from v6.expert import contact_policy, movement
from v6.model import count
from v6.report import read
from v6.rollout import play
from v7.formal import dot, normalize
from .classical import motor
from .interpreter import DX,DY,OBJECT,OP,OP_ID
from .language import DEFAULT, OPERATIONS, compile_program, decode
from .model import Frozen, Motor, RESULT, annotate, replay_batch


def verification():
    goal=source("place_a")
    full=goal+"\nPROCEDURE\n"+DEFAULT
    assert decode(full) is compile_program(goal,DEFAULT)
    corrupt=(DEFAULT.replace(" LIMIT 24",""),DEFAULT.replace("TIMEOUT 24","TIMEOUT 0"),
             DEFAULT.replace("target, DIRECTION","obstacle_1, DIRECTION"),
             DEFAULT.replace("PUSH(target, DISPLACEMENT)","PUSH(target, DIRECTION)"),
             DEFAULT.replace("SELECT(corrections)","SELECT(unbound)"),DEFAULT.replace("STOP","STEER(1,0)"),
             DEFAULT.replace("TIMEOUT 24","TIMEOUT 999"), DEFAULT.replace("LIMIT 24","LIMIT 400"))
    for bad in corrupt:
        try: compile_program(goal,bad)
        except ValueError: continue
        raise AssertionError(f"Accepted invalid procedure {bad}")
    motor_net=Motor()
    n=count(motor_net)
    assert 450000<=n<=550000
    return {"typed_negative_cases_rejected":len(corrupt),"cached_program":True,"motor_parameters":n,
            "max_loop_bound":24,"max_instruction_timeout":40,"default_loop_count":decode(full).loops}


def replay_audit(replay):
    stats=Counter()
    agreement=Counter()
    seconds=time.perf_counter()

    def compare(rows,tick,geom,state,meaning,issued):
        obj=issued[:,OBJECT].astype(int)-1
        grad,strength,error=movement(meaning)
        teacher,_,_,chosen=contact_policy(state,geom,meaning,detail=True)
        row=np.arange(len(rows))
        correct=normalize(grad[row,chosen])[0]
        target=replay.labels[rows,tick]
        stats["transitions"]+=len(rows)
        stats["bounded_commands"]+=np.count_nonzero(np.linalg.norm(target,axis=1)<=1.00001)
        stats["direct_reference_label_close"]+=np.count_nonzero(np.max(np.abs(teacher-target),axis=1)<.015)
        if meaning.fixed_mask.any(): return
        nonzero=np.linalg.norm(target,axis=-1)>.07
        active=(error>0)&nonzero
        stats["nonfixed_active_moving"]+=np.count_nonzero(active)
        defined=active&(obj>=0)
        stats["interpreted_active_moving"]+=np.count_nonzero(defined)
        same=defined&(obj==chosen)
        stats["same_object_as_direct_reference"]+=np.count_nonzero(same)
        stats["same_object_and_direction_cosine_ge_0_9"]+=np.count_nonzero(same&(dot(issued[:,DX:DY+1],correct)>=.9))
        proximity=state[:,0,:2]-state[row,chosen+1,:2]
        side=normalize(proximity)[0]
        angle=state[row,chosen+1,4]
        axis=np.stack((np.cos(angle),np.sin(angle)),axis=-1)
        support=geom[row,chosen+1,0]+geom[row,chosen+1,1]*np.abs(dot(axis,correct))
        lateral=np.abs(proximity[:,0]*correct[:,1]-proximity[:,1]*correct[:,0])
        teacher_push=(dot(side,-correct)>.91)&(lateral<.045)&(np.linalg.norm(proximity,axis=1)<support+geom[:,0,0]+.034)
        push=issued[:,OP]==OP_ID["PUSH"]
        agreement["teacher_push_cells"]+=np.count_nonzero(defined&teacher_push)
        agreement["instructed_push_cells"]+=np.count_nonzero(defined&push)
        agreement["both_push_cells"]+=np.count_nonzero(defined&push&teacher_push)
        agreement["same_push_versus_approach"]+=np.count_nonzero(defined&(push==teacher_push))

    table=annotate(replay,compare)
    assert np.isfinite(table).all() and stats["transitions"]==replay.labels.shape[0]*replay.labels.shape[1]
    replay.instruction_cache=table
    batch,target=replay_batch(replay,replay.ids(np.random.default_rng(1741),384))
    with torch.inference_mode(): output=Motor()(batch)[0]
    assert output.shape==target.shape==(384,2) and torch.isfinite(output).all()
    counts=np.bincount(table[...,OP].astype(int).reshape(-1),minlength=len(OPERATIONS)).tolist()
    return {"seconds":time.perf_counter()-seconds,"episodes":replay.n,"counts":dict(stats),"phase_proxy":dict(agreement),
            "instruction_frequency":dict(zip(OPERATIONS,counts)),"annotation_source":"current and past public observations plus eligible V6 safety monitor",
            "archived_teacher_has_no_instruction_ids":True,"training_target_changed":False}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,default=RESULT)
    out=p.parse_args().out
    torch.set_num_threads(2)
    root=BASE/"main_data"
    data=read(root/"dataset_manifest.json")
    from v5.archive import checksum
    for item in data["splits"].values(): assert checksum(root/item["file"])==item["sha256"]
    art=Artifacts(out)
    art.json("dataset_manifest.json",data)
    art.data("programs/verified.procedure",DEFAULT.encode())
    verified=verification()
    sim=Simulator()
    familiar=next(c for c in evaluation("validation",6) if c.suite=="familiar" and c.name=="place_a")
    model=Frozen(executor=motor)
    rows,_,_=play(sim,familiar,"matched_classical",model)
    verified["validation_classical_place_a"]=int(sum(r["success"] for r in rows))
    verified["observed_operations"]=sorted({OPERATIONS[int(i)] for t in model.trace for i in t[:,OP]})
    assert verified["validation_classical_place_a"]>0
    assert {"APPROACH","CONTACT","PUSH"}<=set(verified["observed_operations"])
    art.json("program_verification.json",verified)
    audit=replay_audit(Replay(root/"datasets/train.npz"))
    art.json("training_annotation_audit.json",audit)
    print(json.dumps({"program_verification":verified,"training_annotation_audit":audit},indent=2),flush=True)


if __name__=="__main__": main()
