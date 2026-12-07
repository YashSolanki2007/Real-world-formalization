"""Pre-fit verification of geometry, instruction typing and information access."""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from v5.artifacts import Artifacts
from v52.physics import sample
from v6.cases import evaluation
from v6.data import RESULT as BASE, Replay
from v6.interface import compile, execute
from v6.model import count
from v6.report import read
from .formal import ENV_WIDTH, LIBRARY, PROC_FIELDS, compile_library, geometry_fields, physical_inputs
from .model import FormalPolicy, RESULT, replay_batch


def check_geometry():
    fixture=sample(np.random.default_rng(73454),180,"unfamiliar")
    state,geom=fixture.state,fixture.geometry
    gap,normals,valid,*_=geometry_fields(state,geom)
    reference, expected_normal=[],[]
    for row,shape in zip(state,geom):
        for j in range(1,4):
            theta=float(row[j,4]); axis=np.array([np.cos(theta),np.sin(theta)],dtype=float)
            relative=[row[j,:2]+k*axis*float(shape[j,1])-row[0,:2] for k in (-1,0,1)]
            best=min(relative,key=np.linalg.norm); magnitude=np.linalg.norm(best)
            reference.append(magnitude-float(shape[j,0])-float(shape[0,0]))
            expected_normal.append(best/magnitude)
    error=float(np.max(np.abs(np.asarray(reference)-gap.ravel())))
    normal_error=float(np.max(np.abs(np.asarray(expected_normal)-normals.reshape(-1,2))))
    assert error<2e-6 and normal_error<4e-6 and valid.all()
    empty=state[:1].copy(); empty[:,1,:2]=empty[:,0,:2]
    point=geom[:1].copy(); point[0,1,1]=0
    _,zero,known,*_=geometry_fields(empty,point)
    assert not known[0,0] and np.array_equal(zero[0,0],np.zeros(2))
    return {"tested_object_pairs":len(reference),"max_gap_error_m":error,"max_normal_component_error":normal_error,
            "coincident_normal_masked":True}


def distinguish():
    fixture=next(c for c in evaluation("test",24) if c.suite=="structural_edit")
    state=fixture.state
    a,b=[execute(compile(source),state,fixture.geometry,fixture.regions) for _,source in fixture.phases]
    q=a.mask & b.mask
    delta=np.max(np.abs(a.jacobians[:,q]-b.jacobians[:,q]),axis=(1,2,3))
    error=np.max(np.abs(a.records[:,q,:4]-b.records[:,q,:4]),axis=(1,2))
    assert (delta>1e-5).all() and (error>1e-5).all()
    assert np.array_equal(a.dependencies,b.dependencies)
    return {"paired_states":len(state),"identical_dependency_pattern":True,
            "joint_value_and_jacobian_collisions":int(np.sum((delta<1e-5)&(error<1e-5))),
            "minimum_max_jacobian_difference":float(delta.min()),"minimum_max_requirement_record_difference":float(error.min())}


def check_engine(replay):
    a,b=(FormalPolicy(k) for k in "IJ")
    batch,_=replay_batch(replay,replay.ids(np.random.default_rng(1741),384))
    with torch.inference_mode():
        out_a,pa=a(batch)
        out_b,pb=b(batch)
        rotated=b.features(replace(batch,actions=batch.actions*0,witness=batch.witness^True))
    assert out_a.shape==out_b.shape==(384,2)
    assert np.isfinite(pb[-1]).all() and np.array_equal(pa[-1][...,:ENV_WIDTH],pb[-1][...,:ENV_WIDTH])
    assert np.array_equal(pb[-1],rotated[-1]) and not pa[-1][...,ENV_WIDTH:].any()
    assert not b.features(batch,"environment_mask")[-1][...,:ENV_WIDTH].any()
    assert not b.features(batch,"procedure_mask")[-1][...,ENV_WIDTH:].any()
    assert not np.array_equal(b.features(batch,"wrong_geometry")[-1],pb[-1])
    assert not np.array_equal(b.features(batch,"environment_corrupt")[-1],pb[-1])
    phase_gate(pb, batch)
    assert compile_library() is compile_library()
    for candidate in (LIBRARY.replace("approach_alignment >= 0.76","relative_position >= 0.76"),
                      LIBRARY.replace("near_contact and normal_valid","load_disk() and normal_valid")):
        try: compile_library(candidate)
        except ValueError: continue
        raise AssertionError("Rejected neither non-scalar comparison nor arbitrary callable")
    return {"finite_actual_replay_batch":384,"unchanged_environment_between_I_and_J":True,
            "v7_annotation_invariant_to_command_history_and_private_witness":True,
            "temporal_reset_verified":True,"corruption_paths_verified":True,
            "compile_cache_verified":True,"typed_rejection_verified":True,
            "parameters":{"I":count(a),"J":count(b)}}


def phase_gate(compiled,batch):
    # Use two identical near-contact observations. Only an in-phase prior can set recent contact.
    h=batch.history[:2,-2:].copy()
    h[:,0]=h[:,1]
    geometry=batch.geometry[:2].copy()
    h[:,:,1,0]=h[:,:,0,0]+.077
    h[:,:,1,1]=h[:,:,0,1]
    geometry[:,1,1]=0
    records,jac=compiled[0][:2],compiled[1][:2]
    _,proc=physical_inputs(h,geometry,records,jac,np.array([0,1]),True,compile_library())
    column=PROC_FIELDS.index("recent_contact")
    assert not proc[0,...,column].any() and proc[1,:,0,column].all()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--out",type=Path,default=RESULT)
    out=parser.parse_args().out
    torch.set_num_threads(2)
    start=time.perf_counter()
    base=BASE/"main_data"
    manifest=read(base/"dataset_manifest.json")
    for item in manifest["splits"].values():
        assert hashlib.sha256((base/item["file"]).read_bytes()).hexdigest()==item["sha256"]
    art=Artifacts(out)
    art.json("dataset_manifest.json",manifest)
    art.data("programs/physical.blueprint",LIBRARY.encode())
    checks={"geometry":check_geometry(),"structural_identity":distinguish(),
            "engine":check_engine(Replay(base/"datasets/train.npz")),"data_sha_verified":True}
    art.json("compiler_verification.json",{"passed":True,"cpu_seconds":time.perf_counter()-start,**checks})
    print(checks,flush=True)


if __name__ == "__main__":
    main()
