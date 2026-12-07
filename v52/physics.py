"""Batched public observations and a five-substep planar impulse simulator."""
import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np

DT=.08
ARENA=np.asarray([.72,.53],np.float32)
PAIRS=tuple((i,j) for i in range(5) for j in range(i+1,5))
DEFAULT=Path("results/symbolic_neural_manipulation_v5_2")
PUBLIC_FIELDS=("x","y","vx","vy","angle","angular_velocity")


@dataclass
class Scene:
    state: np.ndarray
    geometry: np.ndarray
    hidden: np.ndarray

    def select(self,index):
        return Scene(self.state[index],self.geometry[index],self.hidden[index])


def build_library(source=None, directory=None):
    source=Path(source or Path(__file__).parent/"contact.cpp")
    if not source.is_file():
        import pkgutil
        body=pkgutil.get_data("v52","contact.cpp")
    else:
        body=source.read_bytes()
    work=Path(directory or os.getenv("V52_BUILD",str(DEFAULT/".runtime"))).resolve()
    work.mkdir(parents=True,exist_ok=True)
    stem="contact-"+hashlib.sha256(body).hexdigest()[:16]
    lib=work/(stem+".so")
    if not lib.is_file():
        code=work/(stem+".cpp")
        code.write_bytes(body)
        partial=work/(f"{stem}-{os.getpid()}.so")
        subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared",str(code),"-o",str(partial)],
                       check=True,env=dict(os.environ,TMPDIR=str(work)))
        partial.replace(lib)
    return lib


class Simulator:
    def __init__(self,library=None):
        self.lib=ctypes.CDLL(str(library or build_library()))
        pointer=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        labels=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
        self.stepper=self.lib.v52_step
        self.stepper.argtypes=[ctypes.c_int,*([pointer]*6),labels,ctypes.c_int]
        self.stepper.restype=None

    def __call__(self,state,geometry,hidden,action,disturbance=None,approximate=False):
        arrays=[np.ascontiguousarray(v,dtype=np.float32) for v in (state,geometry,hidden,action)]
        n=len(arrays[0])
        if [a.shape for a in arrays]!=[(n,5,6),(n,5,2),(n,5,6),(n,2)]:
            raise ValueError("Unexpected simulator batch dimensions")
        push=np.zeros((n,5,2),np.float32) if disturbance is None else np.ascontiguousarray(disturbance,dtype=np.float32)
        if push.shape!=(n,5,2):
            raise ValueError("Unexpected disturbance dimensions")
        out=np.empty_like(arrays[0])
        contact=np.empty((n,len(PAIRS)),np.uint8)
        self.stepper(n,*arrays,push,out,contact,int(approximate))
        return out,contact


def sample(rng,n,mode="familiar",layout=None):
    state=np.zeros((n,5,6),np.float32)
    g=np.zeros((n,5,2),np.float32)
    hidden=np.zeros((n,5,6),np.float32)
    g[:,0,0]=.048
    g[:,1:4,0]=rng.uniform(.035,.057,(n,3))
    wide=mode in ("unfamiliar","disturbance","longer")
    g[:,1:4,1]=rng.choice([0,.016,.031,.046] if wide else [0,.012,.024],(n,3))
    g[:,4,0]=rng.uniform(.049,.064,n)
    state[:,1:4,4]=rng.uniform(-np.pi,np.pi,(n,3))
    if layout is None:
        for j in (4,1,2,3,0):
            pending=np.arange(n)
            while len(pending):
                points=rng.uniform([-.55,-.38],[.55,.38],(len(pending),2))
                prior=[i for i in (4,1,2,3,0) if i!=j and (i==4 or i<j or j==0)] if j!=4 else []
                if prior:
                    dist=np.linalg.norm(points[:,None]-state[pending][:,prior,:2],axis=-1)
                    occupied=(dist<.125).any(1)
                else:
                    occupied=np.zeros(len(pending),bool)
                state[pending[~occupied],j,:2]=points[~occupied]
                pending=pending[occupied]
    else:
        state[:,:,:2]=layout
    if wide:
        heavy=rng.random((n,3))<.57
        masses=np.where(heavy,rng.uniform(1.85,2.65,(n,3)),rng.uniform(.34,.59,(n,3)))
        damping=rng.uniform(1.75,8.8,(n,3))
        bounce=rng.uniform(.16,.58,(n,3))
        friction=rng.uniform(.12,1.05,(n,3))
    else:
        masses=rng.uniform(.62,1.8,(n,3))
        damping=rng.uniform(2.3,6.6,(n,3))
        bounce=rng.uniform(.02,.20,(n,3))
        friction=rng.uniform(.24,.76,(n,3))
    hidden[:,1:4,0]=1/masses
    hidden[:,1:4,1]=damping
    hidden[:,1:4,2]=rng.uniform(2.5,8.,(n,3))
    hidden[:,1:4,3]=bounce
    hidden[:,1:4,4]=friction
    hidden[:,1:4,5]=rng.uniform(0,1.65 if wide else .8,(n,3))
    hidden[:,(0,4),3]=.3
    hidden[:,(0,4),4]=.5
    return Scene(state,g,hidden)


def commanded(v):
    return v/np.maximum(1.,np.linalg.norm(v,axis=-1,keepdims=True))


def checks(sim):
    rng=np.random.default_rng(391)
    scene=sample(rng,4)
    scene.state[:,:,2:]=0
    scene.state[:,:,:2]=[[-.19,0],[0,0],[.16,0],[0,.31],[.51,-.20]]
    first=scene.state.copy()
    now=first.copy()
    touched=np.zeros((4,10),bool)
    started=time.perf_counter()
    for _ in range(12):
        move=np.repeat([[1.,0.]],4,axis=0)
        z,hit=sim(now,scene.geometry,scene.hidden,move)
        assert np.array_equal(z,sim(now,scene.geometry,scene.hidden,move)[0])
        now=z
        touched|=hit.astype(bool)
    assert (now[:,1,0]-first[:,1,0]>.12).all()
    assert touched[:,PAIRS.index((0,1))].all() and touched[:,PAIRS.index((1,2))].all()
    assert np.array_equal(now[:,4],first[:,4])
    offset=scene.state.copy()
    offset[:,0,1]=.033
    offset[:,1,4]=np.pi/3
    scene.geometry[:,1,1]=.033
    for _ in range(10):
        offset,_=sim(offset,scene.geometry,scene.hidden,np.tile([1.,0.],(4,1)))
    assert np.max(np.abs(offset[:,1,4]-np.pi/3))>.05
    return {"fixed_seed_deterministic":True,"contact_chain_validated":True,"off_center_rotation_validated":True,
            "first_object_displacement":(now[:,1,0]-first[:,1,0]).tolist(),
            "largest_angle_change":float(np.max(np.abs(offset[:,1,4]-np.pi/3))),"seconds":time.perf_counter()-started}
