"""HalfCheetah-v5 with observed features, hidden physics and independent rendering."""
import hashlib
from pathlib import Path
import time

import gymnasium as gym
import mujoco
import numpy as np

from .gait import JOINTS,Observation

NOMINAL=(1.,1.,1.,1.)
UNFAMILIAR=(1.27,.66,.76,1.30)
FPS=10
RENDER_SIZE=(304,180)


class Simulation:
    def __init__(self,render=False):
        self.env=gym.make("HalfCheetah-v5",render_mode="rgb_array" if render else None,
                          width=RENDER_SIZE[0],height=RENDER_SIZE[1])
        self.base=self.env.unwrapped
        self.model,self.data=self.base.model,self.base.data
        self.dt=self.base.dt
        self.q=[]
        self.v=[]
        self.j=[]
        for i,joint in enumerate(JOINTS):
            j=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,joint)
            if j<0 or self.model.actuator_trnid[i,0]!=j:
                raise RuntimeError("Unexpected HalfCheetah actuator map")
            self.j.append(int(j))
            self.q.append(int(self.model.jnt_qposadr[j]))
            self.v.append(int(self.model.jnt_dofadr[j]))
        self.gear=self.model.actuator_gear[:,0].copy()
        self.act_low,self.act_high=self.env.action_space.low.copy(),self.env.action_space.high.copy()
        if not np.all(self.model.actuator_trntype==mujoco.mjtTrn.mjTRN_JOINT):
            raise RuntimeError("Expected joint motors")
        if not np.allclose(self.model.actuator_gainprm[:,0],1):
            raise RuntimeError("Expected passive unit gain motors")
        self.limits=self.model.jnt_range[self.j].copy()
        self.mass=self.model.body_mass.copy()
        self.inertia=self.model.body_inertia.copy()
        self.friction=self.model.geom_friction.copy()
        self.damping=self.model.dof_damping.copy()
        self.floor=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,"floor")
        self.feet=tuple({mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,name) for name in names}
                        for names in (("bfoot","bshin"),("ffoot","fshin")))
        self.camera=mujoco.MjvCamera()
        self.camera.type=mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"torso")
        self.camera.distance=4.15
        self.camera.azimuth=90
        self.camera.elevation=-17
        self.renderer=None
        self.render=render

    def metadata(self):
        xml=Path(self.base.fullpath)
        return {"env":self.env.spec.id,"gymnasium":gym.__version__,"mujoco":mujoco.__version__,"dt":self.dt,
                "xml":xml.name,"xml_sha256":hashlib.sha256(xml.read_bytes()).hexdigest(),"joint_names":JOINTS,
                "qpos_indices":self.q,"qvel_indices":self.v,"joint_range_radians":self.limits.tolist(),
                "gear":self.gear.tolist(),"action_low":self.act_low.tolist(),"action_high":self.act_high.tolist(),
                "observation_base_shape":list(self.env.observation_space.shape)}

    def reset(self,seed,physics=NOMINAL,phase_noise=0):
        m,f,a,d=physics
        self.model.body_mass[:]=self.mass*m
        self.model.body_inertia[:]=self.inertia*m
        self.model.geom_friction[:]=self.friction
        self.model.geom_friction[self.floor]*=f
        self.model.actuator_gear[:,0]=self.gear*a
        self.model.dof_damping[:]=self.damping*d
        mujoco.mj_setConst(self.model,self.data)
        self.env.reset(seed=int(seed))
        if phase_noise:
            rng=np.random.default_rng(seed+37)
            self.data.qvel[0]+=rng.uniform(-phase_noise,phase_noise)
            mujoco.mj_forward(self.model,self.data)
        return self.observe()

    def observe(self):
        q,v=self.data.qpos,self.data.qvel
        contacts=[False,False]
        for j in range(self.data.ncon):
            entry=self.data.contact[j]
            g1,g2=entry.geom1,entry.geom2
            other=g2 if g1==self.floor else g1 if g2==self.floor else -100
            for k,geoms in enumerate(self.feet):
                contacts[k]|=other in geoms
        return Observation(float(q[1]),float(q[2]),tuple(q[self.q]),float(v[0]),float(v[1]),float(v[2]),
                           tuple(v[self.v]),tuple(map(float,contacts)))

    def move(self,action):
        before=float(self.data.qpos[0])
        self.data.ctrl[:]=action
        mujoco.mj_step(self.model,self.data,nstep=self.base.frame_skip)
        return (float(self.data.qpos[0])-before)/self.dt

    def step(self,action):
        before=float(self.data.qpos[0])
        _,reward,terminated,truncated,info=self.env.step(np.asarray(action,np.float32))
        speed=(float(self.data.qpos[0])-before)/self.dt
        return self.observe(),float(reward),speed,bool(terminated or truncated)

    def frame(self):
        if not self.render:
            raise RuntimeError("This isolated environment does not render")
        if self.renderer is None:
            self.renderer=mujoco.Renderer(self.model,height=RENDER_SIZE[1],width=RENDER_SIZE[0])
        self.renderer.update_scene(self.data,camera=self.camera)
        return self.renderer.render().copy()

    def push(self,velocity):
        self.data.qvel[0]+=velocity
        self.data.qvel[2]+=.45
        mujoco.mj_forward(self.model,self.data)

    def work(self):
        return float(np.sum(np.abs(self.data.qfrc_actuator[self.v]*self.data.qvel[self.v]))*self.dt)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.env.close()
