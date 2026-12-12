"""Physical test distributions and a shared, measured sensor interface."""

import math
from pathlib import Path
import xml.etree.ElementTree as XML

import mujoco
import numpy as np

from v24.native import Simulator

DT=.02
TERRAINS=("flat","mild","steep","uneven","low","patches","combined")
TRAIN_TERRAINS=("flat","mild","low_train")
SLOPES={"mild":6.,"slope9":9.,"steep":13.,"combined":8.}
FOOT=("FR","FL","RR","RL")
RAY_GROUP=np.array([0,0,0,0,0,1],dtype=np.uint8)
G=9.81


class Arena(Simulator):
    def __init__(self,kind):
        if kind not in (*TERRAINS,*TRAIN_TERRAINS,*SLOPES):
            raise ValueError(kind)
        super().__init__("rough_terrain" if kind=="uneven" else "flat_terrain")
        self.kind=kind
        if kind not in ("flat","uneven"):
            xml=XML.fromstring(Path(self.env.xml_path).read_text())
            world=xml.find("worldbody")
            plane=world.find("geom")
            slope=SLOPES.get(kind,0.)
            heading=math.radians(slope)/2
            if slope:
                plane.set("quat",f"{math.cos(heading)} 0 {-math.sin(heading)} 0")
            if kind in ("low","low_train"):
                plane.set("friction","0.30" if kind=="low_train" else "0.19")
            if kind in ("patches","combined"):
                for index,x in enumerate((-2.4,-.8,.8,2.4)):
                    z=math.tan(2*heading)*x
                    XML.SubElement(world,"geom",name=f"terrain_patch{index}",type="box",
                                   pos=f"{x} 0 {z-.035}",quat=f"{math.cos(heading)} 0 {-math.sin(heading)} 0",
                                   size=".38 6 .041", friction=".18",priority="2",condim="3",
                                   contype="1",conaffinity="0",rgba=".48 .57 .68 1")
            self.model=mujoco.MjModel.from_xml_string(XML.tostring(xml,encoding="unicode"),assets=self.env._model_assets)
            self.model.opt.timestep=.004
            self.model.opt.ccd_iterations=20
            self.model.dof_damping[6:]=.5
            self.model.actuator_gainprm[:,0]=35.
            self.model.actuator_biasprm[:,1]=-35.
        self.model.vis.global_.offwidth=960
        self.model.vis.global_.offheight=540
        self.floor=[i for i in range(self.model.ngeom) if (self.model.geom(i).name=="floor"
                    or self.model.geom(i).name.startswith("terrain_patch"))]
        self.model.geom_group[self.floor]=5
        self.toes=np.array([self.model.site(s).id for s in FOOT])
        self.foot_geoms=np.array([self.model.geom(s).id for s in FOOT])
        self.scratch=mujoco.MjData(self.model)
        self.state_type=mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size=mujoco.mj_stateSize(self.model,self.state_type)
        self.ray_id=np.empty(1,dtype=np.int32)

    def terrain_height(self,data,xy):
        if self.kind in ("flat","low","low_train"):
            return 0.
        point=np.array([xy[0],xy[1],3.],dtype=np.float64)
        ray=mujoco.mj_ray(self.model,data,point,np.array([0.,0.,-1.]),RAY_GROUP,1,-1,self.ray_id)
        return 3.-ray if ray>=0 else 0.

    def new(self,seed,yaw=None):
        data=super().new(seed,yaw)
        ground=0. if self.kind=="uneven" else self.terrain_height(data,data.qpos[:2])
        data.qpos[2]+=ground
        mujoco.mj_forward(self.model,data)
        return data

    def sense(self,data,previous):
        sample=super().sense(data,previous)
        if self.kind in SLOPES:
            sample.height-=self.terrain_height(data,sample.pose[:2])
        return sample

    def save(self,data):
        output=np.empty(self.state_size)
        mujoco.mj_getState(self.model,data,output,self.state_type)
        return output

    def restore(self,data,packed):
        mujoco.mj_setState(self.model,data,packed,self.state_type)
        mujoco.mj_forward(self.model,data)

    def contacts(self,data,sample):
        if self.kind not in ("patches","combined"):
            return sample.feet
        pairs=np.asarray(data.contact.geom)[:data.ncon]
        if not len(pairs):
            return np.zeros(4,dtype=bool)
        active=pairs[np.isin(pairs,self.floor).any(1)].ravel()
        return np.isin(self.foot_geoms,active)

    def observe(self,data,previous,history,*,sample=None,interval=DT):
        sample=self.sense(data,previous) if sample is None else sample
        toes=data.site_xpos[self.toes].copy()
        contacts=self.contacts(data,sample)
        toe_speed=(toes-history[0])/interval if history is not None else np.zeros((4,3))
        yaw=sample.pose[2]
        ahead=np.array([np.cos(yaw),np.sin(yaw)])
        ground=self.terrain_height(data,sample.pose[:2])
        rise=self.terrain_height(data,sample.pose[:2]+.34*ahead)-ground
        rise_mid=self.terrain_height(data,sample.pose[:2]+.17*ahead)-ground
        floor=np.array([self.terrain_height(data,point[:2]) for point in toes])
        airborne=~contacts
        feet_gap=toes[:,2]-floor-.025
        gap=float(feet_gap[airborne].mean() if airborne.any() else feet_gap.mean())
        slip=float(np.linalg.norm(toe_speed[contacts,:2],axis=1).mean()) if contacts.any() else 0.
        tilt=float(np.linalg.norm(sample.proprio[6:8]))
        state=np.array([sample.proprio[0],sample.proprio[5],tilt,gap])
        derivative=np.clip((state-history[1])/interval,[-6.,-10.,-4.,-2.],[6.,10.,4.,2.]) if history is not None else np.zeros(4)
        supporting=toes[contacts,:2]-sample.pose[:2]
        if len(supporting):
            boundary=np.minimum(supporting.max(axis=0),-supporting.min(axis=0))
        else:
            boundary=np.array([-.10,-.10])
        # Nominal-load proxy, computed from observed stance count and movement.
        normal=18.+14.*contacts.sum()
        demand=12.*abs(derivative[0])+4.*abs(sample.proprio[5])
        raw=np.array([*state, np.clip(slip,0.,2.), *derivative, rise, abs(rise-2*rise_mid),
                      contacts.mean(), normal, demand, *boundary,
                      float(data.qpos[2])-ground,sample.proprio[2],.02*np.linalg.norm(sample.proprio[3:5])],dtype=np.float32)
        return sample,raw,(toes,state)


CANDIDATES=np.array([
    [0.,0.,0.],
    [0.,.06,-.08],
    [0.,-.06,.08],
    [.06,.01,-.02],
    [-.06,.01,-.02],
    [0.,.04,.09],
    [0.,-.04,-.09],
],dtype=np.float32)
MOTOR_OFFSETS=np.tile(CANDIDATES,(1,4))


def candidates(base,skill):
    # Preserve a smaller action envelope while turning in place or standing.
    multiplier=np.choose(skill,[1.,.60,.34]).astype(np.float32)
    return np.clip(base[:,None]+MOTOR_OFFSETS[None]*multiplier[:,None,None],-1,1)
