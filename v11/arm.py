"""Menagerie Panda dynamics with a shared Cartesian command interface."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


MODEL_REVISION = "526cc497b73413ecd990200b926be9357c6e6b26"
TABLE = .14
HALF = .023
TIP_RADIUS = .014
CONTACT_HEIGHT = TABLE + HALF
FLIGHT_HEIGHT = CONTACT_HEIGHT + .10
MIN_POS = np.array([.33, -.26, CONTACT_HEIGHT - .004])
MAX_POS = np.array([.71, .26, .40])
SUBSTEPS = 20
MAX_DELTA = .023
HOME = np.array([0., -.5, 0., -2.15, 0., 1.65, -.7853])


def make_model(assets):
    root = ET.parse(Path(assets)/"panda_nohand.xml").getroot()
    root.find("compiler").set("meshdir", str((Path(assets)/"assets").resolve()))
    root.remove(root.find("keyframe"))
    ET.SubElement(root.find(".//body[@name='attachment']"), "geom", name="push_tip", type="sphere",
                  pos="0 0 0.035", size=str(TIP_RADIUS), mass=".014", friction=".65 .003 .0001", rgba=".2 .2 .2 1")
    ET.SubElement(root.find(".//body[@name='attachment']"), "site", name="push_site", pos="0 0 0.035", size=".003")
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="box", pos=f".53 0 {TABLE-.035}", size=".29 .31 .035",
                  rgba=".45 .5 .55 1", friction=".65 .003 .0001")
    for i, color in enumerate((".8 .2 .1 1", ".2 .5 .9 1")):
        body = ET.SubElement(world, "body", name=f"cube{i}")
        ET.SubElement(body, "freejoint", name=f"cube_joint{i}")
        ET.SubElement(body, "geom", name=f"cube_geom{i}", type="box", size=" ".join([str(HALF)]*3), mass=".065",
                      rgba=color, friction=".62 .003 .0001", solref=".006 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Panda:
    def __init__(self, assets):
        self.model = make_model(assets)
        self.data = mujoco.MjData(self.model)
        self.ik = mujoco.MjData(self.model)
        self.tip_id = self.model.site("push_site").id
        self.push_geom = self.model.geom("push_tip").id
        self.table_id = self.model.geom("table").id
        self.cube_geom = [self.model.geom(f"cube_geom{i}").id for i in range(2)]
        self.cube_addr = [self.model.joint(f"cube_joint{i}").qposadr[0] for i in range(2)]
        self.cube_dof = [self.model.joint(f"cube_joint{i}").dofadr[0] for i in range(2)]
        self.lower = self.model.jnt_range[:7, 0] + .008
        self.upper = self.model.jnt_range[:7, 1] - .008
        self.setup_jacobian()

    def setup_jacobian(self):
        self.jac_position = np.empty((3, self.model.nv))
        self.jac_rotation = np.empty((3, self.model.nv))
        self.damping = .0008*np.eye(6)

    @property
    def tip(self):
        return self.data.site_xpos[self.tip_id].copy()

    @property
    def cubes(self):
        return np.stack([self.data.qpos[a:a+3] for a in self.cube_addr])

    def reset(self, xy, friction=.62, mass=.065):
        self.model.geom_friction[self.cube_geom, 0] = friction
        for body in (self.model.body("cube0").id, self.model.body("cube1").id):
            self.model.body_inertia[body] = (2/3)*mass*HALF**2
            self.model.body_mass[body] = mass
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = HOME
        self.data.ctrl[:] = HOME
        for address, position in zip(self.cube_addr, xy):
            self.data.qpos[address:address+7] = [*position, CONTACT_HEIGHT+.001, 1., 0., 0., 0.]
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=35)
        self.reference = self.tip

    def save(self):
        packed = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, packed, mujoco.mjtState.mjSTATE_INTEGRATION)
        return packed, self.reference.copy()

    def restore(self, saved):
        packed, self.reference = saved
        self.reference = self.reference.copy()
        mujoco.mj_setState(self.model, self.data, packed, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)

    def step(self, action):
        delta = np.asarray(action, dtype=np.float64)
        delta = delta*min(1., MAX_DELTA/max(1e-9, np.linalg.norm(delta)))
        self.reference = np.clip(self.tip+delta, MIN_POS, MAX_POS)
        self.ik.qpos[:] = self.data.qpos
        for _ in range(2):
            mujoco.mj_kinematics(self.model, self.ik)
            mujoco.mj_comPos(self.model, self.ik)
            mujoco.mj_jacSite(self.model, self.ik, self.jac_position, self.jac_rotation, self.tip_id)
            rotation = self.ik.site_xmat[self.tip_id].reshape(3, 3)
            orientation_error = np.cross(rotation[:, 2], [0., 0., -1.])
            error = np.r_[self.reference-self.ik.site_xpos[self.tip_id], .35*orientation_error]
            jacobian = np.vstack((self.jac_position[:, :7], .35*self.jac_rotation[:, :7]))
            increment = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T+self.damping, error)
            self.ik.qpos[:7] = np.clip(self.ik.qpos[:7]+np.clip(increment, -.15, .15), self.lower, self.upper)
        self.data.ctrl[:] = self.ik.qpos[:7]
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        # Leave a consistent state for both the scorer and branch snapshots.
        mujoco.mj_forward(self.model, self.data)

    def contact(self):
        found = [False, False]
        forbidden = False
        known = set(self.cube_geom+[self.push_geom, self.table_id])
        for hit in self.data.contact:
            pair = {hit.geom1, hit.geom2}
            if self.push_geom in pair:
                for i, geom in enumerate(self.cube_geom):
                    found[i] |= geom in pair
                forbidden |= self.table_id in pair
            if pair & set(self.cube_geom) and pair-known:
                forbidden = True
            if self.table_id in pair and pair-known:
                forbidden = True
        return found, forbidden

    def observation(self):
        cube_velocity = [self.data.qvel[a:a+2] for a in self.cube_dof]
        return np.concatenate((self.tip, self.cubes.ravel(), *cube_velocity,
                               self.data.qpos[:7], self.data.qvel[:7])).astype(np.float32)

    def observe_push(self, push):
        """Allow a task adapter to retain observed outcomes of finished pushes."""

    def formal_state(self):
        state = np.zeros((1, 5, 6), np.float32)
        state[0, 0, :2] = self.tip[:2]
        state[0, 1:3, :2] = self.cubes[:, :2]
        state[0, 3:, :2] = [[-1.0, 0.], [-1.1, 0.]]
        for i, address in enumerate(self.cube_dof):
            state[0, i+1, 2:4] = self.data.qvel[address:address+2]
        return state
