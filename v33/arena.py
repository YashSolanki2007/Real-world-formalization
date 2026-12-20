"""Seven-joint Menagerie Panda with a custom parallel jaw and separate movable bodies."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path("results/v33")
ASSETS = Path(__file__).parent / "panda"
TABLE = 0.115
DT = 0.02
STEPS = 10
Z = 0.024
TASKS = ("push", "slide", "lift", "carry", "drawer", "door", "stack")
SEEDS = (17, 29, 43)


@dataclass(frozen=True)
class Case:
    key: str
    task: str
    x: float
    y: float
    width: float
    mass: float
    friction: float
    distance: float
    radius: float
    rig: int = 0


def cases(split, n, seed=17, rig=0):
    group = {"dev": 1, "train": 2, "random": 3, "test": 4, "learn": 5, "transfer": 6, "extra": 7}[
        split
    ]
    rng = np.random.default_rng([33000, group, seed])
    tasks = TASKS[:-1] if split in ("train", "random") else TASKS
    for j in range(n):
        for task in rng.permutation(tasks):
            x, y = rng.uniform(0.422, 0.46), rng.uniform(-0.09, 0.09)
            width = rng.uniform(0.019, 0.026)
            mass = rng.uniform(0.05, 0.16)
            mu = rng.uniform(0.17, 0.55)
            dist = rng.uniform(0.09, 0.15)
            radius = rng.uniform(0.11, 0.18)
            if split in ("test", "transfer", "extra"):
                width = rng.choice([0.017, 0.028]) + rng.uniform(-0.001, 0.001)
                mu = rng.choice([rng.uniform(0.085, 0.155), rng.uniform(0.56, 0.73)])
                mass = rng.uniform(0.13, 0.24)
            if task == "slide":
                mu = min(mu, 0.35)
            if task == "carry":
                mass *= 2.35
            if task == "door":
                dist = radius * rng.uniform(0.61, 0.92)
            if task == "lift":
                dist = rng.uniform(0.07, 0.115)
            if split == "train":
                width = 0.022
                mass = 0.23 if task == "carry" else 0.095
                mu = 0.27
                radius = 0.15
            yield Case(
                f"{split}-{seed}-{j}-{task}",
                str(task),
                float(x),
                float(y),
                float(width),
                float(mass),
                float(mu),
                float(dist),
                float(radius),
                rig,
            )


def vec(*xs):
    return " ".join(map(str, xs))


@lru_cache(None)
def xml(kind, rig):
    root = ET.parse(ASSETS / "panda_nohand.xml").getroot()
    root.find("compiler").set("meshdir", str((ASSETS / "assets").resolve()))
    root.find("option").attrib.update(timestep=".002", cone="elliptic", iterations="30")
    root.remove(root.find("keyframe"))
    for node in list(root.iter()):
        for item in list(node):
            if (item.tag == "geom" and item.get("class") == "panda/visual") or (
                item.tag == "mesh" and "name" not in item.attrib
            ):
                node.remove(item)
    E = ET.SubElement
    hand = root.find(".//body[@name='attachment']")
    E(hand, "geom", name="palm", type="box", pos="0 0 .022", size=".026 .055 .015", mass=".27")
    E(hand, "site", name="tcp", pos="0 0 .09")
    for i, sign in enumerate((-1, 1)):
        body = E(hand, "body", name=f"jaw{i}", pos=vec(0, sign * 0.007, 0.09))
        E(
            body,
            "joint",
            name=f"finger{i}",
            type="slide",
            axis=vec(0, sign, 0),
            range="0 .042",
            damping="5",
            armature=".01",
        )
        E(
            body,
            "geom",
            name=f"pad{i}",
            type="box",
            size=vec(0.013 + rig * 0.001, 0.007, 0.018),
            friction="1.25 .003 .0002",
            priority="2",
            mass=str(0.035 + 0.008 * rig),
            solref=".006 1",
            condim="4",
        )
        E(
            root.find("actuator"),
            "position",
            joint=f"finger{i}",
            kp="1400",
            kv="9",
            ctrlrange="0 .042",
            forcerange="-34 34",
        )
    world = root.find("worldbody")
    E(
        world,
        "geom",
        name="desk",
        type="box",
        pos=vec(0.50, 0, TABLE - 0.03),
        size=".3 .4 .03",
        priority="1",
        friction=".3 .002 .0001",
        solref=".006 1",
    )
    obj = E(world, "body", name="object", pos=".44 0 .14")
    if kind == "drawer":
        E(
            obj,
            "joint",
            name="load",
            type="slide",
            axis="1 0 0",
            range="0 .20",
            damping="1.4",
            frictionloss="1.",
        )
    elif kind == "door":
        E(
            obj,
            "joint",
            name="load",
            type="hinge",
            axis="0 0 -1",
            range="0 1.2",
            damping=".04",
            frictionloss=".06",
        )
        E(
            obj,
            "geom",
            type="box",
            name="bar",
            size=".008 .075 .008",
            pos="0 .075 -.014",
            mass=".07",
        )
    else:
        E(obj, "freejoint", name="load")
    E(
        obj,
        "geom",
        type="box",
        name="part",
        size=".03 .03 .024",
        mass=".12",
        friction=".6 .003 .0002",
        solref=".006 1",
    )
    if kind == "stack":
        base = E(world, "body", name="base")
        E(base, "freejoint", name="support")
        E(
            base,
            "geom",
            name="plinth",
            type="box",
            size=".045 .045 .022",
            mass=".32",
            solref=".006 1",
        )
    return ET.tostring(root, encoding="unicode")


def kind(c):
    return c.task if c.task in ("drawer", "door", "stack") else "free"


class Arm:
    def __init__(self, c):
        self.c = c
        k, rig = kind(c), c.rig
        root = ET.fromstring(xml(k, rig))
        part = root.find(".//geom[@name='part']")
        part.attrib.update(size=vec(c.width, c.width, Z), mass=str(c.mass))
        root.find(".//geom[@name='desk']").set("friction", vec(c.friction, 0.002, 0.0001))
        if k in ("door", "drawer"):
            body = root.find(".//body[@name='object']")
            body.set("pos", vec(c.x, c.y - (c.radius if k == "door" else 0.0), TABLE + Z + 0.006))
            body.find("joint").set("frictionloss", str(c.friction * (0.18 if k == "door" else 3.0)))
            if k == "door":
                part.set("pos", vec(0, c.radius, 0))
                body.find("geom[@name='bar']").attrib.update(
                    pos=vec(0, c.radius / 2, -0.014), size=vec(0.008, c.radius / 2, 0.008)
                )
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mj.MjData(m)
        self.site = m.site("tcp").id
        self.part = m.geom("part").id
        self.pads = [m.geom("pad" + str(i)).id for i in range(2)]
        self.j = np.zeros((6, m.nv))
        self.jjt = 0.00025 * np.eye(6)
        self.limits = m.jnt_range[:7]
        self.gains = m.actuator_gainprm[:7, 0]
        self.ratio = -m.actuator_biasprm[:7, 2] / self.gains
        self.rig = rig

    @property
    def tip(self):
        return self.d.site_xpos[self.site]

    @property
    def pos(self):
        return self.d.geom_xpos[self.part]

    def delta(self, target):
        m, d = self.m, self.d
        mj.mj_jacSite(m, d, self.j[:3], self.j[3:], self.site)
        R = d.site_xmat[self.site].reshape(3, 3)
        diff = np.diag([1.0, -1.0, -1.0]) @ R.T
        err = np.array(
            [
                *(target - self.tip),
                0.5 * (diff[2, 1] - diff[1, 2]),
                0.5 * (diff[0, 2] - diff[2, 0]),
                0.5 * (diff[1, 0] - diff[0, 1]),
            ]
        )
        J = self.j[:, :7]
        return J.T @ np.linalg.solve(J @ J.T + self.jjt, err)

    def reset(self, c, start, grip):
        self.c = c
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:7] = [0.0, -0.36, 0.0, -2.28, 0.0, 1.92, -0.785398]
        d.qpos[7:9] = grip
        if kind(c) in ("free", "stack"):
            d.qpos[9:16] = [c.x, c.y, TABLE + Z + 0.0002, 1.0, 0.0, 0.0, 0.0]
        if c.task == "stack":
            d.qpos[16:] = [c.x + c.distance, c.y, TABLE + 0.0222, 1.0, 0.0, 0.0, 0.0]
        for _ in range(45):
            mj.mj_forward(m, d)
            dq = self.delta(np.asarray(start))
            d.qpos[:7] = np.clip(
                d.qpos[:7] + np.clip(dq, -0.16, 0.16),
                self.limits[:, 0] + 0.005,
                self.limits[:, 1] - 0.005,
            )
            if np.linalg.norm(dq) < 1.0e-5:
                break
        mj.mj_forward(m, d)
        if np.linalg.norm(self.tip - start) > 0.002:
            raise RuntimeError((c.key, self.tip, start, d.qpos[:7]))
        self.tick(start, grip)

    def tick(self, target, grip, monitor=False):
        d, m = self.d, self.m
        dq = self.delta(np.asarray(target))
        vel = np.clip(dq * 32.0, -2.3, 2.3)
        d.ctrl[:7] = np.clip(
            d.qpos[:7] + vel * self.ratio + d.qfrc_bias[:7] / self.gains,
            self.limits[:, 0],
            self.limits[:, 1],
        )
        d.ctrl[7:] = grip
        self.hit = 0
        if monitor:
            for _ in range(STEPS):
                mj.mj_step(m, d)
                self.hit |= self.contact()
        else:
            mj.mj_step(m, d, nstep=STEPS)
        mj.mj_forward(m, d)

    def contact(self):
        hit = 0
        for pair in self.d.contact.geom:
            if self.part in pair:
                if self.pads[0] in pair:
                    hit |= 1
                if self.pads[1] in pair:
                    hit |= 2
        return int(hit)


@lru_cache(4)
def arm(c):
    return Arm(c)


def wrist(a):
    # Vertical load applied to the part by both pads, equivalent to a tared wrist.
    force = np.zeros(6)
    weight = 0.0
    for i, h in enumerate(a.d.contact):
        if a.part in h.geom and any(g in a.pads for g in h.geom):
            mj.mj_contactForce(a.m, a.d, i, force)
            weight += (1 if h.geom[1] == a.part else -1) * (h.frame.reshape(3, 3).T @ force[:3])[2]
    return float(weight)
