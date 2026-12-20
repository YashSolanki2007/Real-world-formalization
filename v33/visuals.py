"""Render selected V33 simulations. Verify each replay against saved outcomes."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .arena import ROOT, arm
from .combine import combinations
from .control import episode
from .library import compile_plan
from .logic import observe, program
from .noise import Delayed, conditions
from .probe import measure

OUT = ROOT / "visuals"
OUT.mkdir(exist_ok=True)
INK = "#102336"
MINT = "#64e0c7"
MUTED = "#b5c9d9"


def font(size, bold=False):
    file = Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if bold else "Arial.ttf")
    return ImageFont.truetype(
        str(file) if file.exists() else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size
    )


def text(img, xy, msg, sz=24, color="white", bold=False, anchor="lm"):
    ImageDraw.Draw(img).text(xy, msg, font=font(sz, bold), fill=color, anchor=anchor)


def replay_pair():
    pair, record = next(
        (pair, row)
        for pair, row in zip(combinations(), json.loads((ROOT / "joined.json").read_text()))
        if pair[0].key == "extra-17-6-slide"
    )
    scene, c = pair
    a = arm(scene)
    obs = observe(c)
    p = compile_plan(obs, program(obs), measure(scene, "D"))
    snapshots = []

    def log(sim):
        snapshots.append(sim.d.qpos.copy())

    first = episode(c, p, world=a, monitor=log)
    x, y = first["final"][:2]
    nxt = replace(scene, x=x, y=y, distance=scene.x + scene.distance - x)
    obs = observe(nxt)
    p = replace(compile_plan(obs, program(obs), {}), squeeze=0.0035)
    second = episode(nxt, p, world=a, resume=True, monitor=log)
    for r, k in [(first, "first"), (second, "second")]:
        assert r["ok"] and np.allclose(
            r["final"], record["methods"]["firm_tap"][k]["final"], atol=1e-8, rtol=0
        )
    return a, snapshots


def replay_drop():
    (c, mu, seed), row = next(
        (args, row)
        for args, row in zip(conditions(), json.loads((ROOT / "noise.json").read_text()))
        if args[0].key == "extra-379-1-carry"
    )
    a = arm(c)
    a.m.geom_friction[a.pads, 0] = mu
    s = observe(c)
    p = replace(compile_plan(s, program(s), {}), squeeze=0.0035)
    traces = []
    for mode, ctrl in [("firm", None), ("both", Delayed(seed, 3, 0.0005))]:
        frames = []

        def log(sim):
            frames.append((sim.d.qpos.copy(), ctrl.adjustments if ctrl else 0))

        r = episode(c, p, monitor=log, reflex=ctrl)
        ref = row["methods"][mode]
        assert r["ok"] == ref["ok"] and abs(r["error"] - ref["error"]) < 1.0e-8
        traces.append(frames)
    return a, traces


def setup(a, w, h, distance, tilt):
    m = a.m
    m.vis.global_.offwidth = w
    m.vis.global_.offheight = h
    m.vis.quality.offsamples = 4
    m.vis.headlight.ambient[:] = [0.53, 0.54, 0.57]
    m.vis.headlight.diffuse[:] = [0.54, 0.53, 0.50]
    m.vis.headlight.specular[:] = [0.08, 0.08, 0.08]
    m.geom_rgba[1:11, :3] = [0.89, 0.93, 0.99]
    m.geom("desk").rgba[:3] = [0.37, 0.48, 0.59]
    m.geom("palm").rgba[:3] = [0.25, 0.33, 0.44]
    for i in a.pads:
        m.geom_rgba[i, :3] = [0.84, 0.91, 0.98]
    m.geom("part").rgba[:3] = [1.0, 0.49, 0.09]
    if a.c.task == "stack":
        m.geom("plinth").rgba[:3] = [0.05, 0.81, 0.7]
    cam = mj.MjvCamera()
    cam.lookat[:] = [a.c.x + a.c.distance * 0.49, a.c.y, 0.204]
    cam.distance = distance
    cam.azimuth = 106
    cam.elevation = tilt
    opt = mj.MjvOption()
    opt.geomgroup[3] = 1
    return cam, opt


def draw(a, renderer, cam, opt, q):
    a.d.qpos[:] = q
    mj.mj_forward(a.m, a.d)
    renderer.update_scene(a.d, camera=cam, scene_option=opt)
    scene = renderer.scene
    # Display-only finger stems close the gaps between collision shapes.
    palm = a.m.geom("palm").id
    rot = a.d.geom_xmat[palm].reshape(3, 3)
    mj.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mj.mjtGeom.mjGEOM_CYLINDER,
        np.array([0.024, 0.016, 0.0]),
        a.d.geom_xpos[palm] - rot[:, 2] * 0.028,
        rot.flatten(),
        np.array([0.25, 0.33, 0.44, 1], np.float32),
    )
    scene.ngeom += 1
    for pad in a.pads:
        rot = a.d.geom_xmat[pad].reshape(3, 3)
        center = a.d.geom_xpos[pad] - rot[:, 2] * 0.035
        mj.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mj.mjtGeom.mjGEOM_BOX,
            np.array([0.009, 0.005, 0.018]),
            center,
            rot.flatten(),
            np.array([0.35, 0.45, 0.58, 1], np.float32),
        )
        scene.ngeom += 1
    mj.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mj.mjtGeom.mjGEOM_BOX,
        np.array([2.0, 0.01, 1.0]),
        np.array([0.0, 0.65, 0.0]),
        np.eye(3).flatten(),
        np.array([0.135, 0.20, 0.27, 1], np.float32),
    )
    scene.ngeom += 1
    # Additional light for visualization only.
    light = scene.lights[scene.nlight]
    light.pos[:] = [0.6, -0.3, 1.4]
    light.dir[:] = [0.08, 0.32, -1]
    light.diffuse[:] = [0.44, 0.45, 0.48]
    light.ambient[:] = 0
    light.specular[:] = 0.06
    light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    light.castshadow = True
    scene.nlight += 1
    return Image.fromarray(renderer.render())


def writer(name, size):
    w = cv2.VideoWriter(str(OUT / name), cv2.VideoWriter_fourcc(*"avc1"), 25, size)
    assert w.isOpened()
    return w


def write(w, img):
    w.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))


def film():
    a, frames = replay_pair()
    cam, opt = setup(a, 1080, 540, 0.515, -23)
    out = writer("slide-and-stack.mp4", (1080, 688))
    board = Image.new("RGB", (1440, 340), INK)
    steps = {
        37: "Approach",
        45: "Push",
        65: "Coast",
        145: "Reposition",
        182: "Grasp",
        211: "Lift",
        245: "Carry",
        284: "Stack",
        318: "Retract",
    }
    tiles = {43: "01   Push", 87: "02   Stop", 229: "03   Lift", 318: "04   Stack"}
    with mj.Renderer(a.m, height=540, width=1080) as r:
        for i, q in enumerate(frames):
            pic = draw(a, r, cam, opt, q)
            img = Image.new("RGB", (1080, 688), INK)
            img.paste(pic, (0, 82))
            text(img, (28, 40), "Slide and stack", 34, "white", True)
            text(img, (1052, 41), "V33   /   MuJoCo replay    •    0.5×", 22, MUTED, False, "rm")
            stage = next(label for end, label in steps.items() if i <= end)
            text(img, (28, 654), stage, 24, MINT, True)
            text(img, (1052, 654), f"{(i + 1) * 0.02:.2f} s", 23, "white", False, "rm")
            ImageDraw.Draw(img).rectangle(
                [0, 618, round(1080 * (i + 1) / len(frames)), 622], fill=MINT
            )
            if i in tiles:
                x = list(tiles).index(i) * 358 + 7
                board.paste(
                    pic.crop((149, 0, 931, 540)).resize((351, 242), Image.Resampling.LANCZOS),
                    (x, 51),
                )
                text(board, (x + 10, 316), tiles[i], 20, "white", True)
            write(out, img)
        for _ in range(19):
            write(out, img)
    out.release()
    text(board, (17, 25), "V33    /    Slide and stack", 23, "white", True)
    text(
        board, (1420, 26), "MuJoCo simulation     •     One continuous trial", 19, MINT, False, "rm"
    )
    board.save(OUT / "sequence.png")
    print("Sequence finished", flush=True)
    a, traces = replay_drop()
    cam, opt = setup(a, 624, 466, 0.427, -16)
    out = writer("slip-feedback.mp4", (1280, 670))
    with mj.Renderer(a.m, height=466, width=624) as r:
        for i in range(len(traces[0])):
            img = Image.new("RGB", (1280, 670), INK)
            text(img, (21, 35), "Carrying a 497 g block", 31, "white", True)
            text(img, (1259, 35), "V33   /   MuJoCo replay    •    0.5×", 21, MUTED, False, "rm")
            for side, trace in enumerate(traces):
                q, count = trace[i]
                pic = draw(a, r, cam, opt, q)
                x = 10 + 636 * side
                col = MINT if side else "#ffbc90"
                text(img, (x + 11, 95), "Slip feedback" if side else "Fixed grip", 25, col, True)
                img.paste(pic, (x, 121))
                mm = max(0, round((a.pos[2] - 0.139) * 1000))
                text(img, (x + 11, 622), f"Block height    {mm} mm", 21, "white")
                text(img, (x + 611, 622), f"Grip adjustments    {count}", 21, col, False, "rm")
            ImageDraw.Draw(img).rectangle(
                [0, 665, round(1280 * (i + 1) / len(traces[0])), 669], fill=MINT
            )
            if i == 84:
                img.save(OUT / "comparison.png")
            write(out, img)
        for _ in range(22):
            write(out, img)
    out.release()


if __name__ == "__main__":
    film()
