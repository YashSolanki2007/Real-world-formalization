"""Render a matched, recorded six-controller rough-terrain comparison."""

import argparse
import gzip
import json
from pathlib import Path

from imageio_ffmpeg import write_frames,count_frames_and_secs
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from v25.blueprints import RECIPES
from v25.world import Arena


WIDTH,HEIGHT=384,282
TEXT=ImageFont.load_default(size=13)
TITLE=ImageFont.load_default(size=16)


def replay(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)["composition-20"]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    args=cli.parse_args()
    root=args.root
    series=(("A · Frozen V24","core/17-uneven-A_base_mixed_36_0"),("B · Raw sensors","core/17-uneven-B_base_mixed_36_0"),
            ("C · Evaluated equations","core/17-uneven-C_base_mixed_36_0"),("D · Residual features","core/17-uneven-D_base_mixed_36_0"),
            ("G · Editable physics","edits/17-uneven-G_base_mixed_36_0"),
            ("G · Held-out slope term","edits/17-uneven-G_structural_mixed_36_0"))
    tracks=[replay(root/(item+".replay.json.gz")) for _,item in series]
    if any(not np.allclose(t[0]["qpos"],tracks[0][0]["qpos"]) for t in tracks):
        raise ValueError("The first frames of these rollouts must match.")
    verdicts=[]
    for _,item in series:
        rows=json.loads((root/(item+".json")).read_text())["rows"]
        verdicts.append(next(r for r in rows if r["group"]=="composition" and r["skills"]==20))
    sim=Arena("uneven")
    data=sim.new(17)
    camera=mujoco.MjvCamera()
    camera.distance=1.34
    camera.elevation=-25
    camera.azimuth=128
    scene_options=mujoco.MjvOption()
    scene_options.geomgroup[5]=1
    sim.model.vis.headlight.ambient[:]=.55
    sim.model.vis.headlight.diffuse[:]=.85
    output=root/"rough-terrain-matched.mp4"
    size=(3*WIDTH,2*HEIGHT)
    # Spawn FFmpeg before entering the OpenGL render loop.
    writer=write_frames(str(output),size,fps=1/.12,macro_block_size=2,ffmpeg_log_level="error")
    writer.send(None)
    try:
        with mujoco.Renderer(sim.model,height=196,width=WIDTH) as render:
            for frame in range(0,max(map(len,tracks)),2):
                canvas=Image.new("RGB",size,"#14202a")
                for i,((title,_),trace,outcome) in enumerate(zip(series,tracks,verdicts)):
                    row=trace[min(frame,len(trace)-1)]
                    done=frame>=len(trace)
                    data.qpos[:]=row["qpos"]
                    mujoco.mj_forward(sim.model,data)
                    camera.lookat[:]=(*data.qpos[:2],data.qpos[2]-.04)
                    render.update_scene(data,camera=camera,scene_option=scene_options)
                    x,y=(i%3)*WIDTH,(i//3)*HEIGHT
                    canvas.paste(Image.fromarray(render.render()),(x,y+26))
                    draw=ImageDraw.Draw(canvas)
                    draw.text((x+10,y+4),title,font=TITLE,fill="#e9f4f7")
                    v,omega,tilt,gap,slip=row["measurement"]
                    recipe=RECIPES[row["profile"]]
                    active=("geometry / traction / balance" if recipe.terrain and recipe.traction and recipe.balance else row["profile"])
                    if recipe.uphill: active="Geometry / traction / balance / slope"
                    if row["method"] in "AB": active="Raw observations" if row["method"]=="B" else "V24 observations"
                    status=f"{outcome['passed']}/20 {outcome['status']}" if done else f"{row['completed']}/20 {row['skill']}"
                    line1=f"{status}  |  {active}"
                    line2=f"Measured vx {v:+.2f}  slip {slip:.2f}  tilt {tilt:.2f}"
                    if row["method"] in "CDG":
                        line3=f"vx {row['base'][0]:+.2f}  res {row['residual'][0]:+.2f}  pred {row['prediction'][0]:+.2f}"
                    else:
                        line3="Observed forward velocity, slip and tilt"
                    score=" ".join(f"{s:.2f}" for s in row["scores"])
                    line4=f"Action {row['choice']}   scores {score}" if row["method"]!="A" else "Action 0   original V24 proposal"
                    for j,line in enumerate((line1,line2,line3,line4)):
                        draw.text((x+8,y+224+14*j),line,font=TEXT,fill="#e8f3f6")
                if frame==18:
                    canvas.save(root/"rough-terrain-preview.jpg",quality=90)
                writer.send(canvas.tobytes())
    finally:
        writer.close()
    print(output,count_frames_and_secs(str(output)),flush=True)


if __name__=="__main__":
    main()
