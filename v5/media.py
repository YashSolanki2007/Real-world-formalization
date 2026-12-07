"""Draw actual recorded closed-loop states and forces from the 2D simulator."""
import json
from pathlib import Path
import subprocess
import textwrap

import numpy as np
from PIL import Image,ImageDraw,ImageFont

W,H=500,364
BG="#111923"
FG="#edf2f7"
GRID="#243543"
ACCENT="#71c5ff"

def frames(doc):
    state=np.array(doc["state"])
    info=doc["row"]
    velocity=state[:,2:4]
    goals=np.array(doc["goal"])
    actions=np.array(doc["action"])
    violation=doc["violation"]
    episodes=doc["phases"]
    pos=state[:,:2]
    stretch=3.3
    font=ImageFont.load_default()
    samples=[]
    for i in range(1,len(state),2):
        image=Image.new("RGB",(W,H),BG)
        draw=ImageDraw.Draw(image)
        title=f"{info['architecture']} | epoch {info.get('epoch','test')} | {info.get('parameters',0):,} parameters"
        draw.text((12,7),title,font=font,fill=FG)
        draw.text((12,22),f"{info['test']} / {info['variant']}  |  time {(i+1)*doc['dt']:.2f} s",font=font,fill=FG)
        current=sum(t<=i for t,_ in episodes)-1
        src=episodes[current][1]
        lines=[x for x in src.splitlines() if x.startswith(("REQUIRE","FIX","DEFINE","DESCRIBE"))]
        for j,line in enumerate(textwrap.wrap("  |  ".join(lines),width=89)[:3]):
            draw.text((12,39+j*13),line,font=font,fill="#e6bd89")
        for a in range(5):
            draw.line((15,96+41*a,485,96+41*a),fill=GRID)
            draw.line((15+117*a,95,15+117*a,260),fill=GRID)
        scale=23
        center=np.array([250,180])
        x,y=center
        path=(pos[max(0,i-24):i+1]-pos[i])*[scale,-scale]+center
        if len(path)>1: draw.line([tuple(x) for x in path],fill="#507d99",width=2)
        draw.ellipse((x-8,y-8,x+8,y+8),fill=ACCENT)
        dx,dy=velocity[i]*[17,-17]
        draw.line((x,y,x+dx,y+dy),fill="#c0f677",width=3)
        dx,dy=np.clip(actions[i],-stretch,stretch)*[12,-12]
        draw.line((x,y,x+dx,y+dy),fill="#ffb27f",width=3)
        m,v=goals[i],velocity[i]
        u=actions[i]
        draw.text((11,269),f"requested ({m[0]:+.2f},{m[1]:+.2f}) m/s | actual ({v[0]:+.2f},{v[1]:+.2f}) m/s",
                  font=font,fill=FG)
        draw.text((11,286),f"force ({u[0]:+.2f},{u[1]:+.2f}) N | violation {violation[i]:.3f} | blueprint edit {current}",
                  font=font,fill=FG)
        phys=doc["physics"]
        draw.text((11,303),f"evaluation only | mass {phys[0]:.2f} kg | drag {phys[1]:.2f} | quadratic {phys[2]:.2f}",
                  font=font,fill="#a4b6c6")
        draw.text((11,322),f"position ({pos[i,0]:+.2f},{pos[i,1]:+.2f}) m | {info['intervention']}",
                  font=font,fill="#a4b6c6")
        samples.append(image)
    return samples

def render_trace(path):
    path=Path(path)
    dest=path.with_suffix("").with_suffix(".gif")
    if dest.exists():
        return dest
    samples=frames(json.loads(path.read_text()))
    tmp=dest.with_suffix(".part")
    samples[0].save(tmp,format="GIF",save_all=True,append_images=samples[1:],duration=100,loop=0)
    tmp.replace(dest)
    return dest

def mp4(paths,output):
    import imageio_ffmpeg
    images=[Image.open(x) for x in paths]
    n=min(i.n_frames for i in images)
    w,h=W*len(images),H
    tmp=output.with_suffix(".draft.mp4")
    proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error",
              "-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r","10","-i","pipe:0",
              "-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p",str(tmp)],stdin=subprocess.PIPE)
    for i in range(n):
        frame=Image.new("RGB",(w,h),BG)
        for j,img in enumerate(images):
            img.seek(i)
            frame.paste(img.convert("RGB"),(j*W,0))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    for img in images: img.close()
    if proc.wait(): raise RuntimeError(str(output))
    tmp.replace(output)
