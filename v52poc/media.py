"""Synchronized actual V5 trajectories and runtime graph overlays."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path
import subprocess
import textwrap

import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg

from .data import RESULT

W,H=672,520
BG="#14212e"; CANVAS="#1a2c3d"; GRID="#304759"; TEXT="#eef5f8"; BLUE="#89d0fa"
GOLD="#ffd28d"; GREEN="#9de3ae"; RED="#ff9e9d"; MUTED="#bad0df"
font_candidates=("/System/Library/Fonts/Menlo.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
FONT=next((f for f in font_candidates if Path(f).exists()),None)
font=lambda size:ImageFont.truetype(FONT,size) if FONT else ImageFont.load_default()
BODY=font(15); HEADER=font(19); SMALL=font(13)


def panel(data,label,i,limits):
    trace=data["rows"]
    a=trace[i]
    frame=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(frame)
    d.text((16,12),label,font=HEADER,fill=TEXT)
    d.text((16,43),f"Actual closed loop   {a['tick']*.05:.2f} s   {data['variant'].replace('_',' ')}",font=BODY,fill=MUTED)
    shape=(15,70,657,241)
    d.rounded_rectangle(shape,8,fill=CANVAS)
    low,high=limits
    def pixel(p):
        x,y=(np.asarray(p)-low)/(high-low)
        return (30+610*x,226-140*y)
    for u in range(1,5):
        d.line((30+610*u/5,81,30+610*u/5,226),fill=GRID)
        d.line((30,86+140*u/5,640,86+140*u/5),fill=GRID)
    path=[pixel(x["state"][:2]) for x in trace[:i+1]]
    if len(path)>1: d.line(path,fill="#64a1c4",width=3)
    x,y=path[-1]
    d.ellipse((x-7,y-7,x+7,y+7),fill=BLUE)
    vel=a["state"][2:]; act=a["action"]
    d.line((x,y,x+vel[0]*25,y-vel[1]*25),fill=GREEN,width=3)
    d.line((x,y,x+act[0]*10,y-act[1]*10),fill=GOLD,width=2)
    after=a["source"]!=trace[0]["source"]
    d.text((18,252),f"{'EDIT ACTIVE' if after else 'ACTIVE BLUEPRINT'}  •  velocity ({vel[0]:+.2f}, {vel[1]:+.2f}) m/s",
           font=BODY,fill=GOLD if after else BLUE)
    statements=[line for line in a["source"].splitlines() if line.startswith(("LET","REQUIRE","FIX","PREDICT","DESCRIBE"))]
    words=[line for s in statements for line in textwrap.wrap(s,width=77)]
    for j,line in enumerate(words[:4]):
        d.text((18,278+17*j),line,font=SMALL,fill=TEXT)
    first=a["values"][0]
    flag=first[10]<=1e-6
    d.text((18,355),f"Objective {first[0]:.3f}   target {first[8]:.3f}   violation {first[10]:.3f}",
           font=BODY,fill=GREEN if flag else RED)
    dynamic=[q for q in a["evaluated_nodes"] if q["known"] and q["op"] not in ("FIX","REQUIRE")]
    for j,q in enumerate(dynamic[-3:]):
        grad=q["gradient"]
        printed=f"{q['op']:<6} {q['value']:+.3f}   d/dv ({grad[0]:+.2f}, {grad[1]:+.2f})"
        if q["provided_known"] and abs(q["provided"]-q["value"])>.004:
            printed+=f"   supplied {q['provided']:+.3f}"
        d.text((18,383+j*18),printed,font=SMALL,fill=MUTED)
    if "predicted_next_objective" in a:
        d.text((18,437),f"One-step objective forecast {a['predicted_next_objective']:+.3f} · actual {a['actual_next_objective']:+.3f}",
               font=SMALL,fill=BLUE)
    d.text((18,454),f"Applied force {act[0]:+.2f}, {act[1]:+.2f} N   raw {a['raw'][0]:+.2f}, {a['raw'][1]:+.2f}",
           font=BODY,fill=TEXT)
    summary=data["summary"]
    d.text((18,481),f"Frozen episode {'PASS' if summary['success'] else 'FAIL'}   scored satisfaction {summary['satisfaction']:.0%}",
           font=BODY,fill=GREEN if summary["success"] else RED)
    return frame


def movie(left,right,paths,title):
    records=(left[0],right[0])
    positions=np.array([a["state"][:2] for r in records for a in r["rows"]])
    low=positions.min(0)-.45; high=positions.max(0)+.45
    limits=low,high
    n=min(len(x["rows"]) for x in records)
    frames=[]
    for i in range(0,n,2):
        canvas=Image.new("RGB",(2*W,H),BG)
        canvas.paste(panel(left[0],left[1],i,limits),(0,0))
        canvas.paste(panel(right[0],right[1],i,limits),(W,0))
        frames.append(canvas)
    gif,mp4=paths
    frames[0].save(gif,save_all=True,append_images=frames[1:],duration=100,loop=0)
    call=[imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
          "-s",f"{2*W}x{H}","-r","10","-i","pipe:0","-an","-c:v","libx264","-crf","21","-pix_fmt","yuv420p",
          "-movflags","+faststart",str(mp4)]
    proc=subprocess.Popen(call,stdin=subprocess.PIPE)
    for im in frames: proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait(): raise RuntimeError(title)
    return {"frames":len(frames),"actual_simulator":True,"seconds":len(frames)/10.}


def main():
    p=argparse.ArgumentParser(); p.add_argument("out",type=Path,default=RESULT,nargs="?")
    root=p.parse_args().out
    files={}
    for f in sorted((root/"evaluation").glob("full-*.json")):
        if "-s1741-" not in f.stem: continue
        data=json.loads(f.read_text())
        if data["traces"]: files[f.stem.split("-")[1]]=data["traces"]
    plan=[
        ("raw-versus-populated",("B","v5_topology","B · Raw graph"),("D","v5_topology","D · Populated graph")),
        ("final-versus-populated",("C","novel_mid_episode","C · Executed final values"),("D","novel_mid_episode","D · Populated graph")),
        ("original-versus-edited",("D","original_unchanged","D · Original blueprint throughout"),("D","novel_mid_episode","D · Definition edited at 3 s")),
        ("correct-versus-incorrect",("D","novel_mid_episode","D · Correct computed values"),("D","novel_mid_episode-incorrect","D · Corrupted computed values")),
        ("sensitivities-intervention",("E","novel_mid_episode","E · With sensitivities"),("E","novel_mid_episode-no_sensitivity","E · Sensitivities removed")),
        ("dynamic-delegation",("C","axis_swap","C · Fixed axis switches at 3 s"),("D","axis_swap","D · Fixed axis switches at 3 s")),
        ("initial-versus-refined",("F","initial","F · Initial action only"),("F","novel_mid_episode","F · Interleaved refinement")),
    ]
    target=root/"media"; target.mkdir(exist_ok=True)
    manifest={}
    for name,(a,k,al),(b,l,bl) in plan:
        if a not in files or b not in files or k not in files[a] or l not in files[b]: continue
        names=(target/f"{name}.gif",target/f"{name}.mp4")
        manifest[name]={**movie((files[a][k],al),(files[b][l],bl),names,name),
                        "gif":str(names[0].relative_to(root)),"mp4":str(names[1].relative_to(root))}
    (target/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Rendered {len(manifest)} synchronized simulation comparisons.")
if __name__=="__main__": main()
